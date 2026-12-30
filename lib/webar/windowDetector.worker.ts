/**
 * Dedicated Web Worker for client-side real-time window detection, perspective
 * corner estimation, and perimeter wall color / room brightness extraction.
 *
 * Runs completely off the main thread on a downscaled analysis buffer (160x120)
 * using preallocated typed arrays so frame processing stays within ~2-6 ms and
 * never blocks the 60 FPS UI or canvas overlay.
 */

import {
  DEFAULT_NORMALIZED_QUAD,
  LightingLevel,
  QuadCorners,
  RoomLightingTelemetry,
  WallUndertone,
  WindowDetectionResult,
  WorkerRequestMessage,
  WorkerResponseMessage,
} from "./types";

interface WorkerScopeLike {
  onmessage: ((event: MessageEvent<WorkerRequestMessage>) => void) | null;
  postMessage: (message: WorkerResponseMessage) => void;
}

const workerScope = self as unknown as WorkerScopeLike;

// Compact analysis resolution balances edge accuracy with ~2-5 ms inference
const ANALYSIS_W = 160;
const ANALYSIS_H = 120;
const PIXEL_COUNT = ANALYSIS_W * ANALYSIS_H;

// Preallocated scratch buffers (zero per-frame allocations)
const luma = new Float32Array(PIXEL_COUNT);
const edgeX = new Float32Array(PIXEL_COUNT); // |Gx| highlights vertical jambs
const edgeY = new Float32Array(PIXEL_COUNT); // |Gy| highlights horizontal lintel/sill

const stride = ANALYSIS_W + 1;
const integralLuma = new Float64Array(stride * (ANALYSIS_H + 1));
const integralEdgeX = new Float64Array(stride * (ANALYSIS_H + 1));
const integralEdgeY = new Float64Array(stride * (ANALYSIS_H + 1));

const colProfile = new Float32Array(ANALYSIS_W);
const rowProfile = new Float32Array(ANALYSIS_H);

// 8x8x8 quantized RGB color histogram for wall color extraction
const HIST_BINS = 8;
const HIST_SIZE = HIST_BINS * HIST_BINS * HIST_BINS;
const histCount = new Uint32Array(HIST_SIZE);
const histSumR = new Float64Array(HIST_SIZE);
const histSumG = new Float64Array(HIST_SIZE);
const histSumB = new Float64Array(HIST_SIZE);

let offscreenCanvas: OffscreenCanvas | null = null;
let offscreenCtx: OffscreenCanvasRenderingContext2D | null = null;

interface TrackedBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence: number;
}

let previousBox: TrackedBox | null = null;

function ensureOffscreenContext(): OffscreenCanvasRenderingContext2D | null {
  if (offscreenCtx) return offscreenCtx;
  if (typeof OffscreenCanvas === "undefined") return null;
  offscreenCanvas = new OffscreenCanvas(ANALYSIS_W, ANALYSIS_H);
  offscreenCtx = offscreenCanvas.getContext("2d", {
    willReadFrequently: true,
  });
  return offscreenCtx;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function rectSum(
  integral: Float64Array,
  x1: number,
  y1: number,
  x2: number,
  y2: number
): number {
  const cx1 = clamp(x1, 0, ANALYSIS_W);
  const cy1 = clamp(y1, 0, ANALYSIS_H);
  const cx2 = clamp(x2, cx1, ANALYSIS_W);
  const cy2 = clamp(y2, cy1, ANALYSIS_H);
  return (
    integral[cy2 * stride + cx2] -
    integral[cy1 * stride + cx2] -
    integral[cy2 * stride + cx1] +
    integral[cy1 * stride + cx1]
  );
}

function rectMean(
  integral: Float64Array,
  x1: number,
  y1: number,
  x2: number,
  y2: number
): number {
  const area = Math.max(1, (x2 - x1) * (y2 - y1));
  return rectSum(integral, x1, y1, x2, y2) / area;
}

function rgbToHsl(r: number, g: number, b: number): [number, number, number] {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const l = (max + min) / 2;

  if (max === min) {
    return [0, 0, Math.round(l * 100)];
  }

  const d = max - min;
  const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
  let h = 0;

  if (max === rn) {
    h = (gn - bn) / d + (gn < bn ? 6 : 0);
  } else if (max === gn) {
    h = (bn - rn) / d + 2;
  } else {
    h = (rn - gn) / d + 4;
  }

  return [Math.round(h * 60), Math.round(s * 100), Math.round(l * 100)];
}

function rgbToHex(r: number, g: number, b: number): string {
  const toHex = (c: number) =>
    clamp(Math.round(c), 0, 255).toString(16).padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`.toUpperCase();
}

function classifyUndertone(
  h: number,
  s: number,
  r: number,
  b: number
): WallUndertone {
  if (s < 10) {
    if (r - b > 8) return "warm";
    if (b - r > 8) return "cool";
    return "neutral";
  }
  if ((h >= 0 && h <= 65) || h >= 315) return "warm";
  if (h >= 150 && h <= 275) return "cool";
  return "neutral";
}

function pickTopPeaks(
  profile: Float32Array,
  start: number,
  end: number,
  count: number,
  minDistance: number
): number[] {
  const candidates: Array<{ idx: number; val: number }> = [];
  for (let i = start; i <= end; i++) {
    const val = profile[i];
    const prev = i > 0 ? profile[i - 1] : 0;
    const next = i < profile.length - 1 ? profile[i + 1] : 0;
    if (val >= prev && val >= next && val > 0) {
      candidates.push({ idx: i, val });
    }
  }
  candidates.sort((a, b) => b.val - a.val);

  const picked: number[] = [];
  for (let i = 0; i < candidates.length && picked.length < count; i++) {
    const pos = candidates[i].idx;
    let tooClose = false;
    for (let j = 0; j < picked.length; j++) {
      if (Math.abs(picked[j] - pos) < minDistance) {
        tooClose = true;
        break;
      }
    }
    if (!tooClose) picked.push(pos);
  }
  return picked;
}

/**
 * Estimates gentle perspective tilt on each border by comparing the dominant
 * gradient peak position on the first half vs second half of the border.
 */
function refineCornersFromBox(
  x1: number,
  y1: number,
  x2: number,
  y2: number
): QuadCorners {
  const w = Math.max(8, x2 - x1);
  const h = Math.max(8, y2 - y1);
  const searchY = Math.max(2, Math.min(8, Math.round(h * 0.08)));
  const searchX = Math.max(2, Math.min(8, Math.round(w * 0.08)));
  const midX = Math.round((x1 + x2) * 0.5);
  const midY = Math.round((y1 + y2) * 0.5);

  const findRowPeak = (rx1: number, rx2: number, centerY: number): number => {
    let bestY = centerY;
    let bestScore = -1;
    const lo = clamp(centerY - searchY, 2, ANALYSIS_H - 3);
    const hi = clamp(centerY + searchY, 2, ANALYSIS_H - 3);
    for (let y = lo; y <= hi; y++) {
      const score = rectMean(integralEdgeY, rx1, y, rx2, y + 1);
      if (score > bestScore) {
        bestScore = score;
        bestY = y;
      }
    }
    return bestY;
  };

  const findColPeak = (ry1: number, ry2: number, centerX: number): number => {
    let bestX = centerX;
    let bestScore = -1;
    const lo = clamp(centerX - searchX, 2, ANALYSIS_W - 3);
    const hi = clamp(centerX + searchX, 2, ANALYSIS_W - 3);
    for (let x = lo; x <= hi; x++) {
      const score = rectMean(integralEdgeX, x, ry1, x + 1, ry2);
      if (score > bestScore) {
        bestScore = score;
        bestX = x;
      }
    }
    return bestX;
  };

  const topLeftY = findRowPeak(x1, midX, y1);
  const topRightY = findRowPeak(midX, x2, y1);
  const botLeftY = findRowPeak(x1, midX, y2);
  const botRightY = findRowPeak(midX, x2, y2);

  const leftTopX = findColPeak(y1, midY, x1);
  const leftBotX = findColPeak(midY, y2, x1);
  const rightTopX = findColPeak(y1, midY, x2);
  const rightBotX = findColPeak(midY, y2, x2);

  // Damp tilt slightly so noisy textures never warp the quad excessively
  const damp = 0.65;
  const tlX = clamp(x1 + (leftTopX - x1) * damp, 2, ANALYSIS_W - 4);
  const tlY = clamp(y1 + (topLeftY - y1) * damp, 2, ANALYSIS_H - 4);
  const trX = clamp(x2 + (rightTopX - x2) * damp, tlX + 12, ANALYSIS_W - 2);
  const trY = clamp(y1 + (topRightY - y1) * damp, 2, ANALYSIS_H - 4);
  const blX = clamp(x1 + (leftBotX - x1) * damp, 2, ANALYSIS_W - 4);
  const blY = clamp(y2 + (botLeftY - y2) * damp, tlY + 12, ANALYSIS_H - 2);
  const brX = clamp(x2 + (rightBotX - x2) * damp, blX + 12, ANALYSIS_W - 2);
  const brY = clamp(y2 + (botRightY - y2) * damp, trY + 12, ANALYSIS_H - 2);

  return {
    topLeft: { x: tlX / ANALYSIS_W, y: tlY / ANALYSIS_H },
    topRight: { x: trX / ANALYSIS_W, y: trY / ANALYSIS_H },
    bottomRight: { x: brX / ANALYSIS_W, y: brY / ANALYSIS_H },
    bottomLeft: { x: blX / ANALYSIS_W, y: blY / ANALYSIS_H },
  };
}

/**
 * Extracts dominant wall color from pixels surrounding the detected window
 * (avoiding bright window glass) plus overall room brightness.
 */
function extractRoomLighting(
  rgba: Uint8ClampedArray,
  windowBox: { x1: number; y1: number; x2: number; y2: number } | null
): RoomLightingTelemetry {
  histCount.fill(0);
  histSumR.fill(0);
  histSumG.fill(0);
  histSumB.fill(0);

  let wallLumaSum = 0;
  let wallSampleCount = 0;
  let totalLumaSum = 0;

  // Exclude the interior of the detected window so we sample the surrounding wall
  const ex1 = windowBox ? windowBox.x1 - 3 : Math.round(ANALYSIS_W * 0.28);
  const ey1 = windowBox ? windowBox.y1 - 3 : Math.round(ANALYSIS_H * 0.22);
  const ex2 = windowBox ? windowBox.x2 + 3 : Math.round(ANALYSIS_W * 0.72);
  const ey2 = windowBox ? windowBox.y2 + 3 : Math.round(ANALYSIS_H * 0.78);

  for (let y = 2; y < ANALYSIS_H - 2; y += 2) {
    for (let x = 2; x < ANALYSIS_W - 2; x += 2) {
      const pIdx = y * ANALYSIS_W + x;
      const yVal = luma[pIdx];
      totalLumaSum += yVal;

      const insideWindow = x >= ex1 && x <= ex2 && y >= ey1 && y <= ey2;
      if (insideWindow) continue;

      const offset = pIdx * 4;
      const r = rgba[offset];
      const g = rgba[offset + 1];
      const b = rgba[offset + 2];

      wallLumaSum += yVal;
      wallSampleCount++;

      // Ignore blown-out highlights and crushed black shadows for wall swatch accuracy
      if (yVal < 18 || yVal > 246) continue;

      const br = r >> 5;
      const bg = g >> 5;
      const bb = b >> 5;
      const bin = (br << 6) | (bg << 3) | bb;
      histCount[bin]++;
      histSumR[bin] += r;
      histSumG[bin] += g;
      histSumB[bin] += b;
    }
  }

  let bestBin = -1;
  let bestBinCount = 0;
  for (let i = 0; i < HIST_SIZE; i++) {
    if (histCount[i] > bestBinCount) {
      bestBinCount = histCount[i];
      bestBin = i;
    }
  }

  let avgR = 205;
  let avgG = 202;
  let avgB = 196;
  if (bestBin >= 0 && bestBinCount > 0) {
    avgR = Math.round(histSumR[bestBin] / bestBinCount);
    avgG = Math.round(histSumG[bestBin] / bestBinCount);
    avgB = Math.round(histSumB[bestBin] / bestBinCount);
  }

  const totalSamples = Math.max(
    1,
    Math.floor((ANALYSIS_H - 4) / 2) * Math.floor((ANALYSIS_W - 4) / 2)
  );
  const meanWallLuma =
    wallSampleCount > 0
      ? wallLumaSum / wallSampleCount
      : totalLumaSum / totalSamples;
  const meanRoomLuma = totalLumaSum / totalSamples;

  // Weighted brightness combines ambient room luminance and wall reflectance
  const brightness = Math.round(
    clamp(((meanWallLuma * 0.65 + meanRoomLuma * 0.35) / 255) * 100, 0, 100)
  );

  const wallHsl = rgbToHsl(avgR, avgG, avgB);
  const wallUndertone = classifyUndertone(wallHsl[0], wallHsl[1], avgR, avgB);
  const lightingLevel: LightingLevel =
    brightness < 38 ? "dim" : brightness > 70 ? "bright" : "balanced";

  return {
    wallRgb: [avgR, avgG, avgB],
    wallHex: rgbToHex(avgR, avgG, avgB),
    wallHsl,
    wallUndertone,
    brightness,
    lightingLevel,
  };
}

/**
 * Core CV pipeline: luminance -> Sobel gradients -> integral images ->
 * multi-proposal window rectangle scoring -> perspective corner refinement.
 */
function analyzeRgbaBuffer(
  rgba: Uint8ClampedArray,
  timestamp: number
): WindowDetectionResult {
  const t0 = performance.now();

  // 1. Grayscale luminance buffer
  let globalLumaSum = 0;
  for (let i = 0; i < PIXEL_COUNT; i++) {
    const o = i * 4;
    const y = 0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2];
    luma[i] = y;
    globalLumaSum += y;
  }
  const globalMeanLuma = globalLumaSum / PIXEL_COUNT;

  // 2. Sobel directional edge magnitudes (|Gx| and |Gy|)
  edgeX.fill(0);
  edgeY.fill(0);
  colProfile.fill(0);
  rowProfile.fill(0);

  for (let y = 1; y < ANALYSIS_H - 1; y++) {
    const rowOff = y * ANALYSIS_W;
    const prevOff = (y - 1) * ANALYSIS_W;
    const nextOff = (y + 1) * ANALYSIS_W;

    for (let x = 1; x < ANALYSIS_W - 1; x++) {
      const tl = luma[prevOff + x - 1];
      const tc = luma[prevOff + x];
      const tr = luma[prevOff + x + 1];
      const ml = luma[rowOff + x - 1];
      const mr = luma[rowOff + x + 1];
      const bl = luma[nextOff + x - 1];
      const bc = luma[nextOff + x];
      const br = luma[nextOff + x + 1];

      const gx = Math.abs(-tl - 2 * ml - bl + tr + 2 * mr + br) * 0.25;
      const gy = Math.abs(-tl - 2 * tc - tr + bl + 2 * bc + br) * 0.25;

      edgeX[rowOff + x] = gx;
      edgeY[rowOff + x] = gy;
      colProfile[x] += gx;
      rowProfile[y] += gy;
    }
  }

  // 3. Build integral images for O(1) region statistics
  integralLuma.fill(0);
  integralEdgeX.fill(0);
  integralEdgeY.fill(0);

  for (let y = 0; y < ANALYSIS_H; y++) {
    let accL = 0;
    let accX = 0;
    let accY = 0;
    const rowSrc = y * ANALYSIS_W;
    const rowCur = (y + 1) * stride;
    const rowPrev = y * stride;

    for (let x = 0; x < ANALYSIS_W; x++) {
      accL += luma[rowSrc + x];
      accX += edgeX[rowSrc + x];
      accY += edgeY[rowSrc + x];

      integralLuma[rowCur + x + 1] = integralLuma[rowPrev + x + 1] + accL;
      integralEdgeX[rowCur + x + 1] = integralEdgeX[rowPrev + x + 1] + accX;
      integralEdgeY[rowCur + x + 1] = integralEdgeY[rowPrev + x + 1] + accY;
    }
  }

  // 4. Propose candidate vertical & horizontal window frame borders
  const xMargin = Math.round(ANALYSIS_W * 0.05);
  const yMargin = Math.round(ANALYSIS_H * 0.05);
  const midX = Math.round(ANALYSIS_W * 0.5);
  const midY = Math.round(ANALYSIS_H * 0.5);

  const leftPeaks = pickTopPeaks(colProfile, xMargin, midX - 4, 4, 8);
  const rightPeaks = pickTopPeaks(
    colProfile,
    midX + 4,
    ANALYSIS_W - xMargin,
    4,
    8
  );
  const topPeaks = pickTopPeaks(rowProfile, yMargin, midY - 4, 4, 8);
  const botPeaks = pickTopPeaks(
    rowProfile,
    midY + 4,
    ANALYSIS_H - yMargin,
    4,
    8
  );

  // Add bright-glass bounding box proposal (handles sunlit windows cleanly)
  const brightThreshold = Math.min(235, globalMeanLuma + 28);
  let bMinX = ANALYSIS_W;
  let bMaxX = 0;
  let bMinY = ANALYSIS_H;
  let bMaxY = 0;
  let brightCount = 0;
  for (let y = yMargin; y < ANALYSIS_H - yMargin; y += 2) {
    for (let x = xMargin; x < ANALYSIS_W - xMargin; x += 2) {
      if (luma[y * ANALYSIS_W + x] >= brightThreshold) {
        brightCount++;
        if (x < bMinX) bMinX = x;
        if (x > bMaxX) bMaxX = x;
        if (y < bMinY) bMinY = y;
        if (y > bMaxY) bMaxY = y;
      }
    }
  }

  const candidateBoxes: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];

  if (brightCount > 60 && bMaxX - bMinX > 28 && bMaxY - bMinY > 24) {
    candidateBoxes.push({ x1: bMinX, y1: bMinY, x2: bMaxX, y2: bMaxY });
  }

  if (previousBox) {
    candidateBoxes.push({
      x1: previousBox.x1,
      y1: previousBox.y1,
      x2: previousBox.x2,
      y2: previousBox.y2,
    });
  }

  for (let li = 0; li < leftPeaks.length; li++) {
    for (let ri = 0; ri < rightPeaks.length; ri++) {
      const x1 = leftPeaks[li];
      const x2 = rightPeaks[ri];
      const w = x2 - x1;
      if (w < ANALYSIS_W * 0.22 || w > ANALYSIS_W * 0.88) continue;

      for (let ti = 0; ti < topPeaks.length; ti++) {
        for (let bi = 0; bi < botPeaks.length; bi++) {
          const y1 = topPeaks[ti];
          const y2 = botPeaks[bi];
          const h = y2 - y1;
          if (h < ANALYSIS_H * 0.24 || h > ANALYSIS_H * 0.88) continue;

          const aspect = w / h;
          if (aspect < 0.35 || aspect > 2.8) continue;

          candidateBoxes.push({ x1, y1, x2, y2 });
        }
      }
    }
  }

  // 5. Score every candidate rectangle using border alignment + wall contrast
  let bestScore = -1;
  let bestBox: { x1: number; y1: number; x2: number; y2: number } | null = null;
  const band = 2;
  const ring = 8;

  for (let i = 0; i < candidateBoxes.length; i++) {
    const { x1, y1, x2, y2 } = candidateBoxes[i];

    const topEdge = rectMean(integralEdgeY, x1, y1 - band, x2, y1 + band + 1);
    const botEdge = rectMean(integralEdgeY, x1, y2 - band, x2, y2 + band + 1);
    const leftEdge = rectMean(integralEdgeX, x1 - band, y1, x1 + band + 1, y2);
    const rightEdge = rectMean(integralEdgeX, x2 - band, y1, x2 + band + 1, y2);

    // Require balanced support across all 4 borders (harmonic-like penalty on weak side)
    const minBorder = Math.min(topEdge, botEdge, leftEdge, rightEdge);
    const meanBorder = (topEdge + botEdge + leftEdge + rightEdge) * 0.25;
    const edgeScore = clamp((meanBorder * 0.7 + minBorder * 0.3) / 42, 0, 1);

    // Interior vs outer wall luminance contrast (windows stand out from walls)
    const innerLuma = rectMean(integralLuma, x1 + 2, y1 + 2, x2 - 2, y2 - 2);
    const outerSum =
      rectSum(integralLuma, x1 - ring, y1 - ring, x2 + ring, y2 + ring) -
      rectSum(integralLuma, x1, y1, x2, y2);
    const outerArea = Math.max(
      1,
      (Math.min(ANALYSIS_W, x2 + ring) - Math.max(0, x1 - ring)) *
        (Math.min(ANALYSIS_H, y2 + ring) - Math.max(0, y1 - ring)) -
        (x2 - x1) * (y2 - y1)
    );
    const outerLuma = outerSum / outerArea;
    const contrastDiff = innerLuma - outerLuma;
    // Slight preference for bright daylight windows while still supporting dark glass
    const contrastScore = clamp(
      (contrastDiff > 0 ? contrastDiff * 1.15 : Math.abs(contrastDiff) * 0.75) /
        75,
      0,
      1
    );

    // Gentle center & plausible size prior
    const cx = (x1 + x2) * 0.5 / ANALYSIS_W;
    const cy = (y1 + y2) * 0.5 / ANALYSIS_H;
    const centerDist = Math.hypot(cx - 0.5, cy - 0.48);
    const centerPrior = clamp(1 - centerDist * 1.25, 0.3, 1);

    // Temporal continuity bonus keeps tracking steady across consecutive frames
    let temporalBonus = 0;
    if (previousBox) {
      const boxDist =
        (Math.abs(x1 - previousBox.x1) +
          Math.abs(y1 - previousBox.y1) +
          Math.abs(x2 - previousBox.x2) +
          Math.abs(y2 - previousBox.y2)) /
        (4 * ANALYSIS_W);
      temporalBonus = clamp(1 - boxDist * 5, 0, 1) * 0.14;
    }

    const totalScore =
      edgeScore * 0.5 +
      contrastScore * 0.32 +
      centerPrior * 0.18 +
      temporalBonus;

    if (totalScore > bestScore) {
      bestScore = totalScore;
      bestBox = { x1, y1, x2, y2 };
    }
  }

  const confidence = clamp(bestScore, 0, 1);
  const detected = bestBox !== null && confidence >= 0.36;

  let corners: QuadCorners = DEFAULT_NORMALIZED_QUAD;
  if (detected && bestBox) {
    previousBox = { ...bestBox, confidence };
    corners = refineCornersFromBox(
      bestBox.x1,
      bestBox.y1,
      bestBox.x2,
      bestBox.y2
    );
  } else if (previousBox) {
    // Gracefully decay confidence before releasing the tracked box
    previousBox.confidence *= 0.88;
    if (previousBox.confidence < 0.2) {
      previousBox = null;
    } else {
      corners = refineCornersFromBox(
        previousBox.x1,
        previousBox.y1,
        previousBox.x2,
        previousBox.y2
      );
    }
  }

  const lighting = extractRoomLighting(rgba, detected ? bestBox : previousBox);
  const inferenceMs = Math.round((performance.now() - t0) * 10) / 10;

  return {
    detected,
    confidence: Math.round(confidence * 100) / 100,
    corners,
    lighting,
    inferenceMs,
    timestamp,
  };
}

/** Nearest-neighbor downscale fallback for browsers without OffscreenCanvas */
function downscaleRgbaToAnalysis(
  src: Uint8ClampedArray,
  srcW: number,
  srcH: number
): Uint8ClampedArray {
  if (srcW === ANALYSIS_W && srcH === ANALYSIS_H) return src;
  const out = new Uint8ClampedArray(PIXEL_COUNT * 4);
  for (let y = 0; y < ANALYSIS_H; y++) {
    const sy = Math.min(srcH - 1, Math.floor((y * srcH) / ANALYSIS_H));
    for (let x = 0; x < ANALYSIS_W; x++) {
      const sx = Math.min(srcW - 1, Math.floor((x * srcW) / ANALYSIS_W));
      const si = (sy * srcW + sx) * 4;
      const di = (y * ANALYSIS_W + x) * 4;
      out[di] = src[si];
      out[di + 1] = src[si + 1];
      out[di + 2] = src[si + 2];
      out[di + 3] = 255;
    }
  }
  return out;
}

workerScope.onmessage = (event: MessageEvent<WorkerRequestMessage>) => {
  const msg = event.data;

  if (msg.type === "reset") {
    previousBox = null;
    return;
  }

  if (msg.type === "frame-bitmap") {
    const { bitmap, timestamp } = msg;
    try {
      const ctx = ensureOffscreenContext();
      if (!ctx) return;
      ctx.drawImage(bitmap, 0, 0, ANALYSIS_W, ANALYSIS_H);
      const imageData = ctx.getImageData(0, 0, ANALYSIS_W, ANALYSIS_H);
      const result = analyzeRgbaBuffer(imageData.data, timestamp);
      workerScope.postMessage({ type: "result", payload: result });
    } finally {
      bitmap.close();
    }
    return;
  }

  if (msg.type === "frame-rgba") {
    const raw = new Uint8ClampedArray(msg.buffer);
    const scaled = downscaleRgbaToAnalysis(raw, msg.width, msg.height);
    const result = analyzeRgbaBuffer(scaled, msg.timestamp);
    workerScope.postMessage({ type: "result", payload: result });
  }
};
