/**
 * High-speed transparent HTML5 <canvas> overlay renderer (30-60 FPS).
 *
 * Maps normalized video-space window corners to viewport coordinates matching
 * CSS `object-cover` video scaling, warps the pure curtain fabric texture with
 * an exact subdivided affine triangle mesh, and renders realistic drapery folds,
 * paired curtain panels, rod/cassette hardware, and minimal AR tracking guides.
 */

import { Point2D, QuadCorners, WebArCategory } from "./types";

export interface OverlayRenderOptions {
  /** Base fabric opacity in [0, 1] */
  opacity: number;
  /** Curtain category controls sheer translucency and drape/roller styling */
  category: WebArCategory;
  /** Whether a confident window lock is active */
  detected: boolean;
  /** Whether tracking is currently frozen/locked by the user */
  trackingLocked: boolean;
  /** Detection confidence in [0, 1] */
  confidence: number;
  /** Grid subdivisions per axis (8-10 gives crisp perspective at 60 FPS) */
  subdivisions?: number;
  /** Whether to draw minimal corner tracking brackets */
  showTrackingGuides?: boolean;
}

/**
 * Projects normalized [0, 1] coordinates from raw video frame space into
 * displayed canvas pixel space matching CSS `object-cover` framing.
 */
export function mapNormalizedQuadToCanvas(
  quad: QuadCorners,
  videoWidth: number,
  videoHeight: number,
  canvasWidth: number,
  canvasHeight: number,
  mirrored = false
): QuadCorners {
  if (
    videoWidth <= 0 ||
    videoHeight <= 0 ||
    canvasWidth <= 0 ||
    canvasHeight <= 0
  ) {
    return {
      topLeft: { x: canvasWidth * 0.2, y: canvasHeight * 0.16 },
      topRight: { x: canvasWidth * 0.8, y: canvasHeight * 0.16 },
      bottomRight: { x: canvasWidth * 0.8, y: canvasHeight * 0.78 },
      bottomLeft: { x: canvasWidth * 0.2, y: canvasHeight * 0.78 },
    };
  }

  const scale = Math.max(canvasWidth / videoWidth, canvasHeight / videoHeight);
  const renderedW = videoWidth * scale;
  const renderedH = videoHeight * scale;
  const offsetX = (canvasWidth - renderedW) * 0.5;
  const offsetY = (canvasHeight - renderedH) * 0.5;

  const project = (pt: Point2D): Point2D => {
    const nx = mirrored ? 1 - pt.x : pt.x;
    return {
      x: offsetX + nx * renderedW,
      y: offsetY + pt.y * renderedH,
    };
  };

  if (mirrored) {
    return {
      topLeft: project(quad.topRight),
      topRight: project(quad.topLeft),
      bottomRight: project(quad.bottomLeft),
      bottomLeft: project(quad.bottomRight),
    };
  }

  return {
    topLeft: project(quad.topLeft),
    topRight: project(quad.topRight),
    bottomRight: project(quad.bottomRight),
    bottomLeft: project(quad.bottomLeft),
  };
}

function bilinearPoint(corners: QuadCorners, u: number, v: number): Point2D {
  const { topLeft: tl, topRight: tr, bottomRight: br, bottomLeft: bl } = corners;
  const topX = tl.x + (tr.x - tl.x) * u;
  const topY = tl.y + (tr.y - tl.y) * u;
  const botX = bl.x + (br.x - bl.x) * u;
  const botY = bl.y + (br.y - bl.y) * u;
  return {
    x: topX + (botX - topX) * v,
    y: topY + (botY - topY) * v,
  };
}

/** Extracts a horizontal sub-quad [uStart..uEnd] from a full window quad */
function sliceQuadHorizontal(
  corners: QuadCorners,
  uStart: number,
  uEnd: number
): QuadCorners {
  return {
    topLeft: bilinearPoint(corners, uStart, 0),
    topRight: bilinearPoint(corners, uEnd, 0),
    bottomRight: bilinearPoint(corners, uEnd, 1),
    bottomLeft: bilinearPoint(corners, uStart, 1),
  };
}

/**
 * Slightly expands triangle clip vertices outward by ~0.6px to prevent
 * anti-aliased sub-pixel hairline seams between adjacent triangles.
 */
function expandTriangle(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  px = 0.6
): [number, number, number, number, number, number] {
  const cx = (x0 + x1 + x2) / 3;
  const cy = (y0 + y1 + y2) / 3;

  const push = (x: number, y: number): [number, number] => {
    const dx = x - cx;
    const dy = y - cy;
    const len = Math.hypot(dx, dy);
    if (len < 0.001) return [x, y];
    return [x + (dx / len) * px, y + (dy / len) * px];
  };

  const [ex0, ey0] = push(x0, y0);
  const [ex1, ey1] = push(x1, y1);
  const [ex2, ey2] = push(x2, y2);
  return [ex0, ey0, ex1, ey1, ex2, ey2];
}

/**
 * Exact 2D affine texture mapping for a single triangle.
 * Solves:
 *   a * sx + c * sy + e = dx
 *   b * sx + d * sy + f = dy
 * directly via 2x2 delta inversion so vertex mapping is mathematically exact.
 */
function drawTexturedTriangle(
  ctx: CanvasRenderingContext2D,
  img: CanvasImageSource,
  sx0: number,
  sy0: number,
  sx1: number,
  sy1: number,
  sx2: number,
  sy2: number,
  dx0: number,
  dy0: number,
  dx1: number,
  dy1: number,
  dx2: number,
  dy2: number
): void {
  const dsx1 = sx1 - sx0;
  const dsy1 = sy1 - sy0;
  const dsx2 = sx2 - sx0;
  const dsy2 = sy2 - sy0;

  const det = dsx1 * dsy2 - dsx2 * dsy1;
  if (Math.abs(det) < 0.0001) return;

  const ddx1 = dx1 - dx0;
  const ddy1 = dy1 - dy0;
  const ddx2 = dx2 - dx0;
  const ddy2 = dy2 - dy0;

  const invDet = 1 / det;
  const a = (ddx1 * dsy2 - ddx2 * dsy1) * invDet;
  const c = (dsx1 * ddx2 - dsx2 * ddx1) * invDet;
  const b = (ddy1 * dsy2 - ddy2 * dsy1) * invDet;
  const d = (dsx1 * ddy2 - dsx2 * ddy1) * invDet;
  const e = dx0 - a * sx0 - c * sy0;
  const f = dy0 - b * sx0 - d * sy0;

  const [ex0, ey0, ex1, ey1, ex2, ey2] = expandTriangle(
    dx0,
    dy0,
    dx1,
    dy1,
    dx2,
    dy2,
    0.6
  );

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(ex0, ey0);
  ctx.lineTo(ex1, ey1);
  ctx.lineTo(ex2, ey2);
  ctx.closePath();
  ctx.clip();

  ctx.transform(a, b, c, d, e, f);
  ctx.drawImage(img, 0, 0);
  ctx.restore();
}

/** Warps an entire fabric texture onto a target quadrilateral using a subdivided mesh */
function warpTextureOntoQuad(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  corners: QuadCorners,
  stepsX: number,
  stepsY: number
): void {
  const imgW = img.naturalWidth;
  const imgH = img.naturalHeight;
  if (imgW <= 0 || imgH <= 0) return;

  const grid: Point2D[][] = new Array(stepsY + 1);
  for (let r = 0; r <= stepsY; r++) {
    const v = r / stepsY;
    const row: Point2D[] = new Array(stepsX + 1);
    for (let c = 0; c <= stepsX; c++) {
      row[c] = bilinearPoint(corners, c / stepsX, v);
    }
    grid[r] = row;
  }

  for (let r = 0; r < stepsY; r++) {
    const sy0 = (r / stepsY) * imgH;
    const sy1 = ((r + 1) / stepsY) * imgH;

    for (let c = 0; c < stepsX; c++) {
      const sx0 = (c / stepsX) * imgW;
      const sx1 = ((c + 1) / stepsX) * imgW;

      const p00 = grid[r][c];
      const p10 = grid[r][c + 1];
      const p11 = grid[r + 1][c + 1];
      const p01 = grid[r + 1][c];

      drawTexturedTriangle(
        ctx,
        img,
        sx0,
        sy0,
        sx1,
        sy0,
        sx1,
        sy1,
        p00.x,
        p00.y,
        p10.x,
        p10.y,
        p11.x,
        p11.y
      );
      drawTexturedTriangle(
        ctx,
        img,
        sx0,
        sy0,
        sx1,
        sy1,
        sx0,
        sy1,
        p00.x,
        p00.y,
        p11.x,
        p11.y,
        p01.x,
        p01.y
      );
    }
  }
}

/** Draws soft 3D wave pleats and top header shadow clipped inside a single panel */
function drawPanelShading(
  ctx: CanvasRenderingContext2D,
  panel: QuadCorners,
  category: WebArCategory,
  opacity: number,
  pleatCount: number
): void {
  const { topLeft: tl, topRight: tr, bottomRight: br, bottomLeft: bl } = panel;

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(tl.x, tl.y);
  ctx.lineTo(tr.x, tr.y);
  ctx.lineTo(br.x, br.y);
  ctx.lineTo(bl.x, bl.y);
  ctx.closePath();
  ctx.clip();

  if (category !== "rollers") {
    const shadeAlpha = (category === "sheers" ? 0.1 : 0.18) * opacity;
    const highlightAlpha = (category === "sheers" ? 0.1 : 0.12) * opacity;

    for (let i = 0; i < pleatCount; i++) {
      const u0 = i / pleatCount;
      const u2 = (i + 1) / pleatCount;
      const t0 = bilinearPoint(panel, u0, 0);
      const t2 = bilinearPoint(panel, u2, 0);
      const b0 = bilinearPoint(panel, u0, 1);
      const b2 = bilinearPoint(panel, u2, 1);

      const grad = ctx.createLinearGradient(t0.x, t0.y, t2.x, t2.y);
      grad.addColorStop(0, `rgba(0, 0, 0, ${shadeAlpha})`);
      grad.addColorStop(0.45, `rgba(255, 255, 255, ${highlightAlpha})`);
      grad.addColorStop(0.82, `rgba(0, 0, 0, ${shadeAlpha * 0.7})`);
      grad.addColorStop(1, `rgba(0, 0, 0, ${shadeAlpha})`);

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(t0.x, t0.y);
      ctx.lineTo(t2.x, t2.y);
      ctx.lineTo(b2.x, b2.y);
      ctx.lineTo(b0.x, b0.y);
      ctx.closePath();
      ctx.fill();
    }
  } else {
    // Subtle top-to-bottom light falloff for flat roller blinds
    const rollerGrad = ctx.createLinearGradient(
      (tl.x + tr.x) * 0.5,
      (tl.y + tr.y) * 0.5,
      (bl.x + br.x) * 0.5,
      (bl.y + br.y) * 0.5
    );
    rollerGrad.addColorStop(0, `rgba(0, 0, 0, ${0.18 * opacity})`);
    rollerGrad.addColorStop(0.15, "rgba(0, 0, 0, 0)");
    rollerGrad.addColorStop(0.92, "rgba(0, 0, 0, 0)");
    rollerGrad.addColorStop(1, `rgba(0, 0, 0, ${0.22 * opacity})`);
    ctx.fillStyle = rollerGrad;
    ctx.fill();
  }

  // Soft header shadow directly beneath the rod / cassette
  const topMidX = (tl.x + tr.x) * 0.5;
  const topMidY = (tl.y + tr.y) * 0.5;
  const botMidX = (bl.x + br.x) * 0.5;
  const botMidY = (bl.y + br.y) * 0.5;
  const panelH = Math.max(20, Math.hypot(botMidX - topMidX, botMidY - topMidY));
  const shadowDepth = Math.min(28, panelH * 0.12);
  const topGrad = ctx.createLinearGradient(
    topMidX,
    topMidY,
    topMidX + ((botMidX - topMidX) / panelH) * shadowDepth,
    topMidY + ((botMidY - topMidY) / panelH) * shadowDepth
  );
  topGrad.addColorStop(0, `rgba(0, 0, 0, ${0.34 * opacity})`);
  topGrad.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = topGrad;
  ctx.fill();

  ctx.restore();
}

/** Draws curtain rod with finials (or sleek cassette + bottom rail for rollers) */
function drawHardware(
  ctx: CanvasRenderingContext2D,
  corners: QuadCorners,
  category: WebArCategory
): void {
  const { topLeft: tl, topRight: tr, bottomRight: br, bottomLeft: bl } = corners;
  const dx = tr.x - tl.x;
  const dy = tr.y - tl.y;
  const len = Math.max(1, Math.hypot(dx, dy));
  const ux = dx / len;
  const uy = dy / len;

  ctx.save();
  if (category === "rollers") {
    // Sleek top cassette housing
    ctx.beginPath();
    ctx.moveTo(tl.x - ux * 4, tl.y - uy * 4);
    ctx.lineTo(tr.x + ux * 4, tr.y + uy * 4);
    ctx.strokeStyle = "rgba(24, 28, 40, 0.9)";
    ctx.lineWidth = 7;
    ctx.lineCap = "round";
    ctx.stroke();

    // Bottom weighted hem bar
    ctx.beginPath();
    ctx.moveTo(bl.x, bl.y);
    ctx.lineTo(br.x, br.y);
    ctx.strokeStyle = "rgba(32, 36, 48, 0.8)";
    ctx.lineWidth = 4;
    ctx.stroke();
  } else {
    // Curtain rod extending slightly past the window frame
    const overhang = Math.min(18, len * 0.04);
    const startX = tl.x - ux * overhang;
    const startY = tl.y - uy * overhang - 2;
    const endX = tr.x + ux * overhang;
    const endY = tr.y + uy * overhang - 2;

    ctx.beginPath();
    ctx.moveTo(startX, startY);
    ctx.lineTo(endX, endY);
    ctx.strokeStyle = "rgba(20, 24, 36, 0.88)";
    ctx.lineWidth = 4.5;
    ctx.lineCap = "round";
    ctx.stroke();

    // Subtle specular highlight along top of rod
    ctx.beginPath();
    ctx.moveTo(startX, startY - 1);
    ctx.lineTo(endX, endY - 1);
    ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
    ctx.lineWidth = 1.2;
    ctx.stroke();

    // End finials
    ctx.fillStyle = "rgba(30, 35, 50, 0.95)";
    ctx.beginPath();
    ctx.arc(startX, startY, 4.5, 0, Math.PI * 2);
    ctx.arc(endX, endY, 4.5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();
}

function drawTrackingBrackets(
  ctx: CanvasRenderingContext2D,
  corners: QuadCorners,
  detected: boolean,
  trackingLocked: boolean
): void {
  const { topLeft: tl, topRight: tr, bottomRight: br, bottomLeft: bl } = corners;
  const strokeColor = trackingLocked
    ? "rgba(206, 111, 255, 0.92)"
    : detected
      ? "rgba(108, 140, 255, 0.9)"
      : "rgba(255, 255, 255, 0.45)";

  ctx.save();
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2.5;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  const drawCorner = (corner: Point2D, neighborA: Point2D, neighborB: Point2D) => {
    const armLen = 18;
    const stepToward = (target: Point2D): Point2D => {
      const dx = target.x - corner.x;
      const dy = target.y - corner.y;
      const len = Math.max(1, Math.hypot(dx, dy));
      const d = Math.min(armLen, len * 0.22);
      return { x: corner.x + (dx / len) * d, y: corner.y + (dy / len) * d };
    };
    const pA = stepToward(neighborA);
    const pB = stepToward(neighborB);

    ctx.beginPath();
    ctx.moveTo(pA.x, pA.y);
    ctx.lineTo(corner.x, corner.y);
    ctx.lineTo(pB.x, pB.y);
    ctx.stroke();
  };

  drawCorner(tl, tr, bl);
  drawCorner(tr, tl, br);
  drawCorner(br, tr, bl);
  drawCorner(bl, tl, br);
  ctx.restore();
}

/**
 * Renders the curtain directly onto a transparent overlay canvas sitting above <video>.
 */
export function renderTransparentCurtainOverlay(
  ctx: CanvasRenderingContext2D,
  canvasWidth: number,
  canvasHeight: number,
  curtainImage: HTMLImageElement | null,
  corners: QuadCorners,
  options: OverlayRenderOptions
): void {
  ctx.clearRect(0, 0, canvasWidth, canvasHeight);

  if (curtainImage && curtainImage.naturalWidth > 0) {
    const steps = Math.max(4, options.subdivisions ?? 8);
    const effectiveOpacity =
      options.category === "sheers"
        ? Math.min(options.opacity, 0.72)
        : Math.max(0.3, Math.min(1, options.opacity));

    ctx.save();
    ctx.globalAlpha = effectiveOpacity;

    if (options.category === "rollers") {
      // Single continuous roller blind spanning the full window
      warpTextureOntoQuad(ctx, curtainImage, corners, steps, steps);
      ctx.restore();
      drawPanelShading(ctx, corners, "rollers", effectiveOpacity, 1);
    } else {
      // Realistic paired left & right curtain panels with subtle center parting
      const leftPanel = sliceQuadHorizontal(corners, 0, 0.494);
      const rightPanel = sliceQuadHorizontal(corners, 0.506, 1);
      const panelStepsX = Math.max(4, Math.ceil(steps * 0.5));

      warpTextureOntoQuad(ctx, curtainImage, leftPanel, panelStepsX, steps);
      warpTextureOntoQuad(ctx, curtainImage, rightPanel, panelStepsX, steps);
      ctx.restore();

      const pleatsPerPanel = options.category === "sheers" ? 5 : 4;
      drawPanelShading(
        ctx,
        leftPanel,
        options.category,
        effectiveOpacity,
        pleatsPerPanel
      );
      drawPanelShading(
        ctx,
        rightPanel,
        options.category,
        effectiveOpacity,
        pleatsPerPanel
      );
    }

    drawHardware(ctx, corners, options.category);
  }

  if (options.showTrackingGuides !== false) {
    drawTrackingBrackets(
      ctx,
      corners,
      options.detected,
      options.trackingLocked
    );
  }
}
