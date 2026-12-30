/**
 * High-speed transparent HTML5 <canvas> overlay renderer (30-60 FPS).
 *
 * Maps normalized video-space window corners to viewport coordinates matching
 * CSS `object-cover` video scaling, warps the selected curtain texture with a
 * subdivided perspective triangle mesh, and draws subtle drapery shading +
 * minimal AR tracking reticles without touching or re-drawing the <video>.
 */

import { Point2D, QuadCorners, WebArCategory } from "./types";

export interface OverlayRenderOptions {
  /** Base fabric opacity in [0, 1] */
  opacity: number;
  /** Curtain category controls sheer translucency and pleat/roller styling */
  category: WebArCategory;
  /** Whether a confident window lock is active */
  detected: boolean;
  /** Whether tracking is currently frozen/locked by the user */
  trackingLocked: boolean;
  /** Detection confidence in [0, 1] */
  confidence: number;
  /** Grid subdivisions per axis (10 gives smooth perspective at 60 FPS) */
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

/**
 * Slightly expands triangle clip vertices away from centroid by ~0.5px to
 * eliminate sub-pixel seam hairlines between adjacent perspective triangles.
 */
function expandTriangle(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  px = 0.5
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
  const denom = sx0 * (sy1 - sy2) - sx1 * sy0 + sx1 * sy2 + sx2 * (sy0 - sy1);
  if (Math.abs(denom) < 0.0001) return;

  const [ex0, ey0, ex1, ey1, ex2, ey2] = expandTriangle(
    dx0,
    dy0,
    dx1,
    dy1,
    dx2,
    dy2,
    0.55
  );

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(ex0, ey0);
  ctx.lineTo(ex1, ey1);
  ctx.lineTo(ex2, ey2);
  ctx.closePath();
  ctx.clip();

  const m11 =
    -(sy0 * (dx1 - dx2) - sy1 * dx0 + sy1 * dx2 + sy2 * (dx0 - dx1)) / denom;
  const m12 =
    (sy1 * dy0 - sy2 * dy0 - sy0 * dy1 + sy2 * dy1 + sy0 * dy2 - sy1 * dy2) /
    denom;
  const m21 =
    (sx0 * (dx1 - dx2) - sx1 * dx0 + sx1 * dx2 + sx2 * (dx0 - dx1)) / denom;
  const m22 =
    -(sx1 * dy0 - sx2 * dy0 - sx0 * dy1 + sx2 * dy1 + sx0 * dy2 - sx1 * dy2) /
    denom;
  const dx =
    (sx0 * (sy2 * dx1 - sy1 * dx2) +
      sy0 * (sx1 * dx2 - sx2 * dx1) +
      (sx2 * sy1 - sx1 * sy2) * dx0) /
    denom;
  const dy =
    (sx0 * (sy2 * dy1 - sy1 * dy2) +
      sy0 * (sx1 * dy2 - sx2 * dy1) +
      (sx2 * sy1 - sx1 * sy2) * dy0) /
    denom;

  ctx.transform(m11, m12, m21, m22, dx, dy);
  ctx.drawImage(img, 0, 0);
  ctx.restore();
}

function drawDraperyAccents(
  ctx: CanvasRenderingContext2D,
  corners: QuadCorners,
  category: WebArCategory,
  opacity: number
): void {
  const { topLeft: tl, topRight: tr, bottomRight: br, bottomLeft: bl } = corners;

  ctx.save();
  // Clip accents strictly to the curtain quad
  ctx.beginPath();
  ctx.moveTo(tl.x, tl.y);
  ctx.lineTo(tr.x, tr.y);
  ctx.lineTo(br.x, br.y);
  ctx.lineTo(bl.x, bl.y);
  ctx.closePath();
  ctx.clip();

  if (category !== "rollers") {
    // Soft vertical fold shading gives flat textures natural depth
    const pleats = category === "sheers" ? 10 : 8;
    for (let i = 0; i < pleats; i++) {
      const u0 = i / pleats;
      const u1 = (i + 0.5) / pleats;
      const u2 = (i + 1) / pleats;
      const t0 = bilinearPoint(corners, u0, 0);
      const t1 = bilinearPoint(corners, u1, 0);
      const t2 = bilinearPoint(corners, u2, 0);
      const b0 = bilinearPoint(corners, u0, 1);
      const b1 = bilinearPoint(corners, u1, 1);
      const b2 = bilinearPoint(corners, u2, 1);

      const shadeAlpha = (category === "sheers" ? 0.06 : 0.11) * opacity;
      const grad = ctx.createLinearGradient(t0.x, t0.y, t2.x, t2.y);
      grad.addColorStop(0, `rgba(0, 0, 0, ${shadeAlpha})`);
      grad.addColorStop(0.5, `rgba(255, 255, 255, ${shadeAlpha * 0.45})`);
      grad.addColorStop(1, `rgba(0, 0, 0, ${shadeAlpha})`);

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.moveTo(t0.x, t0.y);
      ctx.lineTo(t1.x, t1.y);
      ctx.lineTo(t2.x, t2.y);
      ctx.lineTo(b2.x, b2.y);
      ctx.lineTo(b1.x, b1.y);
      ctx.lineTo(b0.x, b0.y);
      ctx.closePath();
      ctx.fill();
    }
  }

  // Soft top shadow under curtain rod / cassette header
  const topGrad = ctx.createLinearGradient(
    (tl.x + tr.x) * 0.5,
    (tl.y + tr.y) * 0.5,
    (tl.x + tr.x) * 0.5,
    (tl.y + tr.y) * 0.5 + 22
  );
  topGrad.addColorStop(0, `rgba(0, 0, 0, ${0.32 * opacity})`);
  topGrad.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.fillStyle = topGrad;
  ctx.fillRect(
    Math.min(tl.x, bl.x) - 4,
    Math.min(tl.y, tr.y) - 4,
    Math.max(tr.x, br.x) - Math.min(tl.x, bl.x) + 8,
    30
  );
  ctx.restore();

  // Subtle metallic curtain rod along top edge
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(tl.x - 8, tl.y - 2);
  ctx.lineTo(tr.x + 8, tr.y - 2);
  ctx.strokeStyle = "rgba(18, 22, 34, 0.78)";
  ctx.lineWidth = category === "rollers" ? 5 : 3.5;
  ctx.lineCap = "round";
  ctx.stroke();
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
    ? "rgba(206, 111, 255, 0.9)"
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
      const d = Math.min(armLen, len * 0.25);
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
    const imgW = curtainImage.naturalWidth;
    const imgH = curtainImage.naturalHeight;
    const steps = Math.max(4, options.subdivisions ?? 10);

    // Sheers stay naturally airy so outdoor light filters subtly through
    const effectiveOpacity =
      options.category === "sheers"
        ? Math.min(options.opacity, 0.78)
        : Math.max(0.25, Math.min(1, options.opacity));

    const grid: Point2D[][] = new Array(steps + 1);
    for (let r = 0; r <= steps; r++) {
      const v = r / steps;
      const row: Point2D[] = new Array(steps + 1);
      for (let c = 0; c <= steps; c++) {
        row[c] = bilinearPoint(corners, c / steps, v);
      }
      grid[r] = row;
    }

    ctx.save();
    ctx.globalAlpha = effectiveOpacity;

    for (let r = 0; r < steps; r++) {
      const v0 = (r / steps) * imgH;
      const v1 = ((r + 1) / steps) * imgH;

      for (let c = 0; c < steps; c++) {
        const u0 = (c / steps) * imgW;
        const u1 = ((c + 1) / steps) * imgW;

        const p00 = grid[r][c];
        const p10 = grid[r][c + 1];
        const p11 = grid[r + 1][c + 1];
        const p01 = grid[r + 1][c];

        drawTexturedTriangle(
          ctx,
          curtainImage,
          u0,
          v0,
          u1,
          v0,
          u1,
          v1,
          p00.x,
          p00.y,
          p10.x,
          p10.y,
          p11.x,
          p11.y
        );
        drawTexturedTriangle(
          ctx,
          curtainImage,
          u0,
          v0,
          u1,
          v1,
          u0,
          v1,
          p00.x,
          p00.y,
          p11.x,
          p11.y,
          p01.x,
          p01.y
        );
      }
    }

    ctx.restore();

    drawDraperyAccents(ctx, corners, options.category, effectiveOpacity);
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
