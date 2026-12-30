/**
 * Kalman-style adaptive exponential smoothing filter for 4-corner window tracking.
 *
 * Combines:
 *  1. Micro-jitter dead-zone damping (eliminates handheld tremor when stationary)
 *  2. Velocity-aware adaptive gain (tracks intentional camera pans smoothly)
 *  3. Confidence weighting & convexity guard (prevents flipped/collapsed quads)
 */

import { DEFAULT_NORMALIZED_QUAD, Point2D, QuadCorners } from "./types";

interface ScalarKalmanState {
  value: number;
  velocity: number;
  variance: number;
}

export interface StabilizerConfig {
  /** Minimum movement (normalized) below which gain stays tightly damped */
  deadZone: number;
  /** Minimum smoothing alpha for stationary frames (lower = steadier) */
  minAlpha: number;
  /** Maximum smoothing alpha during fast intentional camera pans */
  maxAlpha: number;
  /** Process noise Q for Kalman prediction */
  processNoise: number;
  /** Measurement noise R for Kalman correction */
  measurementNoise: number;
}

const DEFAULT_CONFIG: StabilizerConfig = {
  deadZone: 0.0045,
  minAlpha: 0.08,
  maxAlpha: 0.36,
  processNoise: 0.00018,
  measurementNoise: 0.0022,
};

function clamp01(v: number): number {
  return v < 0.01 ? 0.01 : v > 0.99 ? 0.99 : v;
}

function createScalar(initial: number): ScalarKalmanState {
  return { value: initial, velocity: 0, variance: 0.01 };
}

export class QuadCornerStabilizer {
  private readonly cfg: StabilizerConfig;
  private initialized = false;
  private lastTimestamp = 0;

  private tlX = createScalar(DEFAULT_NORMALIZED_QUAD.topLeft.x);
  private tlY = createScalar(DEFAULT_NORMALIZED_QUAD.topLeft.y);
  private trX = createScalar(DEFAULT_NORMALIZED_QUAD.topRight.x);
  private trY = createScalar(DEFAULT_NORMALIZED_QUAD.topRight.y);
  private brX = createScalar(DEFAULT_NORMALIZED_QUAD.bottomRight.x);
  private brY = createScalar(DEFAULT_NORMALIZED_QUAD.bottomRight.y);
  private blX = createScalar(DEFAULT_NORMALIZED_QUAD.bottomLeft.x);
  private blY = createScalar(DEFAULT_NORMALIZED_QUAD.bottomLeft.y);

  constructor(config?: Partial<StabilizerConfig>) {
    this.cfg = { ...DEFAULT_CONFIG, ...config };
  }

  public reset(initial: QuadCorners = DEFAULT_NORMALIZED_QUAD): void {
    this.initialized = false;
    this.lastTimestamp = 0;
    this.setImmediate(initial);
  }

  public setImmediate(corners: QuadCorners): void {
    this.tlX = createScalar(corners.topLeft.x);
    this.tlY = createScalar(corners.topLeft.y);
    this.trX = createScalar(corners.topRight.x);
    this.trY = createScalar(corners.topRight.y);
    this.brX = createScalar(corners.bottomRight.x);
    this.brY = createScalar(corners.bottomRight.y);
    this.blX = createScalar(corners.bottomLeft.x);
    this.blY = createScalar(corners.bottomLeft.y);
    this.initialized = true;
  }

  public getCurrent(): QuadCorners {
    return this.sanitizeQuad({
      topLeft: { x: this.tlX.value, y: this.tlY.value },
      topRight: { x: this.trX.value, y: this.trY.value },
      bottomRight: { x: this.brX.value, y: this.brY.value },
      bottomLeft: { x: this.blX.value, y: this.blY.value },
    });
  }

  /**
   * Feeds a new worker measurement into the stabilizer and returns the smoothed quad.
   */
  public update(
    measured: QuadCorners,
    confidence: number,
    timestamp: number
  ): QuadCorners {
    if (!this.initialized) {
      this.setImmediate(measured);
      this.lastTimestamp = timestamp;
      return this.getCurrent();
    }

    const dtSec =
      this.lastTimestamp > 0
        ? Math.min(0.25, Math.max(0.016, (timestamp - this.lastTimestamp) / 1000))
        : 0.08;
    this.lastTimestamp = timestamp;

    // Scale responsiveness gently with detection confidence
    const confScale = Math.max(0.25, Math.min(1, confidence));

    this.stepAxis(this.tlX, measured.topLeft.x, dtSec, confScale);
    this.stepAxis(this.tlY, measured.topLeft.y, dtSec, confScale);
    this.stepAxis(this.trX, measured.topRight.x, dtSec, confScale);
    this.stepAxis(this.trY, measured.topRight.y, dtSec, confScale);
    this.stepAxis(this.brX, measured.bottomRight.x, dtSec, confScale);
    this.stepAxis(this.brY, measured.bottomRight.y, dtSec, confScale);
    this.stepAxis(this.blX, measured.bottomLeft.x, dtSec, confScale);
    this.stepAxis(this.blY, measured.bottomLeft.y, dtSec, confScale);

    return this.getCurrent();
  }

  private stepAxis(
    state: ScalarKalmanState,
    measurement: number,
    dtSec: number,
    confScale: number
  ): void {
    // 1. Predict step with damped velocity
    const predictedValue = state.value + state.velocity * dtSec * 0.45;
    const predictedVariance = state.variance + this.cfg.processNoise;

    // 2. Innovation & dead-zone jitter suppression
    const residual = measurement - predictedValue;
    const absResidual = Math.abs(residual);

    // Compute Kalman gain modulated by measurement noise & confidence
    const effectiveR = this.cfg.measurementNoise / confScale;
    const kalmanGain = predictedVariance / (predictedVariance + effectiveR);

    // Adaptive alpha blends dead-zone damping with pan responsiveness
    const motionRatio =
      absResidual <= this.cfg.deadZone
        ? 0
        : Math.min(1, (absResidual - this.cfg.deadZone) / 0.04);
    const adaptiveAlpha =
      this.cfg.minAlpha +
      (this.cfg.maxAlpha - this.cfg.minAlpha) * motionRatio;

    const gain = Math.min(kalmanGain, adaptiveAlpha) * confScale;
    const nextValue = predictedValue + gain * residual;

    state.velocity = (nextValue - state.value) / dtSec;
    state.value = clamp01(nextValue);
    state.variance = (1 - gain) * predictedVariance;
  }

  /** Guarantees well-ordered, non-degenerate normalized corners */
  private sanitizeQuad(q: QuadCorners): QuadCorners {
    const minSpan = 0.14;
    const topLeft: Point2D = {
      x: clamp01(q.topLeft.x),
      y: clamp01(q.topLeft.y),
    };
    const topRight: Point2D = {
      x: clamp01(Math.max(topLeft.x + minSpan, q.topRight.x)),
      y: clamp01(q.topRight.y),
    };
    const bottomLeft: Point2D = {
      x: clamp01(q.bottomLeft.x),
      y: clamp01(Math.max(topLeft.y + minSpan, q.bottomLeft.y)),
    };
    const bottomRight: Point2D = {
      x: clamp01(Math.max(bottomLeft.x + minSpan, q.bottomRight.x)),
      y: clamp01(Math.max(topRight.y + minSpan, q.bottomRight.y)),
    };
    return { topLeft, topRight, bottomRight, bottomLeft };
  }
}
