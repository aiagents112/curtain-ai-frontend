/**
 * Shared TypeScript types for the isolated WebAR Virtual Try-On module.
 * All window coordinates emitted by the Web Worker are normalized to [0, 1]
 * relative to the source video frame dimensions.
 */

export interface Point2D {
  x: number;
  y: number;
}

export interface QuadCorners {
  topLeft: Point2D;
  topRight: Point2D;
  bottomRight: Point2D;
  bottomLeft: Point2D;
}

export type WallUndertone = "warm" | "cool" | "neutral";
export type LightingLevel = "dim" | "balanced" | "bright";
export type WebArCategory = "curtains" | "sheers" | "rollers";

export interface RoomLightingTelemetry {
  /** Dominant wall RGB values in [0, 255] sampled outside the window frame */
  wallRgb: [number, number, number];
  /** Hex representation of dominant wall color (e.g. #D8D2C8) */
  wallHex: string;
  /** Dominant wall HSL: H in [0, 360], S in [0, 100], L in [0, 100] */
  wallHsl: [number, number, number];
  /** Wall color temperature classification */
  wallUndertone: WallUndertone;
  /** Room brightness score in [0, 100] */
  brightness: number;
  /** Coarse lighting bucket for fast opacity/fabric matching */
  lightingLevel: LightingLevel;
}

export interface WindowDetectionResult {
  /** Whether a confident rectangular window region was detected */
  detected: boolean;
  /** Confidence score in [0, 1] */
  confidence: number;
  /** Normalized [0, 1] perspective quad corners in source video space */
  corners: QuadCorners;
  /** Extracted wall color & ambient room brightness from the same frame */
  lighting: RoomLightingTelemetry;
  /** Detection processing time in milliseconds inside the worker */
  inferenceMs: number;
  /** Frame timestamp propagated from main thread */
  timestamp: number;
}

export type WorkerRequestMessage =
  | {
      type: "frame-bitmap";
      bitmap: ImageBitmap;
      timestamp: number;
    }
  | {
      type: "frame-rgba";
      buffer: ArrayBuffer;
      width: number;
      height: number;
      timestamp: number;
    }
  | {
      type: "reset";
    };

export type WorkerResponseMessage = {
  type: "result";
  payload: WindowDetectionResult;
};

export interface WebArCurtainItem {
  id: string;
  name: string;
  category: WebArCategory;
  /** Pure fabric texture URL rendered onto the AR window overlay */
  textureUrl: string;
  /** Preview thumbnail URL displayed in the curtain switcher tray */
  thumbnailUrl: string;
  /** Alias for textureUrl for compatibility */
  imageUrl: string;
  colors: string[];
  fabric?: string;
  opacity?: string;
  style?: string[];
  suitableRooms?: string[];
}

export interface CurtainSuggestion {
  curtain: WebArCurtainItem;
  /** Deterministic harmony score in [0, 100] */
  score: number;
  /** Human-readable short reason for the match */
  reason: string;
  /** True for the top client-side recommended matches */
  isTopPick: boolean;
}

export interface SnapshotAiResult {
  roomSummary: string;
  specialistAdvice: string;
  primaryStyle: string;
  detectedRoom: string;
  recommendedNames: string[];
  recommendedIds: string[];
}

/** Default centered normalized window quad used before first lock */
export const DEFAULT_NORMALIZED_QUAD: QuadCorners = {
  topLeft: { x: 0.22, y: 0.16 },
  topRight: { x: 0.78, y: 0.16 },
  bottomRight: { x: 0.78, y: 0.78 },
  bottomLeft: { x: 0.22, y: 0.78 },
};
