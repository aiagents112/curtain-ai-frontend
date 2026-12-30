"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import Image from "next/image";
import {
  AlertCircle,
  ArrowLeft,
  Check,
  Loader2,
  Lock,
  RefreshCw,
  Sparkles,
  Unlock,
  X,
} from "lucide-react";
import curtainLocalData from "@/data/curtains.json";
import {
  ICurtain,
  useGetAllCurtainsQuery,
  useRecommendCurtainsMutation,
} from "@/lib/feature/curtain/curtainApi";
import {
  DEFAULT_NORMALIZED_QUAD,
  QuadCorners,
  RoomLightingTelemetry,
  SnapshotAiResult,
  WebArCategory,
  WebArCurtainItem,
  WindowDetectionResult,
  WorkerResponseMessage,
} from "@/lib/webar/types";
import { QuadCornerStabilizer } from "@/lib/webar/smoothing";
import {
  mapNormalizedQuadToCanvas,
  renderTransparentCurtainOverlay,
} from "@/lib/webar/perspectiveRenderer";
import {
  captureVideoSnapshotForAi,
  rankCurtainsForRoom,
} from "@/lib/webar/suggestionEngine";

interface LocalCatalogEntry {
  id?: number | string;
  name: string;
  image_url?: string;
  display_image_url?: string;
  fabric?: string;
  colors?: string[];
  opacity?: string;
}

const DEFAULT_LIGHTING: RoomLightingTelemetry = {
  wallRgb: [214, 210, 202],
  wallHex: "#D6D2CA",
  wallHsl: [40, 14, 82],
  wallUndertone: "neutral",
  brightness: 58,
  lightingLevel: "balanced",
};

const WORKER_INTERVAL_MS = 85; // ~12 Hz detection off main thread
const UI_TELEMETRY_INTERVAL_MS = 450; // ~2 Hz UI updates to prevent React churn

/** Normalizes legacy CDN URLs that accidentally contain spaces in the hostname */
function normalizeMediaUrl(url?: string): string | null {
  if (!url) return null;
  return url.replace(/https?:\/\/Curtain AI-ae\.b-cdn\.net/gi, "https://curtainz-ae.b-cdn.net");
}

function getCameraErrorMessage(err: unknown): string {
  if (typeof window !== "undefined") {
    const isLocalhost =
      window.location.hostname === "localhost" ||
      window.location.hostname === "127.0.0.1";
    if (!window.isSecureContext && !isLocalhost) {
      return "Camera access requires an HTTPS connection (or localhost). Please open this page over HTTPS.";
    }
  }

  if (err instanceof DOMException) {
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      return "Camera permission was denied. Please allow camera access in your browser settings and retry.";
    }
    if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
      return "No camera was found on this device.";
    }
    if (err.name === "NotReadableError" || err.name === "TrackStartError") {
      return "Your camera is currently in use by another application. Close it and tap Retry.";
    }
    if (err.name === "OverconstrainedError") {
      return "Could not initialize the requested camera lens. Try flipping the camera or retrying.";
    }
  }

  if (err instanceof Error && err.message) {
    return err.message;
  }

  return "Unable to start the live camera feed. Please check browser permissions.";
}

export default function WebArTryOn() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const workerRef = useRef<Worker | null>(null);
  const fallbackCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Hot-path refs read at 60 FPS inside rAF without triggering React re-renders
  const stabilizerRef = useRef<QuadCornerStabilizer>(new QuadCornerStabilizer());
  const smoothedQuadRef = useRef<QuadCorners>(DEFAULT_NORMALIZED_QUAD);
  const trackingMetaRef = useRef({
    detected: false,
    confidence: 0,
    inferenceMs: 0,
  });
  const trackingLockedRef = useRef<boolean>(false);
  const facingModeRef = useRef<"environment" | "user">("environment");
  const workerBusyRef = useRef<boolean>(false);
  const lastWorkerDispatchRef = useRef<number>(0);
  const lastUiSyncRef = useRef<number>(0);
  const imageCacheRef = useRef<Map<string, HTMLImageElement>>(new Map());
  const activeImageRef = useRef<HTMLImageElement | null>(null);
  const activeCategoryRef = useRef<WebArCategory>("curtains");
  const fpsCounterRef = useRef({ frames: 0, lastReset: 0, currentFps: 0 });

  // Camera & tracking UI state
  const [facingMode, setFacingMode] = useState<"environment" | "user">(
    "environment"
  );
  const [cameraState, setCameraState] = useState<"loading" | "ready" | "error">(
    "loading"
  );
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [trackingLocked, setTrackingLocked] = useState<boolean>(false);
  const [trackingBadge, setTrackingBadge] = useState<{
    detected: boolean;
    confidence: number;
    fps: number;
  }>({ detected: false, confidence: 0, fps: 0 });

  // Catalog, selection, and hybrid suggestion state
  const [filterCategory, setFilterCategory] = useState<"all" | WebArCategory>(
    "all"
  );
  const [selectedCurtainId, setSelectedCurtainId] = useState<string | null>(
    null
  );
  const [lighting, setLighting] =
    useState<RoomLightingTelemetry>(DEFAULT_LIGHTING);
  const [snapshotAi, setSnapshotAi] = useState<SnapshotAiResult | null>(null);
  const [snapshotError, setSnapshotError] = useState<string | null>(null);

  const { data: apiResponse } = useGetAllCurtainsQuery();
  const [recommendCurtains, { isLoading: isAiAnalyzing }] =
    useRecommendCurtainsMutation();

  // Merge existing backend API catalog with local fallback catalog
  const allCurtains = useMemo<WebArCurtainItem[]>(() => {
    const items: WebArCurtainItem[] = [];
    const seen = new Set<string>();

    if (apiResponse?.data && Array.isArray(apiResponse.data)) {
      apiResponse.data.forEach((item: ICurtain) => {
        const category: WebArCategory =
          item.category === "sheers" || item.category === "rollers"
            ? item.category
            : "curtains";
        const id = String(item._id ?? item.id ?? `api-${category}-${item.name}`);
        if (seen.has(id)) return;
        seen.add(id);

        const textureUrl =
          normalizeMediaUrl(item.image_url) ||
          normalizeMediaUrl(item.images?.[1]) ||
          normalizeMediaUrl(item.display_image_url) ||
          normalizeMediaUrl(item.images?.[0]) ||
          "/Soft.png";
        const thumbnailUrl =
          normalizeMediaUrl(item.display_image_url) ||
          normalizeMediaUrl(item.images?.[0]) ||
          textureUrl;

        items.push({
          id,
          name: item.name,
          category,
          textureUrl,
          thumbnailUrl,
          imageUrl: textureUrl,
          colors: Array.isArray(item.colors) ? item.colors : [],
          fabric: item.fabric,
          opacity: item.opacity,
          style: item.style,
          suitableRooms: item.suitableRooms,
        });
      });
    }

    const localCats: WebArCategory[] = ["curtains", "sheers", "rollers"];
    localCats.forEach((cat) => {
      const entries =
        (curtainLocalData as Record<string, LocalCatalogEntry[]>)[cat] ?? [];
      entries.forEach((entry) => {
        const id = `local-${cat}-${String(entry.id ?? entry.name)}`;
        const nameKey = `name:${cat}:${entry.name.toLowerCase()}`;
        if (seen.has(id) || seen.has(nameKey)) return;
        seen.add(id);
        seen.add(nameKey);

        const textureUrl =
          normalizeMediaUrl(entry.image_url) ||
          normalizeMediaUrl(entry.display_image_url) ||
          "/Soft.png";
        const thumbnailUrl =
          normalizeMediaUrl(entry.display_image_url) || textureUrl;

        items.push({
          id,
          name: entry.name,
          category: cat,
          textureUrl,
          thumbnailUrl,
          imageUrl: textureUrl,
          colors: entry.colors ?? [],
          fabric: entry.fabric,
          opacity: entry.opacity,
        });
      });
    });

    return items;
  }, [apiResponse]);

  // Real-time client-side rule-based suggestions ranked from wall color & brightness
  const rankedSuggestions = useMemo(
    () => rankCurtainsForRoom(allCurtains, lighting),
    [allCurtains, lighting]
  );

  const visibleSuggestions = useMemo(() => {
    if (filterCategory === "all") return rankedSuggestions;
    return rankedSuggestions.filter(
      (entry) => entry.curtain.category === filterCategory
    );
  }, [rankedSuggestions, filterCategory]);

  const activeCurtain = useMemo<WebArCurtainItem | null>(() => {
    if (selectedCurtainId) {
      const found = allCurtains.find((c) => c.id === selectedCurtainId);
      if (found) return found;
    }
    return rankedSuggestions[0]?.curtain ?? allCurtains[0] ?? null;
  }, [allCurtains, rankedSuggestions, selectedCurtainId]);

  const topRulePick = rankedSuggestions[0] ?? null;

  // Keep refs synchronized with latest user selections
  useEffect(() => {
    trackingLockedRef.current = trackingLocked;
  }, [trackingLocked]);

  useEffect(() => {
    facingModeRef.current = facingMode;
  }, [facingMode]);

  useEffect(() => {
    if (activeCurtain) {
      activeCategoryRef.current = activeCurtain.category;
    }
  }, [activeCurtain]);

  // Instantaneous cached curtain fabric texture loader with CORS & URL fallback
  useEffect(() => {
    if (!activeCurtain) {
      activeImageRef.current = null;
      return;
    }

    const candidates = Array.from(
      new Set([
        activeCurtain.textureUrl,
        activeCurtain.thumbnailUrl,
        "/Soft.png",
      ].filter(Boolean))
    );

    for (let i = 0; i < candidates.length; i++) {
      const cached = imageCacheRef.current.get(candidates[i]);
      if (cached && cached.complete && cached.naturalWidth > 0) {
        activeImageRef.current = cached;
        return;
      }
    }

    let cancelled = false;

    const loadAtIndex = (idx: number, useCors: boolean) => {
      if (cancelled || idx >= candidates.length) return;
      const url = candidates[idx];
      const img = new window.Image();
      if (useCors) {
        img.crossOrigin = "anonymous";
      }
      img.onload = () => {
        if (cancelled) return;
        imageCacheRef.current.set(url, img);
        activeImageRef.current = img;
      };
      img.onerror = () => {
        if (cancelled) return;
        if (useCors) {
          // Retry same URL without CORS if CDN omits Access-Control-Allow-Origin
          loadAtIndex(idx, false);
        } else {
          // Fall back to next candidate URL
          loadAtIndex(idx + 1, true);
        }
      };
      img.src = url;
    };

    loadAtIndex(0, true);

    return () => {
      cancelled = true;
    };
  }, [activeCurtain]);

  // Stop any active MediaStream cleanly
  const stopCameraStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  // Initialize live rear/front camera via getUserMedia
  const startCamera = useCallback(
    async (mode: "environment" | "user") => {
      setCameraState("loading");
      setCameraError(null);
      stopCameraStream();

      try {
        if (
          typeof navigator === "undefined" ||
          !navigator.mediaDevices ||
          typeof navigator.mediaDevices.getUserMedia !== "function"
        ) {
          throw new Error(
            "Camera API is not supported in this browser. Try Chrome, Safari, or Edge over HTTPS."
          );
        }

        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: mode },
            width: { ideal: 1280, min: 640 },
            height: { ideal: 720, min: 480 },
          },
          audio: false,
        });

        streamRef.current = stream;
        const video = videoRef.current;
        if (!video) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }

        video.srcObject = stream;
        await new Promise<void>((resolve, reject) => {
          const onLoaded = () => {
            video.removeEventListener("loadedmetadata", onLoaded);
            video.removeEventListener("error", onErr);
            resolve();
          };
          const onErr = () => {
            video.removeEventListener("loadedmetadata", onLoaded);
            video.removeEventListener("error", onErr);
            reject(new Error("Failed to read camera video stream."));
          };
          if (video.readyState >= 1) {
            resolve();
          } else {
            video.addEventListener("loadedmetadata", onLoaded);
            video.addEventListener("error", onErr);
          }
        });

        await video.play();
        stabilizerRef.current.reset(DEFAULT_NORMALIZED_QUAD);
        smoothedQuadRef.current = DEFAULT_NORMALIZED_QUAD;
        workerRef.current?.postMessage({ type: "reset" });
        setCameraState("ready");
      } catch (err: unknown) {
        stopCameraStream();
        setCameraError(getCameraErrorMessage(err));
        setCameraState("error");
      }
    },
    [stopCameraStream]
  );

  // Start camera when mounted or facingMode flips; clean up tracks on unmount
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void startCamera(facingMode);
    }, 0);

    return () => {
      window.clearTimeout(timer);
      stopCameraStream();
    };
  }, [facingMode, startCamera, stopCameraStream]);

  // Dedicated Web Worker lifecycle for off-main-thread window detection
  useEffect(() => {
    if (typeof window === "undefined" || typeof Worker === "undefined") return;

    const worker = new Worker(
      new URL("../../lib/webar/windowDetector.worker.ts", import.meta.url),
      { type: "module" }
    );
    workerRef.current = worker;

    worker.onmessage = (event: MessageEvent<WorkerResponseMessage>) => {
      workerBusyRef.current = false;
      if (event.data?.type !== "result") return;

      const result: WindowDetectionResult = event.data.payload;

      if (!trackingLockedRef.current && result.detected) {
        smoothedQuadRef.current = stabilizerRef.current.update(
          result.corners,
          result.confidence,
          result.timestamp
        );
      }

      trackingMetaRef.current = {
        detected: result.detected,
        confidence: result.confidence,
        inferenceMs: result.inferenceMs,
      };

      // Throttle React telemetry updates to keep UI overhead near zero
      const now = performance.now();
      if (now - lastUiSyncRef.current >= UI_TELEMETRY_INTERVAL_MS) {
        lastUiSyncRef.current = now;
        setLighting(result.lighting);
        setTrackingBadge({
          detected: result.detected,
          confidence: result.confidence,
          fps: fpsCounterRef.current.currentFps,
        });
      }
    };

    worker.onerror = () => {
      workerBusyRef.current = false;
    };

    return () => {
      worker.terminate();
      workerRef.current = null;
      workerBusyRef.current = false;
    };
  }, []);

  // 60 FPS transparent canvas overlay render loop + throttled worker frame feeder
  useEffect(() => {
    if (cameraState !== "ready") return;

    let rafId = 0;
    let disposed = false;
    const canUseBitmap =
      typeof createImageBitmap === "function" &&
      typeof OffscreenCanvas !== "undefined";

    const renderLoop = (now: number) => {
      if (disposed) return;

      const video = videoRef.current;
      const canvas = overlayCanvasRef.current;

      if (video && canvas && video.readyState >= 2 && video.videoWidth > 0) {
        // Track live render FPS
        const fpsState = fpsCounterRef.current;
        if (fpsState.lastReset === 0) fpsState.lastReset = now;
        fpsState.frames++;
        if (now - fpsState.lastReset >= 1000) {
          fpsState.currentFps = Math.round(
            (fpsState.frames * 1000) / (now - fpsState.lastReset)
          );
          fpsState.frames = 0;
          fpsState.lastReset = now;
        }

        // Sync transparent canvas resolution with viewport (capped DPR for 60 FPS)
        const rect = canvas.getBoundingClientRect();
        const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
        const targetW = Math.max(1, Math.round(rect.width * dpr));
        const targetH = Math.max(1, Math.round(rect.height * dpr));
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }

        const ctx = canvas.getContext("2d");
        if (ctx) {
          const isMirrored = facingModeRef.current === "user";
          const pixelQuad = mapNormalizedQuadToCanvas(
            smoothedQuadRef.current,
            video.videoWidth,
            video.videoHeight,
            canvas.width,
            canvas.height,
            isMirrored
          );

          renderTransparentCurtainOverlay(
            ctx,
            canvas.width,
            canvas.height,
            activeImageRef.current,
            pixelQuad,
            {
              opacity: 0.92,
              category: activeCategoryRef.current,
              detected: trackingMetaRef.current.detected,
              trackingLocked: trackingLockedRef.current,
              confidence: trackingMetaRef.current.confidence,
              subdivisions: 10,
              showTrackingGuides: true,
            }
          );
        }

        // Dispatch a frame to the Web Worker at ~12 Hz when idle
        const worker = workerRef.current;
        if (
          worker &&
          !workerBusyRef.current &&
          now - lastWorkerDispatchRef.current >= WORKER_INTERVAL_MS
        ) {
          workerBusyRef.current = true;
          lastWorkerDispatchRef.current = now;

          if (canUseBitmap) {
            createImageBitmap(video)
              .then((bitmap) => {
                if (disposed || !workerRef.current) {
                  bitmap.close();
                  workerBusyRef.current = false;
                  return;
                }
                workerRef.current.postMessage(
                  { type: "frame-bitmap", bitmap, timestamp: now },
                  [bitmap]
                );
              })
              .catch(() => {
                workerBusyRef.current = false;
              });
          } else {
            // Legacy fallback without OffscreenCanvas
            let scratch = fallbackCanvasRef.current;
            if (!scratch) {
              scratch = document.createElement("canvas");
              scratch.width = 160;
              scratch.height = 120;
              fallbackCanvasRef.current = scratch;
            }
            const sCtx = scratch.getContext("2d", {
              willReadFrequently: true,
            });
            if (sCtx) {
              sCtx.drawImage(video, 0, 0, 160, 120);
              const imgData = sCtx.getImageData(0, 0, 160, 120);
              worker.postMessage(
                {
                  type: "frame-rgba",
                  buffer: imgData.data.buffer,
                  width: 160,
                  height: 120,
                  timestamp: now,
                },
                [imgData.data.buffer]
              );
            } else {
              workerBusyRef.current = false;
            }
          }
        }
      }

      rafId = window.requestAnimationFrame(renderLoop);
    };

    rafId = window.requestAnimationFrame(renderLoop);

    return () => {
      disposed = true;
      window.cancelAnimationFrame(rafId);
    };
  }, [cameraState]);

  // Optional snapshot-based AI recommendation triggered strictly on user click
  const handleSnapshotAiSuggestion = useCallback(async () => {
    setSnapshotError(null);
    const frameDataUrl = captureVideoSnapshotForAi(videoRef.current, 768);
    if (!frameDataUrl) {
      setSnapshotError("Camera frame is not ready yet.");
      return;
    }

    try {
      const response = await recommendCurtains({
        roomImage: frameDataUrl,
      }).unwrap();
      const data = response?.data;
      if (data) {
        const recItems = data.recommendedCurtains ?? [];
        setSnapshotAi({
          roomSummary: data.roomSummary,
          specialistAdvice: data.specialistAdvice,
          primaryStyle: data.primaryStyle,
          detectedRoom: data.detectedRoom,
          recommendedIds: recItems
            .map((c) => String(c._id ?? c.id ?? ""))
            .filter(Boolean),
          recommendedNames: recItems.map((c) => c.name.toLowerCase()),
        });
      }
    } catch {
      setSnapshotError(
        "AI snapshot analysis unavailable right now. Live local matching remains active."
      );
    }
  }, [recommendCurtains]);

  const handleToggleLock = () => {
    setTrackingLocked((prev) => !prev);
  };

  const handleFlipCamera = () => {
    setTrackingLocked(false);
    setFacingMode((prev) => (prev === "environment" ? "user" : "environment"));
  };

  const isAiRecommended = (item: WebArCurtainItem): boolean => {
    if (!snapshotAi) return false;
    return (
      snapshotAi.recommendedIds.includes(item.id) ||
      snapshotAi.recommendedNames.includes(item.name.toLowerCase())
    );
  };

  return (
    <div className="relative h-screen w-screen overflow-hidden bg-[#070A12] select-none font-[family-name:var(--font-nunito)] text-white">
      {/* 1. Live Hardware-Accelerated Video Layer */}
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        className={`absolute inset-0 z-0 h-full w-full object-cover ${
          facingMode === "user" ? "-scale-x-100" : ""
        }`}
      />

      {/* 2. Transparent 60 FPS Perspective Curtain Overlay Canvas */}
      <canvas
        ref={overlayCanvasRef}
        className="pointer-events-none absolute inset-0 z-10 h-full w-full"
      />

      {/* 3. Minimal Top Status & Camera Controls */}
      <header className="pointer-events-auto absolute inset-x-0 top-0 z-30 flex items-center justify-between gap-2 bg-gradient-to-b from-[#070A12]/85 via-[#070A12]/40 to-transparent px-4 py-3.5 sm:px-6">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 rounded-full border border-white/15 bg-[#0B0F1A]/75 px-3.5 py-2 text-xs font-semibold text-white backdrop-blur-md transition-colors hover:bg-[#0B0F1A]/95 sm:text-sm"
        >
          <ArrowLeft className="h-4 w-4" />
          <span>Exit</span>
        </Link>

        {/* Live Tracking Status Pill */}
        <div className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-[#0B0F1A]/80 px-3 py-1.5 text-xs font-semibold backdrop-blur-md">
          <span
            className={`h-2 w-2 rounded-full ${
              trackingLocked
                ? "bg-[#CE6FFF]"
                : trackingBadge.detected
                  ? "bg-emerald-400"
                  : "bg-[#6C8CFF] animate-pulse"
            }`}
          />
          <span>
            {trackingLocked
              ? "Frame Locked"
              : trackingBadge.detected
                ? "Window Tracked"
                : "Scanning Window..."}
          </span>
          {trackingBadge.fps > 0 && (
            <span className="hidden text-[11px] font-medium text-white/60 sm:inline">
              {trackingBadge.fps} FPS
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={handleToggleLock}
            className={`inline-flex h-9 items-center gap-1.5 rounded-full border px-3 text-xs font-semibold backdrop-blur-md transition-colors ${
              trackingLocked
                ? "border-[#CE6FFF]/60 bg-[#CE6FFF]/25 text-white"
                : "border-white/15 bg-[#0B0F1A]/75 text-white hover:bg-[#0B0F1A]/95"
            }`}
            title={
              trackingLocked ? "Resume live tracking" : "Lock detected window"
            }
          >
            {trackingLocked ? (
              <Lock className="h-3.5 w-3.5" />
            ) : (
              <Unlock className="h-3.5 w-3.5" />
            )}
            <span className="hidden sm:inline">
              {trackingLocked ? "Locked" : "Lock"}
            </span>
          </button>

          <button
            type="button"
            onClick={handleFlipCamera}
            className="flex h-9 w-9 items-center justify-center rounded-full border border-white/15 bg-[#0B0F1A]/75 text-white backdrop-blur-md transition-colors hover:bg-[#0B0F1A]/95"
            title="Switch Camera"
            aria-label="Switch Camera"
          >
            <RefreshCw className="h-4 w-4" />
          </button>
        </div>
      </header>

      {/* 4. Compact Live Wall-Color & Hybrid AI Suggestion Pill */}
      {cameraState === "ready" && (
        <div className="pointer-events-auto absolute inset-x-4 top-16 z-30 flex flex-col items-center gap-2 sm:inset-x-auto sm:left-1/2 sm:-translate-x-1/2">
          <div className="flex flex-wrap items-center justify-center gap-2 rounded-full border border-white/15 bg-[#0B0F1A]/80 px-3 py-1.5 text-[11px] backdrop-blur-md sm:text-xs">
            <span
              className="h-3.5 w-3.5 rounded-full border border-white/40 shrink-0"
              style={{ backgroundColor: lighting.wallHex }}
              title={`Detected wall color ${lighting.wallHex}`}
            />
            <span className="text-white/85 capitalize">
              {lighting.wallUndertone} wall
            </span>
            <span className="text-white/35">•</span>
            <span className="text-white/75 capitalize">
              {lighting.lightingLevel} ({lighting.brightness}%)
            </span>
            {topRulePick && (
              <>
                <span className="hidden text-white/35 sm:inline">•</span>
                <span className="hidden max-w-[200px] truncate text-[#A5B8FF] sm:inline">
                  {topRulePick.reason}
                </span>
              </>
            )}

            {/* Optional Click-Only AI Snapshot Button */}
            <button
              type="button"
              onClick={handleSnapshotAiSuggestion}
              disabled={isAiAnalyzing}
              className="ml-1 inline-flex items-center gap-1 rounded-full bg-[linear-gradient(108.36deg,#6C8CFF_12%,#CE6FFF_92%)] px-2.5 py-0.5 text-[11px] font-semibold text-white transition-all hover:brightness-110 disabled:opacity-60"
            >
              {isAiAnalyzing ? (
                <Loader2 className="h-3 w-3 animate-spin" />
              ) : (
                <Sparkles className="h-3 w-3" />
              )}
              <span>{isAiAnalyzing ? "Analyzing..." : "AI Match"}</span>
            </button>
          </div>

          {snapshotError && (
            <div className="flex items-center gap-2 rounded-xl border border-amber-400/35 bg-[#0B0F1A]/90 px-3 py-1.5 text-xs text-amber-200 backdrop-blur-md">
              <span>{snapshotError}</span>
              <button
                type="button"
                onClick={() => setSnapshotError(null)}
                aria-label="Dismiss message"
                className="text-white/60 hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {snapshotAi && (
            <div className="max-w-md rounded-2xl border border-[#6C8CFF]/40 bg-[#0F1422]/92 px-3.5 py-2.5 text-xs shadow-xl backdrop-blur-md">
              <div className="flex items-start justify-between gap-2">
                <div className="space-y-0.5">
                  <p className="font-semibold text-[#A5B8FF]">
                    AI Snapshot: {snapshotAi.detectedRoom} •{" "}
                    {snapshotAi.primaryStyle}
                  </p>
                  <p className="text-white/80 leading-relaxed">
                    {snapshotAi.specialistAdvice || snapshotAi.roomSummary}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setSnapshotAi(null)}
                  aria-label="Close AI suggestion"
                  className="rounded-md p-1 text-white/60 hover:bg-white/10 hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {/* 5. Camera Loading State */}
      {cameraState === "loading" && (
        <div className="absolute inset-0 z-20 flex flex-col items-center justify-center bg-[#070A12]/90 px-6 text-center">
          <div className="mb-4 h-11 w-11 animate-spin rounded-full border-4 border-white/15 border-t-[#6C8CFF]" />
          <p className="text-sm font-semibold">Starting Rear Camera...</p>
          <p className="mt-1 text-xs text-white/60">
            Allow camera permission to track your window in real time
          </p>
        </div>
      )}

      {/* 6. Camera Permission / HTTPS Error State */}
      {cameraState === "error" && (
        <div className="absolute inset-0 z-40 flex flex-col items-center justify-center bg-[#070A12]/95 px-6 text-center">
          <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-full border border-[#6C8CFF]/35 bg-[#6C8CFF]/15 text-[#A5B8FF]">
            <AlertCircle className="h-7 w-7" />
          </div>
          <h2 className="text-lg font-semibold">Camera Unavailable</h2>
          <p className="mt-2 max-w-sm text-sm leading-relaxed text-white/75">
            {cameraError}
          </p>
          <div className="mt-6 flex items-center gap-3">
            <button
              type="button"
              onClick={() => void startCamera(facingMode)}
              className="inline-flex items-center gap-2 rounded-xl bg-[linear-gradient(108.36deg,#6C8CFF_12%,#CE6FFF_92%)] px-5 py-2.5 text-sm font-semibold text-white shadow-lg transition-transform active:scale-95"
            >
              <RefreshCw className="h-4 w-4" />
              <span>Retry Camera</span>
            </button>
            <Link
              href="/"
              className="inline-flex items-center gap-2 rounded-xl border border-white/20 bg-white/10 px-4 py-2.5 text-sm font-semibold text-white hover:bg-white/15"
            >
              Back Home
            </Link>
          </div>
        </div>
      )}

      {/* 7. Minimal Instant Curtain Switcher Overlay */}
      <div className="pointer-events-auto absolute inset-x-0 bottom-0 z-30 border-t border-white/10 bg-gradient-to-t from-[#070A12]/95 via-[#0B0F1A]/85 to-transparent px-3 pt-2.5 pb-3.5 backdrop-blur-md sm:px-6">
        <div className="mx-auto flex max-w-4xl flex-col gap-2">
          {/* Category Filter Row */}
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1.5 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
              {(
                [
                  { id: "all", label: "Best Matches" },
                  { id: "curtains", label: "Curtains" },
                  { id: "sheers", label: "Sheers" },
                  { id: "rollers", label: "Rollers" },
                ] as const
              ).map((tab) => {
                const selected = filterCategory === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setFilterCategory(tab.id)}
                    className={`rounded-full px-3 py-1 text-xs font-semibold whitespace-nowrap transition-all ${
                      selected
                        ? "bg-[linear-gradient(108.36deg,#6C8CFF_12%,#CE6FFF_92%)] text-white shadow-[0_4px_12px_rgba(108,140,255,0.3)]"
                        : "bg-white/10 text-white/75 hover:bg-white/15 hover:text-white"
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>

            {activeCurtain && (
              <span className="hidden max-w-[200px] truncate text-xs font-medium text-[#A5B8FF] sm:inline">
                {activeCurtain.name}
              </span>
            )}
          </div>

          {/* Horizontal Tap-to-Apply Swatch Strip */}
          <div className="flex items-center gap-2.5 overflow-x-auto py-1 [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
            {visibleSuggestions.map(({ curtain, score, isTopPick }) => {
              const isSelected = activeCurtain?.id === curtain.id;
              const aiPicked = isAiRecommended(curtain);

              return (
                <button
                  key={curtain.id}
                  type="button"
                  onClick={() => setSelectedCurtainId(curtain.id)}
                  className={`group relative flex shrink-0 flex-col items-center gap-1 rounded-xl p-1 transition-all ${
                    isSelected
                      ? "bg-[#6C8CFF]/25 ring-2 ring-[#6C8CFF]"
                      : "bg-white/5 hover:bg-white/10"
                  }`}
                >
                  <div className="relative h-14 w-14 overflow-hidden rounded-lg border border-white/15 bg-neutral-900 sm:h-16 sm:w-16">
                    <Image
                      src={curtain.thumbnailUrl}
                      alt={curtain.name}
                      fill
                      sizes="64px"
                      unoptimized
                      className="object-cover transition-transform duration-150 group-hover:scale-105"
                    />

                    {(aiPicked || isTopPick) && (
                      <span
                        className={`absolute bottom-0.5 left-0.5 rounded px-1 py-0.5 text-[9px] font-bold leading-none text-white ${
                          aiPicked
                            ? "bg-[#CE6FFF]/95"
                            : "bg-[#0B0F1A]/85 text-[#A5B8FF]"
                        }`}
                      >
                        {aiPicked ? "AI" : `${score}%`}
                      </span>
                    )}

                    {isSelected && (
                      <span className="absolute top-1 right-1 flex h-4 w-4 items-center justify-center rounded-full bg-[linear-gradient(108.36deg,#6C8CFF_12%,#CE6FFF_92%)] text-white shadow">
                        <Check className="h-2.5 w-2.5 stroke-[3]" />
                      </span>
                    )}
                  </div>

                  <span className="max-w-[66px] truncate text-[11px] font-medium text-white/90">
                    {curtain.name}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
