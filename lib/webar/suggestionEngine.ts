/**
 * Fast client-side rule-based curtain suggestion engine + optional click-only
 * snapshot frame encoder for backend AI recommendation (`POST /api/v1/curtains/recommend`).
 *
 * Scoring runs in < 1 ms on the client using wall RGB/HSL undertone and ambient
 * room brightness extracted by the Web Worker, so suggestions update live without
 * ever stalling the camera feed.
 */

import {
  CurtainSuggestion,
  RoomLightingTelemetry,
  WallUndertone,
  WebArCurtainItem,
} from "./types";

interface ColorDescriptor {
  undertone: WallUndertone;
  lightness: "light" | "medium" | "dark";
  hueFamily:
    | "neutral"
    | "blue"
    | "green"
    | "earth"
    | "warm-accent"
    | "berry";
}

const COLOR_KEYWORDS: Array<{ match: RegExp; desc: ColorDescriptor }> = [
  {
    match: /arctic|ice|snow|white|ivory|alabaster|pearl/i,
    desc: { undertone: "cool", lightness: "light", hueFamily: "neutral" },
  },
  {
    match: /linen|cream|sand|biscotti|beige|oat|champagne|ecru|ivory/i,
    desc: { undertone: "warm", lightness: "light", hueFamily: "neutral" },
  },
  {
    match: /ocean|blue|navy|teal|slate|azure|cobalt|casablanca/i,
    desc: { undertone: "cool", lightness: "medium", hueFamily: "blue" },
  },
  {
    match: /olive|moss|sage|emerald|forest|green|mint/i,
    desc: { undertone: "neutral", lightness: "medium", hueFamily: "green" },
  },
  {
    match: /caramel|chestnut|brown|walnut|taupe|bronze|mocha|terracotta/i,
    desc: { undertone: "warm", lightness: "dark", hueFamily: "earth" },
  },
  {
    match: /mustard|gold|ochre|amber|yellow|honey/i,
    desc: { undertone: "warm", lightness: "medium", hueFamily: "warm-accent" },
  },
  {
    match: /plum|berry|burgundy|wine|red|crimson|maroon|rose/i,
    desc: { undertone: "warm", lightness: "dark", hueFamily: "berry" },
  },
  {
    match: /charcoal|black|graphite|ebony|anthracite/i,
    desc: { undertone: "cool", lightness: "dark", hueFamily: "neutral" },
  },
  {
    match: /grey|gray|silver|ash|pewter|stone/i,
    desc: { undertone: "cool", lightness: "medium", hueFamily: "neutral" },
  },
];

function inferColorDescriptor(curtain: WebArCurtainItem): ColorDescriptor {
  const haystack = [
    curtain.name,
    ...curtain.colors,
    curtain.fabric ?? "",
  ].join(" ");

  for (let i = 0; i < COLOR_KEYWORDS.length; i++) {
    if (COLOR_KEYWORDS[i].match.test(haystack)) {
      return COLOR_KEYWORDS[i].desc;
    }
  }

  return {
    undertone: "neutral",
    lightness: curtain.category === "sheers" ? "light" : "medium",
    hueFamily: "neutral",
  };
}

/**
 * Ranks available catalog curtains in real time against extracted wall color
 * and ambient room brightness.
 */
export function rankCurtainsForRoom(
  curtains: WebArCurtainItem[],
  lighting: RoomLightingTelemetry
): CurtainSuggestion[] {
  if (curtains.length === 0) return [];

  const [, wallS, wallL] = lighting.wallHsl;
  const wallIsLight = wallL >= 62;
  const wallIsDark = wallL <= 35;
  const wallIsSaturated = wallS >= 28;

  const scored = curtains.map((curtain) => {
    const desc = inferColorDescriptor(curtain);
    let score = 62;
    let primaryReason = "Balanced match for your room";

    // 1. Lighting level vs. curtain category & opacity
    if (lighting.lightingLevel === "dim") {
      if (curtain.category === "sheers") {
        score += 18;
        primaryReason = "Brightens low-light room";
      } else if (desc.lightness === "light") {
        score += 14;
        primaryReason = "Light tone lifts dim spaces";
      } else if (desc.lightness === "dark") {
        score -= 10;
      }
    } else if (lighting.lightingLevel === "bright") {
      if (curtain.category === "curtains" || curtain.category === "rollers") {
        score += 15;
        primaryReason = "Controls bright daylight";
      } else if (curtain.category === "sheers") {
        score += 5;
        primaryReason = "Softens harsh sunlight";
      }
      if (desc.lightness === "medium" || desc.lightness === "dark") {
        score += 7;
      }
    } else {
      // Balanced daylight suits structured drapes and light-filtering weaves
      if (curtain.category === "curtains") {
        score += 10;
      } else if (curtain.category === "sheers") {
        score += 8;
      } else {
        score += 7;
      }
    }

    // 2. Wall undertone & color harmony
    if (lighting.wallUndertone === "warm") {
      if (desc.hueFamily === "blue" || desc.hueFamily === "green") {
        score += 14;
        primaryReason = "Cool contrast for warm walls";
      } else if (desc.hueFamily === "neutral" && desc.undertone === "warm") {
        score += 11;
        primaryReason = "Harmonizes with warm walls";
      } else if (desc.hueFamily === "earth") {
        score += 8;
        primaryReason = "Rich tonal match for warm walls";
      }
    } else if (lighting.wallUndertone === "cool") {
      if (
        desc.hueFamily === "earth" ||
        desc.hueFamily === "warm-accent" ||
        (desc.hueFamily === "neutral" && desc.undertone === "warm")
      ) {
        score += 14;
        primaryReason = "Adds warmth to cool walls";
      } else if (desc.hueFamily === "blue" || desc.hueFamily === "neutral") {
        score += 9;
        primaryReason = "Crisp match for cool walls";
      }
    } else {
      // Neutral walls welcome rich textures or clean tone-on-tone fabrics
      if (desc.hueFamily === "green" || desc.hueFamily === "blue") {
        score += 12;
        primaryReason = "Refined accent for neutral walls";
      } else if (desc.hueFamily === "earth" || desc.hueFamily === "berry") {
        score += 10;
        primaryReason = "Depth contrast on neutral walls";
      } else {
        score += 9;
        primaryReason = "Clean tone-on-tone match";
      }
    }

    // 3. Wall lightness contrast (avoid low-contrast washout)
    if (wallIsLight && desc.lightness === "medium") {
      score += 6;
    } else if (wallIsLight && desc.lightness === "dark" && lighting.lightingLevel !== "dim") {
      score += 5;
    } else if (wallIsDark && desc.lightness === "light") {
      score += 10;
      primaryReason = "Contrasts dark walls cleanly";
    }

    // 4. Saturated walls pair best with calmer neutrals
    if (wallIsSaturated && desc.hueFamily === "neutral") {
      score += 8;
      primaryReason = "Calms colorful walls";
    }

    const clampedScore = Math.max(45, Math.min(99, Math.round(score)));
    return {
      curtain,
      score: clampedScore,
      reason: primaryReason,
      isTopPick: false,
    };
  });

  scored.sort((a, b) => b.score - a.score);

  for (let i = 0; i < Math.min(3, scored.length); i++) {
    scored[i].isTopPick = true;
  }

  return scored;
}

/**
 * Captures a single downscaled JPEG snapshot directly from the live <video>
 * element strictly on user click for optional backend AI analysis.
 */
export function captureVideoSnapshotForAi(
  video: HTMLVideoElement | null,
  maxWidth = 768
): string | null {
  if (!video || video.readyState < 2 || video.videoWidth <= 0) {
    return null;
  }

  const ratio = Math.min(1, maxWidth / video.videoWidth);
  const targetW = Math.max(1, Math.round(video.videoWidth * ratio));
  const targetH = Math.max(1, Math.round(video.videoHeight * ratio));

  const canvas = document.createElement("canvas");
  canvas.width = targetW;
  canvas.height = targetH;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;

  ctx.drawImage(video, 0, 0, targetW, targetH);
  return canvas.toDataURL("image/jpeg", 0.85);
}
