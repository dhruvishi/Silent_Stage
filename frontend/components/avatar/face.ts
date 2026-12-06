import type { FaceMarker } from "@/lib/types";
import type { Performance } from "./types";

/*
 * Everything an interpreter does besides the hands:
 *
 *  - facial grammar: brows down for WH-questions, brows up and head forward
 *    for yes/no questions, a head shake for negation, a nod for affirmation;
 *  - mouthing the word being signed (approximate visemes from its letters);
 *  - blinking, small eye saccades, glancing at the hand while fingerspelling;
 *  - a relaxed resting face.
 *
 * Output weights use the avatar's expression names (see EXPRESSIONS); rigs
 * with ARKit-style blendshapes are mapped onto them in gltfRig.ts.
 */

export const EXPRESSIONS = [
  "blink",
  "squint",
  "eyesWide",
  "browsUp",
  "browsInnerUp",
  "browsDown",
  "mouthOpen",
  "smile",
  "pucker",
  "wide",
  "press",
] as const;
export type Expression = (typeof EXPRESSIONS)[number];
export type Weights = Partial<Record<Expression, number>>;

const REST: Weights = { smile: 0.12, squint: 0.12, blink: 0.2 };

const MARKERS: Record<FaceMarker, Weights> = {
  whq: { browsDown: 0.75, squint: 0.35 },
  ynq: { browsUp: 0.8, browsInnerUp: 0.35, eyesWide: 0.2, blink: 0.05 },
  neg: { browsDown: 0.3, press: 0.2 },
  aff: { smile: 0.35 },
};

/** Approximate mouth shape (viseme) for a letter. */
function viseme(ch: string): Weights {
  switch (ch) {
    case "a":
      return { mouthOpen: 0.6, wide: 0.1 };
    case "e":
      return { mouthOpen: 0.3, wide: 0.5 };
    case "i":
    case "y":
      return { mouthOpen: 0.2, wide: 0.6 };
    case "o":
      return { mouthOpen: 0.45, pucker: 0.55 };
    case "u":
    case "w":
    case "q":
      return { mouthOpen: 0.15, pucker: 0.8 };
    case "m":
    case "b":
    case "p":
      return { press: 0.8 };
    case "f":
    case "v":
      return { press: 0.35, mouthOpen: 0.08 };
    default:
      return { mouthOpen: 0.18 };
  }
}

const smooth = (k: number) => k * k * (3 - 2 * k);

/** The mouth shape while mouthing `word`, `progress` (0 → 1) of the way through. */
export function mouthShape(word: string, progress: number): Weights {
  const letters = word.toLowerCase().replace(/[^a-z]/g, "");
  if (!letters.length) return {};
  // Doubled letters are one sound.
  const sounds = letters.replace(/(.)\1+/g, "$1");
  const n = sounds.length;
  const pos = Math.min(Math.max(progress, 0), 0.9999) * n;
  const i = Math.floor(pos);
  const a = viseme(sounds[i]);
  const b = viseme(sounds[Math.min(i + 1, n - 1)]);
  const k = smooth(Math.max(0, (pos - i - 0.5) * 2)); // hold, then move to the next sound
  const envelope = Math.min(1, progress / 0.12, (1 - progress) / 0.12);
  const out: Weights = {};
  for (const key of new Set([...Object.keys(a), ...Object.keys(b)]) as Set<Expression>) {
    out[key] = ((a[key] ?? 0) * (1 - k) + (b[key] ?? 0) * k) * 0.8 * Math.max(0, envelope);
  }
  return out;
}

export interface FaceState {
  weights: Record<Expression, number>;
  /** Extra head rotation (radians): nods, shakes, question tilt, idle drift. */
  head: { pitch: number; yaw: number; roll: number };
  /** 0 = look at the audience, 1 = look at the dominant hand. */
  glance: number;
  /** Small eye-direction offset (radians) for saccades. */
  saccade: { yaw: number; pitch: number };
  /** Breathing phase in [-1, 1]. */
  breath: number;
}

export class FaceAnimator {
  private weights = Object.fromEntries(EXPRESSIONS.map((e) => [e, REST[e] ?? 0])) as Record<Expression, number>;
  private markerLevel: Record<FaceMarker, number> = { whq: 0, ynq: 0, neg: 0, aff: 0 };
  private nextBlink = 1.5;
  private blinkStart = -10;
  private nextSaccade = 0;
  private saccade = { yaw: 0, pitch: 0 };
  private glance = 0;
  private seed = Math.random() * 100;

  update(p: Performance): FaceState {
    const { time: t, dt } = p;
    const ease = (tau: number) => 1 - Math.exp(-dt / tau);

    // Facial grammar fades in and out smoothly.
    for (const m of Object.keys(this.markerLevel) as FaceMarker[]) {
      this.markerLevel[m] += ((p.marker === m ? 1 : 0) - this.markerLevel[m]) * ease(0.14);
    }

    const target: Record<Expression, number> = Object.fromEntries(
      EXPRESSIONS.map((e) => [e, REST[e] ?? 0]),
    ) as Record<Expression, number>;
    for (const m of Object.keys(MARKERS) as FaceMarker[]) {
      const level = this.markerLevel[m];
      for (const [k, v] of Object.entries(MARKERS[m]) as [Expression, number][]) {
        target[k] = target[k] * (1 - level) + v * level;
      }
    }
    if (p.sign) {
      const mouth = mouthShape(p.sign.word, p.sign.progress);
      for (const [k, v] of Object.entries(mouth) as [Expression, number][]) target[k] = Math.max(target[k], v);
      // Mouthing relaxes the resting smile and pressed lips.
      if (mouth.mouthOpen || mouth.pucker) target.smile *= 0.5;
    }
    for (const e of EXPRESSIONS) {
      const tau = e === "mouthOpen" || e === "pucker" || e === "wide" || e === "press" ? 0.06 : 0.12;
      this.weights[e] += (target[e] - this.weights[e]) * ease(tau);
    }

    // Blinks every few seconds (sometimes a double blink), fast close, slower open.
    if (t >= this.nextBlink) {
      this.blinkStart = t;
      this.nextBlink = t + (Math.random() < 0.15 ? 0.32 : 2.2 + Math.random() * 3.5);
    }
    const bt = (t - this.blinkStart) / 0.18;
    const blink = bt < 0 || bt > 1 ? 0 : bt < 0.35 ? bt / 0.35 : 1 - (bt - 0.35) / 0.65;
    const weights = { ...this.weights, blink: Math.max(this.weights.blink, blink) };

    // Eyes: tiny saccades; glance at the hand at the start of fingerspelling.
    if (t >= this.nextSaccade) {
      this.nextSaccade = t + 0.7 + Math.random() * 2.2;
      this.saccade = { yaw: (Math.random() - 0.5) * 0.06, pitch: (Math.random() - 0.5) * 0.04 };
    }
    const look = p.sign?.fingerspelled && p.sign.progress < 0.3 && p.sign.elapsed > 0.05 ? 1 : 0;
    this.glance += (look - this.glance) * ease(0.1);

    // Head: question lean, shake for negation, nod for affirmation, idle drift.
    const L = this.markerLevel;
    const s = this.seed;
    const drift = (f: number, o: number) => Math.sin(t * f + s + o) * 0.6 + Math.sin(t * f * 2.3 + s * 1.7 + o) * 0.4;
    const head = {
      pitch: 0.05 * L.whq + 0.1 * L.ynq + 0.09 * L.aff * Math.max(0, Math.sin(t * 2 * Math.PI * 2.1)) + 0.012 * drift(0.37, 1),
      yaw: 0.16 * L.neg * Math.sin(t * 2 * Math.PI * 2.4) + 0.015 * drift(0.29, 2),
      roll: 0.045 * L.whq - 0.02 * L.ynq + 0.01 * drift(0.23, 3),
    };

    return { weights, head, glance: this.glance, saccade: this.saccade, breath: Math.sin((t * 2 * Math.PI) / 4.4) };
  }
}
