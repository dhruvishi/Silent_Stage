export type Vec3 = [number, number, number];

/** One animation frame in "body space" (see backend/silent_stage/skeleton.py). */
export interface Frame {
  pose: Vec3[]; // nose, L/R shoulder, L/R elbow, L/R wrist, L/R hip
  left: Vec3[] | null; // 21 MediaPipe hand landmarks
  right: Vec3[] | null;
}

export type SignKind = "recorded" | "authored" | "fingerspelled";

/**
 * Facial grammar ("non-manual markers") the face shows while a sign is made:
 * WH-question, yes/no question, negation (head shake), affirmation (nod).
 */
export type FaceMarker = "whq" | "ynq" | "neg" | "aff";

export interface TimelineItem {
  token: string;
  sign: string;
  kind: SignKind;
  start: number;
  end: number;
  line?: number;
  face?: FaceMarker;
  letters?: { letter: string; start: number; end: number }[];
}

export interface Animation {
  fps: number;
  frames: Frame[];
  timeline: TimelineItem[];
}

export interface GlossLine {
  text: string;
  gloss: string[];
  faces?: (FaceMarker | null)[];
}

export interface TranslateResponse {
  engine: string;
  lines: GlossLine[];
  animation: Animation;
}

export interface Segment {
  start: number;
  end: number;
  text: string;
  gloss: string[];
  animation: Animation;
}

export interface TranscribeResponse {
  engine: string;
  text: string;
  language: string;
  segments: Segment[];
}

export interface ApiInfo {
  version: string;
  gloss_engine: string;
  speech_model: string;
  signs: { recorded: string[]; authored: string[]; fingerspelling: string[] };
}
