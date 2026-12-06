import type * as THREE from "three";
import type { FaceMarker, Frame } from "@/lib/types";

/** What the face and body should be doing besides the hands. */
export interface Performance {
  /** Seconds since the stage started (drives breathing, blinks, glances). */
  time: number;
  /** Seconds since the previous update. */
  dt: number;
  /** Where the audience is: the camera position in world space. */
  viewer: THREE.Vector3;
  /** The sign being made right now, if any. */
  sign: {
    word: string;
    fingerspelled: boolean;
    /** 0 → 1 through the sign. */
    progress: number;
    /** Seconds since the sign started. */
    elapsed: number;
  } | null;
  /** Facial grammar active now (stays on between the signs of a question). */
  marker: FaceMarker | null;
}

/** Anything the stage can animate from body-space frames. */
export interface Rig {
  readonly kind: "mannequin" | "gltf";
  /** Added to the scene; already scaled so one unit = one shoulder width. */
  root: THREE.Object3D;
  /** Height of the floor under the avatar's feet, in stage units. */
  floorY: number;
  /** Top of the head, in stage units (used to frame the camera). */
  top: number;
  update(frame: Frame, performance?: Performance): void;
  dispose(): void;
}

export type AvatarChoice =
  | { kind: "realistic" }
  | { kind: "mannequin" }
  | { kind: "custom"; url: string; name: string };
