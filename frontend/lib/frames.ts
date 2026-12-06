import type { Frame, Vec3 } from "./types";

/** Linear blend between two animation frames (missing hands stay missing). */
export function lerpFrame(a: Frame, b: Frame, k: number): Frame {
  const mix = (x: Vec3[] | null, y: Vec3[] | null) => {
    if (!x || !y) return x ?? y;
    return x.map((p, i) => [
      p[0] + (y[i][0] - p[0]) * k,
      p[1] + (y[i][1] - p[1]) * k,
      p[2] + (y[i][2] - p[2]) * k,
    ]) as Vec3[];
  };
  return { pose: mix(a.pose, b.pose)!, left: mix(a.left, b.left), right: mix(a.right, b.right) };
}

