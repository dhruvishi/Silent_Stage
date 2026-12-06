import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { Frame, Vec3 } from "@/lib/types";
import { EXPRESSIONS, FaceAnimator, type Expression, type FaceState } from "./face";
import type { Performance, Rig } from "./types";

/*
 * Retargets body-space frames onto a skinned glTF character.
 *
 * Landmark positions can't be copied onto a rig with different proportions,
 * so each bone is AIMED instead: we rotate it until it points the same way
 * as the matching landmark segment (shoulder→elbow, knuckle→knuckle…). Hands
 * get a full orientation match from the palm (wrist, index, middle and pinky
 * knuckles), so the palm faces the right way even when the fingers curl.
 *
 * Bone names are recognised for MakeHuman (the bundled avatar), Mixamo and
 * Ready Player Me rigs.
 *
 * On top of the hands, the rig performs: facial grammar, mouthing, blinks and
 * gaze (face.ts) through the avatar's morph targets and eye bones, plus
 * breathing and small head movements. Morph targets are found by the bundled
 * avatar's names or by ARKit blendshape names (Ready Player Me and others).
 */

// ARKit-style blendshape names for each of our expressions.
const ARKIT: Record<Expression, string[]> = {
  blink: ["eyeBlinkLeft", "eyeBlinkRight"],
  squint: ["eyeSquintLeft", "eyeSquintRight"],
  eyesWide: ["eyeWideLeft", "eyeWideRight"],
  browsUp: ["browOuterUpLeft", "browOuterUpRight", "browInnerUp"],
  browsInnerUp: ["browInnerUp"],
  browsDown: ["browDownLeft", "browDownRight"],
  mouthOpen: ["jawOpen"],
  smile: ["mouthSmileLeft", "mouthSmileRight"],
  pucker: ["mouthPucker", "mouthFunnel"],
  wide: ["mouthStretchLeft", "mouthStretchRight"],
  press: ["mouthPressLeft", "mouthPressRight", "mouthClose"],
};
// The bundled avatar's mouth-open target is a full jaw drop; mouthing uses a fraction.
const OWN_SCALE: Partial<Record<Expression, number>> = { mouthOpen: 0.32, pucker: 0.8, wide: 0.7 };

interface MorphBinding {
  mesh: THREE.Mesh;
  slots: [Expression, number, number][]; // expression, influence index, scale
}

type Side = "L" | "R";
const FINGERS = ["thumb", "index", "middle", "ring", "pinky"] as const;
type Finger = (typeof FINGERS)[number];

// Landmark chains per finger (MediaPipe hand indices), one segment per bone.
const FINGER_LANDMARKS: Record<Finger, number[]> = {
  thumb: [1, 2, 3, 4],
  index: [5, 6, 7, 8],
  middle: [9, 10, 11, 12],
  ring: [13, 14, 15, 16],
  pinky: [17, 18, 19, 20],
};
const MH_FINGER: Record<Finger, number> = { thumb: 1, index: 2, middle: 3, ring: 4, pinky: 5 };
const MIXAMO_FINGER: Record<Finger, string> = { thumb: "Thumb", index: "Index", middle: "Middle", ring: "Ring", pinky: "Pinky" };

function candidates(role: string, side?: Side, finger?: Finger, k?: number): string[] {
  const s = side === "L" ? "l" : "r";
  const long = side === "L" ? "left" : "right";
  switch (role) {
    case "spine":
      return ["spine03", "spine1", "spine2", "spine"];
    case "neck":
      return ["neck01", "neck"];
    case "head":
      return ["head"];
    case "eye":
      return [`eye.${s}`, `${long}eye`, `eye_${s}`];
    case "upperArm":
      return [`upperarm01.${s}`, `${long}arm`, `upperarm.${s}`, `upperarm_${s}`, `${long}upperarm`];
    case "lowerArm":
      return [`lowerarm01.${s}`, `${long}forearm`, `forearm.${s}`, `lowerarm_${s}`, `${long}lowerarm`];
    case "hand":
      return [`wrist.${s}`, `${long}hand`, `hand.${s}`, `hand_${s}`];
    case "finger":
      return [`finger${MH_FINGER[finger!]}-${k}.${s}`, `${long}hand${MIXAMO_FINGER[finger!].toLowerCase()}${k}`];
    case "fingerEnd":
      return [`${long}hand${MIXAMO_FINGER[finger!].toLowerCase()}4`];
  }
  return [];
}

// GLTFLoader strips "." ":" "/" "[]" from node names, so compare names with
// punctuation removed: "upperarm01.L", "upperarm01L" and "UpperArm01_L" all match.
const normalize = (name: string) => name.toLowerCase().replace(/^mixamorig[:_]?/, "").replace(/[\s._:/\-[\]]/g, "");

interface ArmBones {
  upper: THREE.Bone;
  lower: THREE.Bone;
  hand: THREE.Bone;
  fingers: Partial<Record<Finger, { bones: THREE.Bone[]; tip: THREE.Object3D | THREE.Vector3 | null }>>;
}

const tmp = {
  a: new THREE.Vector3(),
  b: new THREE.Vector3(),
  c: new THREE.Vector3(),
  d: new THREE.Vector3(),
  q: new THREE.Quaternion(),
  q2: new THREE.Quaternion(),
  m: new THREE.Matrix4(),
  m2: new THREE.Matrix4(),
};
const vec = (p: Vec3, out: THREE.Vector3) => out.set(p[0], p[1], p[2]);

/** Rotate `bone` (in world space) by `delta`, keeping its parent fixed. */
function rotateWorld(bone: THREE.Object3D, delta: THREE.Quaternion) {
  bone.updateWorldMatrix(true, false);
  const world = bone.getWorldQuaternion(tmp.q2);
  world.premultiply(delta);
  const parentWorld = bone.parent ? bone.parent.getWorldQuaternion(new THREE.Quaternion()) : new THREE.Quaternion();
  bone.quaternion.copy(parentWorld.invert().multiply(world));
  bone.updateMatrixWorld(true);
}

function worldPos(target: THREE.Object3D | THREE.Vector3, from: THREE.Bone, out: THREE.Vector3) {
  if (target instanceof THREE.Vector3) return from.localToWorld(out.copy(target));
  return target.getWorldPosition(out);
}

/** Aim `bone` so the segment bone→end points along `dir` (world space). */
function aim(bone: THREE.Bone, end: THREE.Object3D | THREE.Vector3, dir: THREE.Vector3) {
  if (dir.lengthSq() < 1e-10) return;
  bone.updateWorldMatrix(true, true);
  const from = bone.getWorldPosition(tmp.a);
  const to = worldPos(end, bone, tmp.b);
  const current = to.sub(from);
  if (current.lengthSq() < 1e-12) return;
  rotateWorld(bone, tmp.q.setFromUnitVectors(current.normalize(), dir.clone().normalize()));
}

/** Orthonormal palm frame from wrist, index, middle and pinky knuckles. */
function palmBasis(wrist: THREE.Vector3, index: THREE.Vector3, middle: THREE.Vector3, pinky: THREE.Vector3, out: THREE.Matrix4) {
  const up = middle.clone().sub(wrist).normalize();
  const across = index.clone().sub(pinky);
  across.addScaledVector(up, -across.dot(up)).normalize();
  const normal = new THREE.Vector3().crossVectors(up, across);
  return out.makeBasis(across, up, normal);
}

/** Two-bone IK: elbow position for a shoulder→wrist reach, bent towards `pole`. */
function solveElbow(shoulder: THREE.Vector3, wrist: THREE.Vector3, upper: number, lower: number, pole: THREE.Vector3) {
  const reach = wrist.clone().sub(shoulder);
  const dist = Math.min(Math.max(reach.length(), 1e-4), upper + lower - 1e-4);
  const axis = reach.normalize();
  const a = (upper * upper - lower * lower + dist * dist) / (2 * dist);
  const h = Math.sqrt(Math.max(upper * upper - a * a, 0));
  const bend = pole.clone().addScaledVector(axis, -pole.dot(axis));
  if (bend.lengthSq() < 1e-8) bend.set(0, -1, 0).addScaledVector(axis, -axis.y);
  bend.normalize();
  return shoulder.clone().addScaledVector(axis, a).addScaledVector(bend, h);
}

const PROFILE_MIN = -2.0;
const PROFILE_STEP = 0.05;

export class GltfRig implements Rig {
  readonly kind = "gltf";
  root = new THREE.Group();
  floorY = -4;
  top = 1;
  private arms: Record<Side, ArmBones>;
  private spine?: THREE.Bone;
  private head?: THREE.Bone;
  private rest = new Map<THREE.Object3D, THREE.Quaternion>();
  private armLength = { upper: 0.8, lower: 0.75 };
  /** Front surface (max z) of torso and head per height band, for hand clearance. */
  private front: number[] = [];
  private gltfScene: THREE.Object3D;
  private neck?: THREE.Bone;
  private eyes: { bone: THREE.Bone; forward: THREE.Vector3 }[] = [];
  private morphs: MorphBinding[] = [];
  private face = new FaceAnimator();

  private constructor(scene: THREE.Object3D) {
    this.gltfScene = scene;
    const byName = new Map<string, THREE.Bone>();
    scene.traverse((o) => {
      if ((o as THREE.Bone).isBone) byName.set(normalize(o.name), o as THREE.Bone);
      const mesh = o as THREE.Mesh;
      if (mesh.isMesh) {
        mesh.frustumCulled = false;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        const dict = mesh.morphTargetDictionary;
        if (dict && mesh.morphTargetInfluences) {
          const slots: MorphBinding["slots"] = [];
          for (const e of EXPRESSIONS) {
            if (e in dict) slots.push([e, dict[e], OWN_SCALE[e] ?? 1]);
            else for (const name of ARKIT[e]) if (name in dict) slots.push([e, dict[name], 1]);
          }
          if (slots.length) this.morphs.push({ mesh, slots });
        }
      }
    });
    const find = (role: string, side?: Side, finger?: Finger, k?: number) =>
      candidates(role, side, finger, k)
        .map((n) => byName.get(normalize(n)))
        .find(Boolean);

    const arm = (side: Side): ArmBones => {
      const upper = find("upperArm", side);
      const lower = find("lowerArm", side);
      const hand = find("hand", side);
      if (!upper || !lower || !hand) {
        throw new Error("This model has no recognisable arm bones (MakeHuman, Mixamo or Ready Player Me rigs are supported).");
      }
      const fingers: ArmBones["fingers"] = {};
      for (const f of FINGERS) {
        const bones = [1, 2, 3].map((k) => find("finger", side, f, k)).filter(Boolean) as THREE.Bone[];
        if (bones.length !== 3) continue;
        const last = bones[2];
        const tail = last.userData?.tail as number[] | undefined;
        const tip = tail ? new THREE.Vector3(...tail) : find("fingerEnd", side, f) ?? null;
        fingers[f] = { bones, tip };
      }
      return { upper, lower, hand, fingers };
    };
    this.arms = { L: arm("L"), R: arm("R") };
    this.spine = find("spine");
    this.neck = find("neck");
    this.head = find("head");

    // Normalise facing: the character's left arm must be on +x (facing +z).
    scene.updateMatrixWorld(true);
    const l = this.arms.L.upper.getWorldPosition(new THREE.Vector3());
    const r = this.arms.R.upper.getWorldPosition(new THREE.Vector3());
    if (l.x < r.x) scene.rotation.y += Math.PI;
    scene.updateMatrixWorld(true);

    // Scale so one stage unit = shoulder width, with the shoulders at the origin.
    this.arms.L.upper.getWorldPosition(l);
    this.arms.R.upper.getWorldPosition(r);
    const width = l.distanceTo(r) || 1;
    const mid = l.clone().add(r).multiplyScalar(0.5);
    this.root.add(scene);
    this.root.scale.setScalar(1 / width);
    this.root.position.copy(mid).multiplyScalar(-1 / width);
    this.root.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(this.root);
    this.floorY = box.min.y;
    this.top = box.max.y;

    const L = this.arms.L;
    const pos = (o: THREE.Object3D) => o.getWorldPosition(new THREE.Vector3());
    this.armLength = { upper: pos(L.upper).distanceTo(pos(L.lower)), lower: pos(L.lower).distanceTo(pos(L.hand)) };

    // Depth profile of the body in its rest pose (arms are outside |x| < 0.42).
    const bands = Math.ceil((this.top - PROFILE_MIN) / PROFILE_STEP) + 1;
    this.front = new Array(bands).fill(-Infinity);
    const p = new THREE.Vector3();
    this.root.traverse((o) => {
      const mesh = o as THREE.SkinnedMesh;
      if (!mesh.isSkinnedMesh) return;
      const attr = mesh.geometry.getAttribute("position");
      for (let i = 0; i < attr.count; i++) {
        p.fromBufferAttribute(attr, i).applyMatrix4(mesh.matrixWorld);
        if (Math.abs(p.x) > 0.42) continue;
        const band = Math.round((p.y - PROFILE_MIN) / PROFILE_STEP);
        if (band >= 0 && band < bands && p.z > this.front[band]) this.front[band] = p.z;
      }
    });

    // Eyes: remember which local axis looks forward (+z on stage) at rest.
    for (const side of ["L", "R"] as Side[]) {
      const bone = find("eye", side);
      if (!bone) continue;
      const q = bone.getWorldQuaternion(new THREE.Quaternion()).invert();
      this.eyes.push({ bone, forward: new THREE.Vector3(0, 0, 1).applyQuaternion(q) });
    }

    const driven: THREE.Object3D[] = [this.spine, this.neck, this.head, ...this.eyes.map((e) => e.bone)].filter(
      Boolean,
    ) as THREE.Object3D[];
    for (const side of ["L", "R"] as Side[]) {
      const a = this.arms[side];
      driven.push(a.upper, a.lower, a.hand, ...Object.values(a.fingers).flatMap((f) => f!.bones));
    }
    for (const b of driven) this.rest.set(b, b.quaternion.clone());
  }

  static async load(url: string): Promise<GltfRig> {
    const gltf = await new GLTFLoader().loadAsync(url);
    gltf.scene.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh) return;
      for (const mat of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        const m = mat as THREE.MeshStandardMaterial;
        if (m.name === "Skin" || m.name === "Face") m.envMapIntensity = 0.55;
        if (m.name === "Eyes") m.envMapIntensity = 1.2;
        // Alpha-to-coverage gives hair and lashes soft, anti-aliased edges.
        if (m.name === "HairStrands" || m.name === "Lashes") {
          m.alphaToCoverage = true;
          m.envMapIntensity = 0.5;
        }
        // Hair cards face outwards; their back faces would catch the rim light.
        if (m.name === "HairStrands") m.side = THREE.FrontSide;
        if (m.name === "Hair") m.depthWrite = false;
      }
    });
    return new GltfRig(gltf.scene);
  }

  update(frame: Frame, performance?: Performance) {
    for (const [bone, q] of this.rest) bone.quaternion.copy(q);
    this.root.updateMatrixWorld(true);
    const pose = frame.pose;
    const { a, b, c, d, m, m2, q } = tmp;
    const face = performance ? this.face.update(performance) : null;

    // Torso: match the shoulder line and spine direction.
    if (this.spine) {
      const across = vec(pose[1], a).sub(vec(pose[2], b));
      const shoulders = vec(pose[1], c).add(vec(pose[2], d)).multiplyScalar(0.5);
      const hips = vec(pose[7], b).add(vec(pose[8], d)).multiplyScalar(0.5);
      const up = shoulders.clone().sub(hips).normalize();
      across.addScaledVector(up, -across.dot(up)).normalize();
      const target = m.makeBasis(across, up, new THREE.Vector3().crossVectors(across, up));
      q.setFromRotationMatrix(target);
      if (Math.abs(q.w) < 0.9999) rotateWorld(this.spine, q.clone());
      if (face) {
        // Breathing and a slow weight shift.
        const t = performance!.time;
        const e = new THREE.Euler(-0.008 * face.breath, 0.006 * Math.sin(t * 0.83), 0.008 * Math.sin(t * 0.61 + 1));
        rotateWorld(this.spine, new THREE.Quaternion().setFromEuler(e));
      }
    }

    // Head: turn towards where the nose points (damped).
    if (this.head) {
      const shoulders = vec(pose[1], a).add(vec(pose[2], b)).multiplyScalar(0.5);
      const facing = vec(pose[0], c).sub(shoulders);
      facing.y = 0;
      facing.z += 0.25;
      if (facing.lengthSq() > 1e-6) {
        const turn = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), facing.normalize());
        rotateWorld(this.head, new THREE.Quaternion().slerp(turn, 0.6));
      }
      if (face) {
        // Nods, shakes and question tilts, shared between neck and head.
        const { pitch, yaw, roll } = face.head;
        const e = new THREE.Euler(pitch, yaw, roll, "YXZ");
        const full = new THREE.Quaternion().setFromEuler(e);
        if (this.neck) {
          rotateWorld(this.neck, new THREE.Quaternion().slerp(full, 0.4));
          rotateWorld(this.head, new THREE.Quaternion().slerp(full, 0.6));
        } else {
          rotateWorld(this.head, full);
        }
      }
    }

    for (const side of ["L", "R"] as Side[]) {
      const arm = this.arms[side];
      const [s, e, w] = side === "L" ? [1, 3, 5] : [2, 4, 6];
      const hand = side === "L" ? frame.left : frame.right;
      // Arms: scale the shoulder→wrist reach to this body, keep the hand in
      // front of the torso and face, then solve the elbow with two-bone IK.
      const wrist = hand ? hand[0] : pose[w];
      const dS = vec(pose[s], new THREE.Vector3());
      const dE = vec(pose[e], new THREE.Vector3());
      const dW = vec(wrist, new THREE.Vector3());
      const dataLen = dE.distanceTo(dS) + dW.distanceTo(dE) || 1;
      const { upper, lower } = this.armLength;
      arm.upper.updateWorldMatrix(true, false);
      const shoulder = arm.upper.getWorldPosition(new THREE.Vector3());
      const target = shoulder.clone().add(dW.clone().sub(dS).multiplyScalar((upper + lower) / dataLen));
      target.z = Math.max(target.z, this.clearance(target));
      const pole = dE.clone().sub(dS.clone().add(dW).multiplyScalar(0.5));
      const elbow = solveElbow(shoulder, target, upper, lower, pole);
      aim(arm.upper, arm.lower, elbow.clone().sub(shoulder));
      arm.lower.updateWorldMatrix(true, false);
      aim(arm.lower, arm.hand, target.clone().sub(arm.lower.getWorldPosition(new THREE.Vector3())));
      if (!hand) continue;

      // Palm orientation: rotate the hand so its knuckle frame matches the landmarks.
      const fi = arm.fingers.index?.bones[0];
      const fm = arm.fingers.middle?.bones[0];
      const fp = arm.fingers.pinky?.bones[0];
      if (fi && fm && fp) {
        arm.hand.updateWorldMatrix(true, true);
        const current = palmBasis(
          arm.hand.getWorldPosition(new THREE.Vector3()),
          fi.getWorldPosition(new THREE.Vector3()),
          fm.getWorldPosition(new THREE.Vector3()),
          fp.getWorldPosition(new THREE.Vector3()),
          m,
        );
        const target = palmBasis(
          vec(hand[0], new THREE.Vector3()),
          vec(hand[5], new THREE.Vector3()),
          vec(hand[9], new THREE.Vector3()),
          vec(hand[17], new THREE.Vector3()),
          m2,
        );
        const delta = new THREE.Quaternion().setFromRotationMatrix(target.multiply(current.transpose()));
        rotateWorld(arm.hand, delta);
      }

      // Fingers: aim each phalanx along its landmark segment.
      for (const f of FINGERS) {
        const finger = arm.fingers[f];
        if (!finger) continue;
        const ids = FINGER_LANDMARKS[f];
        for (let k = 0; k < 3; k++) {
          const end = k < 2 ? finger.bones[k + 1] : finger.tip;
          if (!end) continue;
          const dir = vec(hand[ids[k + 1]], a).sub(vec(hand[ids[k]], b)).clone();
          aim(finger.bones[k], end, dir);
        }
      }
    }
    if (face) this.perform(face, performance!.viewer);
  }

  /** Eyes on the audience (or the hand), and the face's expression weights. */
  private perform(face: FaceState, viewer: THREE.Vector3) {
    const hand = this.arms.R.fingers.middle?.bones[0] ?? this.arms.R.hand;
    const target = viewer.clone().lerp(hand.getWorldPosition(new THREE.Vector3()), face.glance);
    for (const { bone, forward } of this.eyes) {
      bone.updateWorldMatrix(true, false);
      const pos = bone.getWorldPosition(new THREE.Vector3());
      const current = forward.clone().applyQuaternion(bone.getWorldQuaternion(new THREE.Quaternion())).normalize();
      const want = target.clone().sub(pos).normalize();
      want.applyEuler(new THREE.Euler(face.saccade.pitch, face.saccade.yaw, 0));
      const delta = new THREE.Quaternion().setFromUnitVectors(current, want);
      // Eyes can only turn so far; beyond that the head would have to turn.
      const angle = 2 * Math.acos(Math.min(1, Math.abs(delta.w)));
      const limit = 0.38;
      if (angle > limit) delta.slerp(new THREE.Quaternion(), 1 - limit / angle);
      rotateWorld(bone, delta);
    }
    for (const { mesh, slots } of this.morphs) {
      const influences = mesh.morphTargetInfluences!;
      for (const [e, index, scale] of slots) influences[index] = Math.min(1, face.weights[e] * scale);
    }
  }

  /** Smallest z that keeps a hand at `p` in front of the body (with a margin). */
  private clearance(p: THREE.Vector3) {
    if (Math.abs(p.x) > 0.5 || !this.front.length) return -Infinity;
    const band = Math.round((p.y - PROFILE_MIN) / PROFILE_STEP);
    let front = -Infinity;
    for (let k = band - 1; k <= band + 1; k++) if (k >= 0 && k < this.front.length) front = Math.max(front, this.front[k]);
    const falloff = Math.max(0, 1 - Math.max(0, Math.abs(p.x) - 0.3) / 0.2);
    return front + 0.09 - (1 - falloff) * 0.5;
  }

  dispose() {
    this.gltfScene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (!mesh.isMesh) return;
      mesh.geometry.dispose();
      for (const mat of Array.isArray(mesh.material) ? mesh.material : [mesh.material]) {
        for (const value of Object.values(mat)) if (value instanceof THREE.Texture) value.dispose();
        mat.dispose();
      }
    });
  }
}
