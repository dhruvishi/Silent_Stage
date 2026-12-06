import * as THREE from "three";
import type { Frame, Vec3 } from "@/lib/types";
import type { Rig } from "./types";

/*
 * The stylised mannequin: limbs are cylinders placed between landmarks and
 * each hand has 21 joints, 21 bones and a filled palm. It plays every frame
 * exactly as given, so it's also handy for debugging pose data.
 */

const P = { nose: 0, ls: 1, rs: 2, le: 3, re: 4, lw: 5, rw: 6, lh: 7, rh: 8 };
const FINGER_BONES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [5, 6], [6, 7], [7, 8],
  [9, 10], [10, 11], [11, 12],
  [13, 14], [14, 15], [15, 16],
  [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17], [0, 17], [0, 5],
];
const PALM_TRIANGLES = [0, 5, 9, 0, 9, 13, 0, 13, 17, 0, 1, 5, 1, 2, 5];
const UP = new THREE.Vector3(0, 1, 0);

const v = (p: Vec3, out = new THREE.Vector3()) => out.set(p[0], p[1], p[2]);


class Limb {
  mesh: THREE.Mesh;
  private a = new THREE.Vector3();
  private b = new THREE.Vector3();
  private dir = new THREE.Vector3();

  constructor(radius: number, material: THREE.Material, parent: THREE.Object3D, radiusEnd = radius) {
    this.mesh = new THREE.Mesh(new THREE.CylinderGeometry(radiusEnd, radius, 1, 14), material);
    parent.add(this.mesh);
  }

  set(from: Vec3 | THREE.Vector3, to: Vec3 | THREE.Vector3) {
    const a = Array.isArray(from) ? v(from, this.a) : this.a.copy(from);
    const b = Array.isArray(to) ? v(to, this.b) : this.b.copy(to);
    this.dir.subVectors(b, a);
    const length = this.dir.length();
    this.mesh.position.addVectors(a, b).multiplyScalar(0.5);
    this.mesh.scale.set(1, Math.max(length, 1e-4), 1);
    if (length > 1e-6) this.mesh.quaternion.setFromUnitVectors(UP, this.dir.divideScalar(length));
  }
}

class Hand {
  group = new THREE.Group();
  joints: THREE.Mesh[] = [];
  bones: Limb[] = [];
  palm: THREE.Mesh;
  private positions = new Float32Array(21 * 3);

  constructor(skin: THREE.Material, parent: THREE.Object3D) {
    parent.add(this.group);
    const jointGeo = new THREE.SphereGeometry(1, 12, 10);
    for (let i = 0; i < 21; i++) {
      const joint = new THREE.Mesh(jointGeo, skin);
      const r = i === 0 ? 0.048 : [4, 8, 12, 16, 20].includes(i) ? 0.024 : 0.029;
      joint.scale.setScalar(r);
      this.group.add(joint);
      this.joints.push(joint);
    }
    for (const [a] of FINGER_BONES) {
      const tip = [3, 7, 11, 15, 19].includes(a);
      this.bones.push(new Limb(tip ? 0.024 : 0.029, skin, this.group, tip ? 0.022 : 0.027));
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(this.positions, 3));
    geo.setIndex(PALM_TRIANGLES);
    const palmMat = (skin as THREE.MeshStandardMaterial).clone();
    palmMat.side = THREE.DoubleSide;
    this.palm = new THREE.Mesh(geo, palmMat);
    this.group.add(this.palm);
  }

  update(points: Vec3[] | null) {
    this.group.visible = !!points;
    if (!points) return;
    points.forEach((p, i) => {
      this.joints[i].position.set(p[0], p[1], p[2]);
      this.positions.set(p, i * 3);
    });
    FINGER_BONES.forEach(([a, b], i) => this.bones[i].set(points[a], points[b]));
    const geo = this.palm.geometry;
    geo.attributes.position.needsUpdate = true;
    geo.computeVertexNormals();
    geo.computeBoundingSphere();
  }
}

export class Mannequin implements Rig {
  readonly kind = "mannequin";
  floorY = -1.62;
  top = 0.95;
  root = new THREE.Group();
  private torso: THREE.Mesh;
  private neck: Limb;
  private head: THREE.Group;
  private shoulders: THREE.Mesh[] = [];
  private elbows: THREE.Mesh[] = [];
  private upper: Limb[];
  private fore: Limb[];
  private hands: { left: Hand; right: Hand };
  private tmp = { a: new THREE.Vector3(), b: new THREE.Vector3(), c: new THREE.Vector3(), d: new THREE.Vector3(), m: new THREE.Matrix4() };

  constructor() {
    const skin = new THREE.MeshStandardMaterial({ color: "#f2c9a0", roughness: 0.55, metalness: 0.0 });
    const shirt = new THREE.MeshStandardMaterial({ color: "#1b2338", roughness: 0.85 });
    const sleeve = new THREE.MeshStandardMaterial({ color: "#222c46", roughness: 0.85 });
    const hair = new THREE.MeshStandardMaterial({ color: "#2b1d16", roughness: 0.9 });
    const dark = new THREE.MeshStandardMaterial({ color: "#11151f", roughness: 0.4 });

    this.torso = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.4, 1, 32, 1), shirt);
    this.root.add(this.torso);
    this.neck = new Limb(0.11, skin, this.root);

    this.head = new THREE.Group();
    const skull = new THREE.Mesh(new THREE.SphereGeometry(0.29, 32, 24), skin);
    skull.scale.set(0.86, 1.05, 0.92);
    const cap = new THREE.Mesh(new THREE.SphereGeometry(0.3, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.5), hair);
    cap.scale.set(0.9, 0.95, 0.96);
    cap.position.set(0, 0.04, -0.02);
    cap.rotation.x = -0.25;
    this.head.add(skull, cap);
    for (const x of [-0.09, 0.09]) {
      const eye = new THREE.Mesh(new THREE.SphereGeometry(0.03, 12, 10), dark);
      eye.position.set(x, 0.03, 0.245);
      this.head.add(eye);
    }
    const mouth = new THREE.Mesh(new THREE.TorusGeometry(0.05, 0.011, 8, 16, Math.PI), dark);
    mouth.position.set(0, -0.1, 0.245);
    mouth.rotation.z = Math.PI;
    this.head.add(mouth);
    this.root.add(this.head);

    const ball = new THREE.SphereGeometry(1, 20, 16);
    for (let i = 0; i < 2; i++) {
      const s = new THREE.Mesh(ball, sleeve);
      s.scale.setScalar(0.15);
      const e = new THREE.Mesh(ball, skin);
      e.scale.setScalar(0.075);
      this.root.add(s, e);
      this.shoulders.push(s);
      this.elbows.push(e);
    }
    this.upper = [new Limb(0.11, sleeve, this.root, 0.1), new Limb(0.11, sleeve, this.root, 0.1)];
    this.fore = [new Limb(0.078, skin, this.root, 0.058), new Limb(0.078, skin, this.root, 0.058)];
    this.hands = { left: new Hand(skin, this.root), right: new Hand(skin, this.root) };
  }

  update(frame: Frame) {
    const { a, b, c, d, m } = this.tmp;
    const pose = frame.pose;
    // Torso: oriented box-like cylinder from the hips to the shoulders.
    const shoulderMid = v(pose[P.ls], a).add(v(pose[P.rs], b)).multiplyScalar(0.5);
    const hipMid = v(pose[P.lh], c).add(v(pose[P.rh], d)).multiplyScalar(0.5);
    const up = new THREE.Vector3().subVectors(shoulderMid, hipMid);
    const height = up.length();
    up.normalize();
    const across = v(pose[P.ls], b).sub(v(pose[P.rs], d));
    const width = across.length();
    across.addScaledVector(up, -across.dot(up)).normalize();
    const forward = new THREE.Vector3().crossVectors(across, up).normalize();
    m.makeBasis(across, up, forward);
    this.torso.quaternion.setFromRotationMatrix(m);
    this.torso.position.copy(shoulderMid).addScaledVector(up, -height * 0.5 + 0.06);
    this.torso.scale.set(width * 1.02, height + 0.12, 0.5);

    // Neck and head sit above the shoulders, facing where the nose points.
    const headCenter = shoulderMid.clone().addScaledVector(up, 0.56);
    const nose = v(pose[P.nose], c);
    const face = nose.sub(shoulderMid).addScaledVector(up, -nose.dot(up));
    face.add(forward.clone().multiplyScalar(0.25));
    this.neck.set(shoulderMid, shoulderMid.clone().addScaledVector(up, 0.34));
    this.head.position.copy(headCenter);
    this.head.quaternion.setFromRotationMatrix(
      m.lookAt(new THREE.Vector3(), face.lengthSq() > 1e-6 ? face.normalize().negate() : forward.clone().negate(), up),
    );

    const sides = [
      { s: P.ls, e: P.le, w: P.lw },
      { s: P.rs, e: P.re, w: P.rw },
    ];
    sides.forEach((side, i) => {
      this.shoulders[i].position.set(...pose[side.s]);
      this.elbows[i].position.set(...pose[side.e]);
      this.upper[i].set(pose[side.s], pose[side.e]);
      this.fore[i].set(pose[side.e], pose[side.w]);
    });
    this.hands.left.update(frame.left);
    this.hands.right.update(frame.right);
  }

  dispose() {
    this.root.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        (Array.isArray(obj.material) ? obj.material : [obj.material]).forEach((m) => m.dispose());
      }
    });
  }
}
