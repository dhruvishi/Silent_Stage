"use client";

import { useEffect, useLayoutEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { lerpFrame } from "@/lib/frames";
import type { Animation, FaceMarker } from "@/lib/types";
import { GltfRig } from "./avatar/gltfRig";
import { Mannequin } from "./avatar/mannequin";
import type { AvatarChoice, Performance, Rig } from "./avatar/types";

/*
 * The 3D stage. Frames arrive in "body space": origin between the shoulders,
 * one unit per shoulder width, +x to the viewer's right, +y up and +z towards
 * the viewer. These are Three.js's own axes, so rigs need no conversion.
 */

export const REALISTIC_AVATAR_URL = "/avatars/aria.glb";

interface Props {
  animation: Animation | null;
  playing: boolean;
  /** Change this number to restart playback from the first frame. */
  playId: number;
  avatar: AvatarChoice;
  onFrame?: (frame: number) => void;
  onEnded?: () => void;
  onAvatarStatus?: (status: { loading: boolean; error?: string }) => void;
}

interface Stage {
  scene: THREE.Scene;
  floor: THREE.Object3D;
  rig: Rig | null;
  frame: (rig: Rig) => void;
}

/** Signing space: from just above the head down to the hands at rest. */
const BOTTOM = -1.5;

/** Frames either side of a sign over which its facial grammar carries on. */
const MARKER_REACH = 8;

/** What the face should do at frame `f`: the sign being made and the facial grammar. */
function cues(anim: Animation, f: number): Pick<Performance, "sign" | "marker"> {
  let sign: Performance["sign"] = null;
  let marker: FaceMarker | null = null;
  let markerDistance = Infinity;
  for (const item of anim.timeline) {
    if (f >= item.start && f <= item.end) {
      const span = Math.max(1, item.end - item.start + 1);
      sign = {
        word: item.sign.replace(/-/g, " "),
        fingerspelled: item.kind === "fingerspelled",
        progress: (f - item.start) / span,
        elapsed: (f - item.start) / anim.fps,
      };
    }
    if (item.face) {
      const distance = f < item.start ? item.start - f : f > item.end ? f - item.end : 0;
      if (distance <= MARKER_REACH && distance < markerDistance) {
        marker = item.face;
        markerDistance = distance;
      }
    }
  }
  return { sign, marker };
}

export default function AvatarStage({ animation, playing, playId, avatar, onFrame, onEnded, onAvatarStatus }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<Stage | null>(null);
  const state = useRef({ animation, playing, time: 0, lastFrame: -1, ended: false });
  const callbacks = useRef({ onFrame, onEnded, onAvatarStatus });

  useEffect(() => {
    callbacks.current = { onFrame, onEnded, onAvatarStatus };
  }, [onFrame, onEnded, onAvatarStatus]);

  // Layout effects run before the next animation frame, so the render loop
  // never sees a new animation paired with the old playback time.
  useLayoutEffect(() => {
    state.current.animation = animation;
    state.current.time = 0;
    state.current.lastFrame = -1;
    state.current.ended = false;
  }, [animation, playId]);

  useLayoutEffect(() => {
    state.current.playing = playing;
  }, [playing]);

  // Scene, camera, lights and the render loop (created once).
  useEffect(() => {
    const container = containerRef.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envScene = new RoomEnvironment();
    scene.environment = pmrem.fromScene(envScene, 0.04).texture;
    scene.environmentIntensity = 0.45;
    envScene.dispose?.();

    const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 80);
    camera.position.set(0, -0.12, 4.8);

    scene.add(new THREE.HemisphereLight("#f4f1ec", "#6b5a48", 0.95));
    const key = new THREE.DirectionalLight("#fff1dc", 2.3);
    key.position.set(1.5, 3, 4);
    // Soft shadows: hands on the body, hair on the forehead, the body on the floor.
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.camera.left = -3.2;
    key.shadow.camera.right = 3.2;
    key.shadow.camera.top = 3.2;
    key.shadow.camera.bottom = -3.2;
    key.shadow.camera.near = 0.5;
    key.shadow.camera.far = 14;
    key.shadow.bias = -0.0004;
    key.shadow.normalBias = 0.02;
    key.shadow.radius = 4;
    const fill = new THREE.DirectionalLight("#ffe7d6", 0.6);
    fill.position.set(-2.5, 0.5, 3);
    const rim = new THREE.DirectionalLight("#fff6ea", 0.9);
    rim.position.set(-3, 2, -3);
    scene.add(key, fill, rim);

    // The floor only catches the soft shadow, so the stage takes the page's backdrop colour.
    const floor = new THREE.Group();
    const disc = new THREE.Mesh(new THREE.CircleGeometry(3, 64), new THREE.ShadowMaterial({ opacity: 0.16 }));
    disc.receiveShadow = true;
    floor.add(disc);
    floor.rotation.x = -Math.PI / 2;
    scene.add(floor);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.target.set(0, -0.2, 0);
    controls.enablePan = false;
    controls.enableDamping = true;
    controls.minDistance = 2.2;
    controls.maxDistance = 9;
    controls.minAzimuthAngle = -Math.PI / 2.5;
    controls.maxAzimuthAngle = Math.PI / 2.5;
    controls.minPolarAngle = Math.PI / 3.2;
    controls.maxPolarAngle = Math.PI / 1.8;
    controls.update();

    // Frame the camera on the signing space of the current avatar.
    let framedTop = 0.95;
    const frame = (rig?: Rig) => {
      if (rig) framedTop = rig.top;
      const top = framedTop + 0.12;
      const half = (top - BOTTOM) / 2;
      const fit = half / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
      const widthFit = 1.6 / (Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect);
      const dist = Math.max(fit, widthFit) * 1.04;
      const centerY = (top + BOTTOM) / 2;
      controls.target.set(0, centerY, 0);
      camera.position.set(0, centerY + 0.05, dist);
      controls.minDistance = dist * 0.45;
      controls.maxDistance = dist * 1.8;
      controls.update();
    };
    stageRef.current = { scene, floor, rig: null, frame };

    const resize = () => {
      const { clientWidth: w, clientHeight: h } = container;
      if (!w || !h) return;
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      frame();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(container);
    resize();

    let raf = 0;
    let last = performance.now();
    const start = last;
    const viewer = new THREE.Vector3();
    const tick = (now: number) => {
      const dt = Math.min((now - last) / 1000, 0.1);
      last = now;
      const s = state.current;
      const anim = s.animation;
      const rig = stageRef.current?.rig;
      if (rig && anim && anim.frames.length) {
        if (s.playing && !s.ended) s.time += dt;
        const total = anim.frames.length - 1;
        let f = s.time * anim.fps;
        if (f >= total) {
          f = total;
          if (!s.ended) {
            s.ended = true;
            callbacks.current.onEnded?.();
          }
        }
        const i = Math.max(0, Math.min(Math.floor(f), total));
        const a = anim.frames[i];
        const b = anim.frames[Math.min(i + 1, total)];
        camera.getWorldPosition(viewer);
        rig.update(a === b ? a : lerpFrame(a, b, f - i), {
          time: (now - start) / 1000,
          dt,
          viewer,
          ...cues(anim, f),
        });
        rig.root.visible = true;
        if (i !== s.lastFrame) {
          s.lastFrame = i;
          callbacks.current.onFrame?.(i);
        }
      } else if (rig) {
        rig.root.visible = false;
      }
      controls.update();
      renderer.render(scene, camera);
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);

    return () => {
      cancelAnimationFrame(raf);
      observer.disconnect();
      controls.dispose();
      stageRef.current?.rig?.dispose();
      stageRef.current = null;
      scene.environment?.dispose();
      pmrem.dispose();
      renderer.dispose();
      scene.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          obj.geometry.dispose();
          (Array.isArray(obj.material) ? obj.material : [obj.material]).forEach((m) => m.dispose());
        }
      });
      container.removeChild(renderer.domElement);
    };
  }, []);

  // Load / swap the avatar whenever the choice changes.
  const avatarKey = avatar.kind === "custom" ? avatar.url : avatar.kind;
  useEffect(() => {
    let cancelled = false;
    const install = (rig: Rig) => {
      const stage = stageRef.current;
      if (!stage || cancelled) {
        rig.dispose();
        return;
      }
      if (stage.rig) {
        stage.scene.remove(stage.rig.root);
        stage.rig.dispose();
      }
      stage.rig = rig;
      stage.scene.add(rig.root);
      stage.floor.position.y = rig.floorY;
      stage.frame(rig);
      // Re-apply the current frame immediately (no pop on swap).
      state.current.lastFrame = -1;
    };
    if (avatar.kind === "mannequin") {
      install(new Mannequin());
      callbacks.current.onAvatarStatus?.({ loading: false });
      return;
    }
    callbacks.current.onAvatarStatus?.({ loading: true });
    const url = avatar.kind === "custom" ? avatar.url : REALISTIC_AVATAR_URL;
    GltfRig.load(url)
      .then((rig) => {
        install(rig);
        if (!cancelled) callbacks.current.onAvatarStatus?.({ loading: false });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        install(new Mannequin());
        callbacks.current.onAvatarStatus?.({
          loading: false,
          error: `Couldn't use that avatar: ${err instanceof Error ? err.message : String(err)} Showing the mannequin instead.`,
        });
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [avatarKey]);

  return (
    <div
      ref={containerRef}
      className="h-full w-full [&>canvas]:block [&>canvas]:h-full [&>canvas]:w-full"
      role="img"
      aria-label="3D signing avatar"
    />
  );
}
