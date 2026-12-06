"""Record a sign from ASL video: MediaPipe landmarks -> avatar clip.

Usage::

    python -m silent_stage.extract path/to/hello.mp4 --gloss HELLO
    python -m silent_stage.extract clip.mp4 --gloss MUSIC --start 1.2 --end 2.6

This writes ``data/signs/<GLOSS>.json``. The API loads it on start-up, and
from then on the avatar plays the recorded sign instead of fingerspelling
the word.

Uses MediaPipe's Pose Landmarker and Hand Landmarker (Tasks API). The model
files (~30 MB) are downloaded once into ``models/mediapipe``.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

from .skeleton import MEDIAPIPE_POSE_IDS, POSE_INDEX, REST_POSE, round_frame

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "mediapipe"
SIGNS_DIR = ROOT / "data" / "signs"
MODEL_URLS = {
    "pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
}


def ensure_model(kind: str) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / Path(MODEL_URLS[kind]).name
    if not path.exists():
        print(f"downloading {kind} model -> {path}")
        urllib.request.urlretrieve(MODEL_URLS[kind], path)
    return path


def detect(video: str, start: float = 0.0, end: float | None = None, mirror: bool = False):
    """Run MediaPipe on every frame. Returns raw detections and the video fps."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    pose_lm = vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model("pose"))),
            running_mode=vision.RunningMode.VIDEO,
        )
    )
    hand_lm = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model("hand"))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
        )
    )
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    raw = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = index / fps
        index += 1
        if t < start or (end is not None and t > end):
            continue
        if mirror:
            frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int(t * 1000)
        pose = pose_lm.detect_for_video(image, ts)
        hands = hand_lm.detect_for_video(image, ts)
        found = bool(pose.pose_landmarks and pose.pose_world_landmarks)
        raw.append(
            {
                # Image-space landmarks (0..1) are used to match hands to arms;
                # metric "world" landmarks give the 3D shape.
                "pose": np.array([[p.x, p.y, p.visibility or 0.0] for p in pose.pose_landmarks[0]]) if found else None,
                "pose_world": np.array([[p.x, p.y, p.z] for p in pose.pose_world_landmarks[0]]) if found else None,
                "hands": [np.array([[p.x, p.y] for p in h]) for h in hands.hand_landmarks],
                "hands_world": [np.array([[p.x, p.y, p.z] for p in h]) for h in hands.hand_world_landmarks],
            }
        )
    cap.release()
    pose_lm.close()
    hand_lm.close()
    return raw, float(fps)


def _interpolate_gaps(values: list, max_gap: int = 12) -> list:
    """Fill short runs of missing detections by linear interpolation."""
    out = list(values)
    known = [i for i, v in enumerate(out) if v is not None]
    if not known:
        return out
    for a, b in zip(known, known[1:]):
        if 1 < b - a <= max_gap + 1:
            for i in range(a + 1, b):
                k = (i - a) / (b - a)
                out[i] = out[a] * (1 - k) + out[b] * k
    first, last = known[0], known[-1]
    for i in range(0, first):
        if first - i <= max_gap:
            out[i] = out[first]
    for i in range(last + 1, len(out)):
        if i - last <= max_gap:
            out[i] = out[last]
    return out


def _smooth(values: list, radius: int = 1) -> list:
    out = list(values)
    for i, v in enumerate(values):
        if v is None:
            continue
        window = [values[j] for j in range(max(0, i - radius), min(len(values), i + radius + 1)) if values[j] is not None]
        out[i] = np.mean(window, axis=0)
    return out


def _to_body_axes(vectors: np.ndarray) -> np.ndarray:
    """MediaPipe world axes (x right, y down, z away) -> body space (x right, y up, z to viewer)."""
    return vectors * np.array([1.0, -1.0, -1.0])


def to_body_space(raw: list[dict]) -> list[dict]:
    """Convert MediaPipe detections into the normalized body space.

    Pose and hands use MediaPipe's metric 3D world landmarks, so a signer who
    turns sideways keeps correct proportions. Scale: median shoulder width.
    """
    widths = [
        np.linalg.norm(item["pose_world"][11] - item["pose_world"][12])
        for item in raw
        if item.get("pose_world") is not None
    ]
    if not widths:
        raise SystemExit("no person detected in the video")
    shoulder_m = float(np.median(widths))

    poses, lefts, rights = [], [], []
    for item in raw:
        world = item.get("pose_world")
        if world is None:
            poses.append(None)
            lefts.append(None)
            rights.append(None)
            continue
        image, vis = item["pose"][:, :2], item["pose"][:, 2]
        mid = (world[11] + world[12]) / 2
        pose = _to_body_axes(world[MEDIAPIPE_POSE_IDS] - mid) / shoulder_m
        # Hips and nose are often off-screen or unreliable: use rest values then.
        for name, mp_id in (("left_hip", 23), ("right_hip", 24), ("nose", 0)):
            if vis[mp_id] < 0.5:
                pose[POSE_INDEX[name]] = REST_POSE[POSE_INDEX[name]]
        poses.append(pose)

        slots = {"left": None, "right": None}
        for hand_img, hand_world in zip(item["hands"], item["hands_world"]):
            # Assign each hand to the closer pose wrist. MediaPipe's own
            # handedness labels assume a mirrored selfie image.
            d_left = np.linalg.norm(hand_img[0] - image[15])
            d_right = np.linalg.norm(hand_img[0] - image[16])
            side = "left" if d_left < d_right else "right"
            if slots[side] is not None:
                continue
            wrist = pose[POSE_INDEX[f"{side}_wrist"]]
            slots[side] = wrist + _to_body_axes(hand_world - hand_world[0]) / shoulder_m
        lefts.append(slots["left"])
        rights.append(slots["right"])

    poses = _smooth(_interpolate_gaps(poses, 10**6))
    lefts = _smooth(_interpolate_gaps(lefts))
    rights = _smooth(_interpolate_gaps(rights))
    frames = []
    for pose, left, right in zip(poses, lefts, rights):
        if pose is None:
            continue
        # Keep each hand attached to its (smoothed) wrist.
        for side, hand in (("left", left), ("right", right)):
            if hand is not None:
                hand = hand - hand[0] + pose[POSE_INDEX[f"{side}_wrist"]]
            if side == "left":
                left = hand
            else:
                right = hand
        frames.append(round_frame({"pose": pose, "left": left, "right": right}))
    return frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--gloss", required=True, help="gloss this clip signs, e.g. HELLO")
    parser.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    parser.add_argument("--end", type=float, default=None, help="end time in seconds")
    parser.add_argument("--mirror", action="store_true", help="flip a mirrored (selfie) video first")
    parser.add_argument("--out", default=None, help=f"output JSON (default {SIGNS_DIR}/<GLOSS>.json)")
    args = parser.parse_args(argv)

    raw, fps = detect(args.video, args.start, args.end, args.mirror)
    frames = to_body_space(raw)
    hands_seen = sum(1 for f in frames if f["left"] is not None or f["right"] is not None)
    out = Path(args.out) if args.out else SIGNS_DIR / f"{args.gloss.upper()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"gloss": args.gloss.upper(), "fps": fps, "source": Path(args.video).name, "frames": frames})
    )
    print(f"{len(frames)} frames ({hands_seen} with hands) at {fps:.1f} fps -> {out}")


if __name__ == "__main__":
    main()
