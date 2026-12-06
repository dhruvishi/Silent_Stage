"""Turn a gloss sequence into one continuous avatar animation."""

from __future__ import annotations

import numpy as np

from .clips import FPS, REST_LEFT, REST_RIGHT, frame_from_hands
from .lexicon import Lexicon
from .skeleton import POSE_INDEX, round_frame, solve_elbow

TRANSITION_FRAMES = 7
REST_FRAME = frame_from_hands(REST_RIGHT, REST_LEFT)

# ASLG-PC12 style markers the Transformer may produce, e.g. X-I, DESC-GOOD.
_PREFIXES = ("X-", "DESC-")
_ALIASES = {"I": "ME", "MY": "ME", "THANKS": "THANK-YOU", "HI": "HELLO", "YOUR": "YOU"}


def normalize_token(token: str) -> str:
    token = token.strip().upper()
    for prefix in _PREFIXES:
        if token.startswith(prefix) and len(token) > len(prefix):
            token = token[len(prefix) :]
    token = token.strip(".,!?;:\"'()[]")
    return _ALIASES.get(token, token)


def _hand_or_rest(frame: dict, side: str) -> np.ndarray:
    value = frame.get(side)
    return REST_FRAME[side] if value is None else np.asarray(value, float)


def blend_frames(a: dict, b: dict, k: float) -> dict:
    """Blend two frames.

    Hands blend relative to their wrists to keep their shape, and elbows are
    re-solved so the arms keep their length mid-transition.
    """
    pose = np.asarray(a["pose"]) * (1 - k) + np.asarray(b["pose"]) * k
    out = {"pose": pose}
    for side in ("left", "right"):
        ha, hb = _hand_or_rest(a, side), _hand_or_rest(b, side)
        wrist = ha[0] * (1 - k) + hb[0] * k
        out[side] = wrist + (ha - ha[0]) * (1 - k) + (hb - hb[0]) * k
        pose[POSE_INDEX[f"{side}_wrist"]] = wrist
        pose[POSE_INDEX[f"{side}_elbow"]] = solve_elbow(pose[POSE_INDEX[f"{side}_shoulder"]], wrist, side)
    return out


def _transition(a: dict, b: dict, count: int) -> list[dict]:
    frames = []
    for step in range(1, count + 1):
        k = step / (count + 1)
        frames.append(blend_frames(a, b, k * k * (3 - 2 * k)))
    return frames


def animate(
    gloss: list[str],
    lexicon: Lexicon,
    speed: float = 1.0,
    groups: list[int] | None = None,
    faces: list[str | None] | None = None,
) -> dict:
    """Compose the clips for every gloss token into one timeline.

    Returns ``{"fps", "frames", "timeline"}``. Each timeline entry gives the
    token, how it is signed and which frames it covers, so the UI can
    highlight the word being signed. ``groups`` optionally tags every token
    with a line number, copied into the timeline as ``line``. ``faces``
    optionally gives each token's facial grammar (see ``gloss.non_manual``),
    copied into the timeline as ``face``.
    """
    speed = float(min(max(speed, 0.25), 3.0))
    frames: list[dict] = [REST_FRAME]
    timeline = []
    transition = max(2, round(TRANSITION_FRAMES / speed))
    for index, raw in enumerate(gloss):
        token = normalize_token(raw)
        if not token or not any(ch.isalnum() for ch in token):
            continue
        entry = lexicon.lookup(token, speed)
        if not entry.clip.frames:
            continue
        frames.extend(_transition(frames[-1], entry.clip.frames[0], transition))
        start = len(frames)
        frames.extend(entry.clip.frames)
        item = {
            "token": raw,
            "sign": entry.gloss,
            "kind": entry.kind,
            "start": start,
            "end": len(frames) - 1,
        }
        if groups is not None:
            item["line"] = groups[index]
        if faces is not None and faces[index]:
            item["face"] = faces[index]
        if entry.kind == "fingerspelled":
            item["letters"] = [
                {"letter": label, "start": start + s, "end": start + e} for label, s, e in entry.clip.marks
            ]
        timeline.append(item)
    frames.extend(_transition(frames[-1], REST_FRAME, transition * 2))
    frames.append(REST_FRAME)
    return {
        "fps": FPS,
        "frames": [round_frame(f) for f in frames],
        "timeline": timeline,
    }
