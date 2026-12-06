"""Keyframe animation for hand-authored signs and fingerspelling.

A keyframed clip is a list of ``Key`` objects. Each key says where each hand
should be, how long the move there takes and how long to hold it. Rendering
interpolates handshape, wrist position and orientation between keys, then
solves the elbows with inverse kinematics.

All positions and directions are written for the RIGHT hand. The left hand
is authored in the same "right-hand space" and mirrored when rendered.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .handshapes import (
    FORWARD,
    LETTER_ORIENTATION,
    SHAPES,
    Handshape,
    ShapeVector,
    hand_points,
    mirror_points,
)
from .skeleton import POSE_INDEX, REST_POSE, solve_elbow

FPS = 30


@dataclass(frozen=True)
class HandKey:
    shape: ShapeVector
    pos: tuple
    u: tuple
    n: tuple

    @staticmethod
    def of(shape: str | Handshape, pos, u, n) -> "HandKey":
        hs = SHAPES[shape] if isinstance(shape, str) else shape
        return HandKey(ShapeVector.from_shape(hs), tuple(pos), tuple(u), tuple(n))


REST_RIGHT = HandKey.of("RELAX", (-0.64, -1.47, 0.06), (0.0, -1.0, 0.05), (1.0, 0.0, 0.2))
REST_LEFT = REST_RIGHT  # authored in right-hand space, mirrored on render


@dataclass
class Key:
    right: HandKey | None = None  # None keeps the previous value
    left: HandKey | None = None
    move: int = 6
    hold: int = 4
    label: str | None = None


@dataclass
class Clip:
    frames: list = field(default_factory=list)
    # (label, start_frame, end_frame) for e.g. individual letters.
    marks: list = field(default_factory=list)


def _ease(k: float) -> float:
    return k * k * (3 - 2 * k)


def _blend(a: HandKey, b: HandKey, k: float) -> HandKey:
    def mix(x, y):
        return tuple(np.asarray(x) * (1 - k) + np.asarray(y) * k)

    return HandKey(a.shape.lerp(b.shape, k), mix(a.pos, b.pos), mix(a.u, b.u), mix(a.n, b.n))


def frame_from_hands(right: HandKey, left: HandKey) -> dict:
    """Build one body-space frame from the two hand states."""
    pose = REST_POSE.copy()
    right_pts = hand_points(right.shape, right.pos, right.u, right.n)
    left_pts = mirror_points(hand_points(left.shape, left.pos, left.u, left.n))
    for side, pts in (("right", right_pts), ("left", left_pts)):
        shoulder = pose[POSE_INDEX[f"{side}_shoulder"]]
        pose[POSE_INDEX[f"{side}_wrist"]] = pts[0]
        pose[POSE_INDEX[f"{side}_elbow"]] = solve_elbow(shoulder, pts[0], side)
    return {"pose": pose, "left": left_pts, "right": right_pts}


def render(keys: list[Key], speed: float = 1.0) -> Clip:
    """Interpolate a list of keys into frames at ``FPS``."""
    clip = Clip()
    right, left = REST_RIGHT, REST_LEFT
    for i, key in enumerate(keys):
        target_r = key.right or right
        target_l = key.left or left
        start = len(clip.frames)
        move = 0 if i == 0 else max(1, round(key.move / speed))
        for step in range(1, move + 1):
            k = _ease(step / move)
            clip.frames.append(frame_from_hands(_blend(right, target_r, k), _blend(left, target_l, k)))
        right, left = target_r, target_l
        hold = max(1, round(key.hold / speed))
        for _ in range(hold):
            clip.frames.append(frame_from_hands(right, left))
        if key.label:
            clip.marks.append((key.label, start, len(clip.frames) - 1))
    return clip


# --------------------------------------------------------------------------
# Fingerspelling
# --------------------------------------------------------------------------

SPELL_POS = np.array([-0.34, -0.26, 0.4])


def letter_keys(letter: str, pos=SPELL_POS) -> list[Key]:
    """Keys for one fingerspelled letter (J and Z include their motion)."""
    letter = letter.upper()
    u, n = LETTER_ORIENTATION.get(letter, FORWARD)
    base = HandKey.of(letter, pos, u, n)
    if letter == "J":
        path = [(0.0, 0.0, 0.0), (0.0, -0.09, 0.02), (0.05, -0.16, 0.04), (0.11, -0.15, 0.03)]
        turn = [FORWARD, FORWARD, ((0.2, 1.0, 0.0), (0.6, 0.0, 0.6)), ((0.3, 1.0, 0.0), (0.6, 0.0, -0.8))]
        return [
            Key(right=replace(base, pos=tuple(pos + np.array(p)), u=t[0], n=t[1]), move=4, hold=1, label=letter if i == 0 else None)
            for i, (p, t) in enumerate(zip(path, turn))
        ]
    if letter == "Z":
        pointing = ((0.1, 0.55, 1.0), (0.0, -1.0, 0.4))
        path = [(0.1, 0.07, 0.0), (-0.1, 0.07, 0.0), (0.1, -0.09, 0.0), (-0.1, -0.09, 0.0)]
        return [
            Key(right=replace(base, pos=tuple(pos + np.array(p)), u=pointing[0], n=pointing[1]), move=5, hold=1, label=letter if i == 0 else None)
            for i, p in enumerate(path)
        ]
    return [Key(right=base, move=5, hold=5, label=letter)]


def fingerspell(word: str, speed: float = 1.0) -> Clip:
    keys: list[Key] = []
    previous = None
    for letter in word.upper():
        if not letter.isalpha():
            continue
        pos = SPELL_POS.copy()
        if letter == previous:
            # Double letters slide sideways slightly instead of repeating in place.
            pos = pos + np.array([0.06, 0.0, 0.0])
        keys.extend(letter_keys(letter, pos))
        previous = letter
    return render(keys, speed) if keys else Clip()


# --------------------------------------------------------------------------
# Hand-authored word signs (approximations; replace with recorded signs)
# --------------------------------------------------------------------------


def _hand(shape, pos, u, n) -> HandKey:
    return HandKey.of(shape, pos, u, n)


_NO_OPEN = Handshape.make((88, 100, 62), index=(10, 5, 0), middle=(10, 5, 0), thumb=(0.2, 0.2, 0.06), bulge=0.0)
_NO_SHUT = Handshape.make((88, 100, 62), index=(50, 25, 10), middle=(50, 25, 10), thumb=("tip", "index"))


def _authored() -> dict[str, list[Key]]:
    palm_out = (0.0, 0.1, 1.0)
    signs = {
        "HELLO": [
            Key(right=_hand("B", (-0.34, 0.56, 0.24), (0.25, 1.0, 0.15), palm_out), hold=3),
            Key(right=_hand("B", (-0.64, 0.46, 0.52), (0.1, 1.0, 0.25), palm_out), move=10, hold=5),
        ],
        "YOU": [
            Key(right=_hand("1", (-0.25, -0.32, 0.36), (0.05, 0.2, 1.0), (0.0, -1.0, 0.1)), hold=3),
            Key(right=_hand("1", (-0.22, -0.3, 0.55), (0.05, 0.2, 1.0), (0.0, -1.0, 0.1)), move=6, hold=6),
        ],
        "ME": [
            Key(right=_hand("1", (-0.2, -0.42, 0.42), (0.15, 0.15, -1.0), (0.0, -1.0, 0.0)), hold=2),
            Key(right=_hand("1", (-0.18, -0.42, 0.3), (0.15, 0.15, -1.0), (0.0, -1.0, 0.0)), move=4, hold=1),
            Key(right=_hand("1", (-0.2, -0.42, 0.4), (0.15, 0.15, -1.0), (0.0, -1.0, 0.0)), move=4, hold=1),
            Key(right=_hand("1", (-0.18, -0.42, 0.3), (0.15, 0.15, -1.0), (0.0, -1.0, 0.0)), move=4, hold=5),
        ],
        "THANK-YOU": [
            Key(right=_hand("FLAT", (-0.1, 0.24, 0.3), (0.15, 1.0, 0.1), (0.0, 0.0, -1.0)), hold=5),
            Key(right=_hand("FLAT", (-0.26, -0.12, 0.66), (0.1, 0.25, 1.0), (0.0, 1.0, 0.0)), move=12, hold=6),
        ],
        "LOVE": [
            Key(
                right=_hand("S", (0.08, -0.42, 0.22), (0.7, 0.7, 0.0), (0.0, 0.0, -1.0)),
                left=_hand("S", (0.13, -0.5, 0.17), (0.7, 0.7, 0.0), (0.0, 0.0, -1.0)),
                hold=14,
            ),
        ],
        "YES": [Key(right=_hand("S", (-0.3, -0.24, 0.4), (0.0, 1.0, 0.1), (0.0, 0.0, 1.0)), hold=2)]
        + [
            Key(right=_hand("S", (-0.3, -0.24, 0.4), u, n), move=4, hold=1)
            for _ in range(3)
            for u, n in (((0.0, 0.55, 0.85), (0.0, -0.85, 0.55)), ((0.0, 1.0, 0.1), (0.0, 0.0, 1.0)))
        ],
        "NO": [Key(right=_hand(_NO_OPEN, (-0.3, -0.2, 0.4), (0.3, 1.0, 0.3), (0.5, 0.0, 1.0)), hold=2)]
        + [
            Key(right=_hand(shape, (-0.3, -0.2, 0.4), (0.3, 1.0, 0.3), (0.5, 0.0, 1.0)), move=4, hold=2)
            for _ in range(2)
            for shape in (_NO_SHUT, _NO_OPEN)
        ],
    }
    return signs


AUTHORED_SIGNS = _authored()
