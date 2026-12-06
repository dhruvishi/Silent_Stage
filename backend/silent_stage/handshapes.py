"""A small forward-kinematics hand model and the ASL handshapes built with it.

Every hand is modelled as a RIGHT hand. Left hands are produced by mirroring
the result in x (see ``mirror_points``), which also swaps the thumb side.

A hand is described by:

* finger joint angles in degrees: ``(mcp, pip, dip, spread)``,
* a target point for the thumb tip, in the hand's local frame,
* an orientation: ``u`` is the direction the fingers point when straight,
  ``n`` is the direction the palm faces. The thumb side is ``t = u x n``.

These handshapes are hand-authored approximations, made so the demo can
fingerspell any word. Signs recorded from real ASL video with
``silent_stage.extract`` are more accurate and take priority over them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Joint offsets from the wrist (local frame: t, u, n) and phalanx lengths.
FINGER_BASES = {
    "index": (0.07, 0.205),
    "middle": (0.02, 0.21),
    "ring": (-0.03, 0.198),
    "pinky": (-0.075, 0.178),
}
FINGER_LENGTHS = {
    "index": (0.10, 0.065, 0.05),
    "middle": (0.11, 0.07, 0.055),
    "ring": (0.10, 0.065, 0.05),
    "pinky": (0.08, 0.05, 0.045),
}
FINGER_ORDER = ["index", "middle", "ring", "pinky"]
LANDMARK_START = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}
THUMB_CMC = np.array([0.055, 0.045, 0.015])

# Finger presets: (mcp, pip, dip) flexion in degrees.
EXT = (0, 0, 0)
FIST = (88, 100, 62)
CURVE = (32, 42, 22)
ROUND = (52, 62, 38)
HOOK = (22, 98, 72)
CLAW = (18, 92, 58)
RELAX = (14, 20, 10)
OVER = (78, 92, 40)  # fingers folded over the thumb (M, N, T)

TOGETHER = {"index": 2, "middle": 0, "ring": -2, "pinky": -4}
SPREAD = {"index": 12, "middle": 2, "ring": -9, "pinky": -20}


@dataclass(frozen=True)
class Handshape:
    """Finger angles plus a thumb-tip target.

    ``thumb`` is either a local point (t, u, n) or one of:
    ``("tip", finger)`` - touch that finger's tip,
    ``("joint", finger, k)`` - touch joint k (0 = knuckle ... 3 = tip),
    ``("offset_tip", finger, (dt, du, dn))`` - a point relative to that tip.
    """

    fingers: dict
    thumb: object
    bulge: float = 0.03

    @staticmethod
    def make(default=FIST, spread=None, thumb=(0.0, 0.27, 0.13), bulge=0.03, **overrides):
        spread = spread or TOGETHER
        fingers = {}
        for name in FINGER_ORDER:
            angles = overrides.get(name, default)
            fingers[name] = (*angles, spread.get(name, 0))
        return Handshape(fingers=fingers, thumb=thumb, bulge=bulge)


def _finger_chain(name: str, mcp: float, pip: float, dip: float, spread: float) -> np.ndarray:
    """Local (t, u, n) coordinates of the 4 landmarks of one finger."""
    bt, bu = FINGER_BASES[name]
    s = np.radians(spread)
    straight = np.array([np.sin(s), np.cos(s), 0.0])
    palm = np.array([0.0, 0.0, 1.0])
    pts = [np.array([bt, bu, 0.0])]
    angle = 0.0
    for length, flex in zip(FINGER_LENGTHS[name], (mcp, pip, dip)):
        angle += np.radians(flex)
        direction = straight * np.cos(angle) + palm * np.sin(angle)
        pts.append(pts[-1] + direction * length)
    return np.array(pts)


@dataclass
class ShapeVector:
    """A handshape resolved to numbers, so two shapes can be blended."""

    values: np.ndarray = field(default_factory=lambda: np.zeros(20))

    @staticmethod
    def from_shape(shape: Handshape) -> "ShapeVector":
        finger_params = []
        chains = {}
        for name in FINGER_ORDER:
            params = shape.fingers[name]
            finger_params.extend(params)
            chains[name] = _finger_chain(name, *params)
        target = shape.thumb
        if isinstance(target, tuple) and target and isinstance(target[0], str):
            kind = target[0]
            if kind == "tip":
                point = chains[target[1]][3] + np.array([0.0, -0.012, 0.012])
            elif kind == "joint":
                point = chains[target[1]][target[2]] + np.array([0.0, 0.0, 0.015])
            elif kind == "offset_tip":
                point = chains[target[1]][3] + np.array(target[2])
            else:
                raise ValueError(f"unknown thumb target {target!r}")
        else:
            point = np.array(target, float)
        return ShapeVector(np.array([*finger_params, *point, shape.bulge], float))

    def lerp(self, other: "ShapeVector", k: float) -> "ShapeVector":
        return ShapeVector(self.values * (1 - k) + other.values * k)


def local_hand_points(vec: ShapeVector) -> np.ndarray:
    """21 landmarks in the hand's local (t, u, n) frame."""
    pts = np.zeros((21, 3))
    v = vec.values
    for i, name in enumerate(FINGER_ORDER):
        mcp, pip, dip, spread = v[i * 4 : i * 4 + 4]
        start = LANDMARK_START[name]
        pts[start : start + 4] = _finger_chain(name, mcp, pip, dip, spread)
    tip = v[16:19]
    bulge = v[19]
    span = tip - THUMB_CMC
    out = np.array([0.03, 0.0, 0.0])
    pts[1] = THUMB_CMC
    pts[2] = THUMB_CMC + span * 0.42 + np.array([0.0, 0.0, bulge]) + out
    pts[3] = THUMB_CMC + span * 0.74 + np.array([0.0, 0.0, bulge * 0.6]) + out * 0.5
    pts[4] = tip
    return pts


def basis(u, n) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal (t, u, n) frame from a finger direction and a palm hint."""
    u = np.asarray(u, float)
    u = u / np.linalg.norm(u)
    n = np.asarray(n, float)
    n = n - u * float(np.dot(n, u))
    norm = float(np.linalg.norm(n))
    if norm < 1e-6:
        n = np.array([0.0, 0.0, 1.0]) - u * u[2]
        norm = float(np.linalg.norm(n)) or 1.0
    n = n / norm
    t = np.cross(u, n)
    return t, u, n


def hand_points(vec: ShapeVector, wrist, u, n) -> np.ndarray:
    """21 landmarks of a RIGHT hand placed in body space."""
    t, u, n = basis(u, n)
    local = local_hand_points(vec)
    return np.asarray(wrist, float) + local[:, :1] * t + local[:, 1:2] * u + local[:, 2:3] * n


def mirror_points(points: np.ndarray) -> np.ndarray:
    mirrored = np.array(points, float, copy=True)
    mirrored[..., 0] *= -1
    return mirrored


# --------------------------------------------------------------------------
# Handshape library
# --------------------------------------------------------------------------

HOLD = (0.0, 0.27, 0.13)  # thumb resting over curled fingers

SHAPES: dict[str, Handshape] = {
    "A": Handshape.make(FIST, thumb=(0.115, 0.25, 0.075), bulge=0.0),
    "B": Handshape.make(EXT, thumb=(-0.01, 0.17, 0.05), bulge=0.02),
    "C": Handshape.make(CURVE, thumb=("offset_tip", "index", (0.02, -0.17, 0.0)), bulge=0.05),
    "D": Handshape.make((50, 70, 40), index=EXT, thumb=("tip", "middle")),
    "E": Handshape.make((25, 100, 75), thumb=(-0.02, 0.2, 0.065), bulge=0.04),
    "F": Handshape.make(EXT, spread=SPREAD, index=ROUND, thumb=("tip", "index")),
    "G": Handshape.make(FIST, index=EXT, thumb=(0.1, 0.33, 0.035), bulge=0.0),
    "H": Handshape.make(FIST, index=EXT, middle=EXT, thumb=HOLD),
    "I": Handshape.make(FIST, pinky=EXT, thumb=HOLD),
    "K": Handshape.make(
        FIST,
        spread={"index": 6, "middle": -2},
        index=EXT,
        middle=(48, 0, 0),
        thumb=("joint", "middle", 1),
    ),
    "L": Handshape.make(FIST, index=EXT, thumb=(0.3, 0.17, 0.0), bulge=0.0),
    "M": Handshape.make(OVER, pinky=FIST, thumb=(-0.075, 0.25, 0.07)),
    "N": Handshape.make(FIST, index=OVER, middle=OVER, thumb=(-0.03, 0.25, 0.07)),
    "O": Handshape.make(ROUND, thumb=("tip", "index"), bulge=0.05),
    "R": Handshape.make(FIST, spread={"index": -7, "middle": 9}, index=EXT, middle=EXT, thumb=HOLD),
    "S": Handshape.make(FIST, thumb=(-0.01, 0.22, 0.135), bulge=0.04),
    "T": Handshape.make(FIST, index=(75, 90, 40), thumb=(0.045, 0.27, 0.1)),
    "U": Handshape.make(FIST, index=EXT, middle=EXT, thumb=HOLD),
    "V": Handshape.make(FIST, spread={"index": 11, "middle": -9}, index=EXT, middle=EXT, thumb=HOLD),
    "W": Handshape.make(EXT, spread=SPREAD, pinky=FIST, thumb=("tip", "pinky")),
    "X": Handshape.make(FIST, index=CLAW, thumb=HOLD),
    "Y": Handshape.make(FIST, spread={"pinky": -16}, pinky=EXT, thumb=(0.3, 0.17, 0.0), bulge=0.0),
    "1": Handshape.make(FIST, index=EXT, thumb=HOLD),
    "5": Handshape.make(EXT, spread=SPREAD, thumb=(0.3, 0.17, 0.0), bulge=0.0),
    "FLAT": Handshape.make(EXT, thumb=(0.1, 0.24, 0.02), bulge=0.0),
    "RELAX": Handshape.make(RELAX, spread={"index": 4, "ring": -3, "pinky": -6}, thumb=(0.1, 0.22, 0.06)),
}
SHAPES["J"] = SHAPES["I"]
SHAPES["P"] = SHAPES["K"]
SHAPES["Q"] = SHAPES["G"]
SHAPES["Z"] = SHAPES["1"]

# Orientations as (finger direction u, palm direction n) for a right hand.
FORWARD = ((0.0, 1.0, 0.05), (0.0, 0.0, 1.0))  # fingers up, palm to viewer
SIDEWAYS = ((1.0, 0.05, 0.15), (0.0, -0.2, -1.0))  # G, H: point across body
DOWN = ((0.25, -0.8, 0.55), (0.0, -0.4, -1.0))  # P, Q
CUPPED = ((0.15, 1.0, 0.1), (1.0, 0.0, 0.55))  # C, O: palm to the side

LETTER_ORIENTATION = {"G": SIDEWAYS, "H": SIDEWAYS, "P": DOWN, "Q": DOWN, "C": CUPPED, "O": CUPPED}
