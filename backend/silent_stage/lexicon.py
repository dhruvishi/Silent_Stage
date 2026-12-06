"""The sign lexicon: which animation to play for each gloss token.

Lookup order for a token:

1. a sign recorded from real ASL video (``data/signs/<GLOSS>.json``),
   made with ``python -m silent_stage.extract``,
2. a hand-authored sign from ``clips.AUTHORED_SIGNS``,
3. fingerspelling, letter by letter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clips import AUTHORED_SIGNS, FPS, Clip, fingerspell, render

DEFAULT_SIGNS_DIR = Path(__file__).resolve().parent.parent / "data" / "signs"


@dataclass
class Entry:
    gloss: str
    kind: str  # "recorded" | "authored" | "fingerspelled"
    clip: Clip


def _resample(frames: list[dict], src_fps: float) -> list[dict]:
    """Resample recorded frames to the animation frame rate."""
    if not frames or abs(src_fps - FPS) < 0.5:
        return frames
    count = max(1, round(len(frames) * FPS / src_fps))
    picks = np.linspace(0, len(frames) - 1, count).round().astype(int)
    return [frames[i] for i in picks]


def load_recorded(path: Path) -> tuple[str, Clip]:
    data = json.loads(Path(path).read_text())
    gloss = str(data["gloss"]).upper()
    frames = [
        {key: (None if f.get(key) is None else np.asarray(f[key], float)) for key in ("pose", "left", "right")}
        for f in data["frames"]
    ]
    return gloss, Clip(frames=_resample(frames, float(data.get("fps", FPS))))


class Lexicon:
    def __init__(self, signs_dir: Path | str | None = None):
        self.signs_dir = Path(signs_dir) if signs_dir else DEFAULT_SIGNS_DIR
        self.recorded: dict[str, Clip] = {}
        # Songs repeat words a lot: cache rendered signs per (token, speed).
        self._cache: dict[tuple[str, float], Entry] = {}
        if self.signs_dir.is_dir():
            for path in sorted(self.signs_dir.glob("*.json")):
                gloss, clip = load_recorded(path)
                if clip.frames:
                    self.recorded[gloss] = clip

    def vocabulary(self) -> dict[str, list[str]]:
        return {
            "recorded": sorted(self.recorded),
            "authored": sorted(AUTHORED_SIGNS),
            "fingerspelling": [chr(c) for c in range(ord("A"), ord("Z") + 1)],
        }

    def lookup(self, gloss: str, speed: float = 1.0) -> Entry:
        key = (gloss.upper(), round(speed, 2))
        if key not in self._cache:
            if len(self._cache) > 5000:
                self._cache.clear()
            self._cache[key] = self._lookup(*key)
        return self._cache[key]

    def _lookup(self, token: str, speed: float) -> Entry:
        if token in self.recorded:
            clip = self.recorded[token]
            if speed != 1.0:
                clip = Clip(frames=_resample(clip.frames, FPS * speed))
            return Entry(token, "recorded", clip)
        if token in AUTHORED_SIGNS:
            return Entry(token, "authored", render(AUTHORED_SIGNS[token], speed))
        return Entry(token, "fingerspelled", fingerspell(token, speed))
