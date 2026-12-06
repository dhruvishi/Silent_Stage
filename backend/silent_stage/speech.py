"""Stage 1 - speech / lyrics recognition with OpenAI Whisper."""

from __future__ import annotations

import os
import threading
from typing import Any

DEFAULT_MODEL = os.environ.get("SILENT_STAGE_WHISPER_MODEL", "base.en")

_model = None
_model_name = None
_lock = threading.Lock()


class SpeechUnavailable(RuntimeError):
    """Raised when Whisper is not installed or its weights cannot be loaded."""


def load_model(name: str = DEFAULT_MODEL):
    global _model, _model_name
    with _lock:
        if _model is None or _model_name != name:
            try:
                import whisper
            except ImportError as exc:  # pragma: no cover - depends on install
                raise SpeechUnavailable(
                    "Whisper is not installed. Run: pip install -r requirements-ml.txt"
                ) from exc
            try:
                _model = whisper.load_model(name)
            except Exception as exc:  # network errors, bad model names...
                raise SpeechUnavailable(f"Could not load Whisper model '{name}': {exc}") from exc
            _model_name = name
    return _model


def transcribe(path: str, model_name: str = DEFAULT_MODEL) -> dict[str, Any]:
    """Transcribe an audio or video file.

    Returns ``{"text", "language", "segments": [{"start", "end", "text"}]}``,
    with times in seconds, so the avatar can sign each line in time with
    the audio.
    """
    model = load_model(model_name)
    result = model.transcribe(path, fp16=False, condition_on_previous_text=False)
    segments = [
        {"start": round(float(s["start"]), 2), "end": round(float(s["end"]), 2), "text": s["text"].strip()}
        for s in result.get("segments", [])
        if s.get("text", "").strip()
    ]
    return {"text": result.get("text", "").strip(), "language": result.get("language", "en"), "segments": segments}
