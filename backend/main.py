"""Silent Stage API.

Run with::

    uvicorn main:app --reload

Interactive docs: http://localhost:8000/docs
"""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel, Field

from silent_stage import __version__, speech
from silent_stage.animator import animate
from silent_stage.gloss import get_glosser, non_manual, split_sentences
from silent_stage.lexicon import Lexicon

MAX_UPLOAD_MB = int(os.environ.get("SILENT_STAGE_MAX_UPLOAD_MB", "50"))
MAX_TEXT_CHARS = 4000
MAX_SPEED_UP = 2.5


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.lexicon = Lexicon()
    app.state.glosser = get_glosser()
    app.state.transcribe = speech.transcribe
    yield


app = FastAPI(
    title="Silent Stage API",
    version=__version__,
    description="English speech and lyrics → ASL gloss → signing-avatar animation.",
    lifespan=lifespan,
)
# Whole songs produce several MB of frame data; it compresses ~15x.
app.add_middleware(GZipMiddleware, minimum_size=2048)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("SILENT_STAGE_CORS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS, examples=["Tonight we dance. I love you!"])
    speed: float = Field(1.0, ge=0.25, le=3.0)


class GlossIn(BaseModel):
    gloss: list[str] = Field(..., min_length=1, max_length=400, examples=[["HELLO", "ME", "LOVE", "YOU"]])
    speed: float = Field(1.0, ge=0.25, le=3.0)


def _gloss_lines(text: str) -> list[dict]:
    glosser = app.state.glosser
    lines = []
    for line in split_sentences(text):
        tokens = glosser.gloss(line)
        lines.append({"text": line, "gloss": tokens, "faces": non_manual(line, tokens)})
    return lines


@app.get("/")
async def root():
    return {"message": "Welcome to the Silent Stage API", "status": "active", "docs": "/docs"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": __version__}


@app.get("/api/info")
async def info():
    """Which engines are active and which signs the avatar knows."""
    return {
        "version": __version__,
        "gloss_engine": app.state.glosser.name,
        "speech_model": speech.DEFAULT_MODEL,
        "signs": app.state.lexicon.vocabulary(),
    }


@app.post("/api/gloss")
async def gloss(body: TextIn):
    """Stage 2: English text → ASL gloss, line by line."""
    return {"engine": app.state.glosser.name, "lines": _gloss_lines(body.text)}


@app.post("/api/animate")
async def animate_gloss(body: GlossIn):
    """Stage 3: a gloss sequence → avatar animation frames."""
    return animate(body.gloss, app.state.lexicon, body.speed)


@app.post("/api/translate")
async def translate(body: TextIn):
    """Text → gloss → animation in one call (used for typed lyrics)."""
    lines = _gloss_lines(body.text)
    tokens, groups, faces = [], [], []
    for i, line in enumerate(lines):
        tokens.extend(line["gloss"])
        groups.extend([i] * len(line["gloss"]))
        faces.extend(line["faces"])
    animation = animate(tokens, app.state.lexicon, body.speed, groups, faces)
    return {"engine": app.state.glosser.name, "lines": lines, "animation": animation}


def _fit_segment(tokens: list[str], seconds: float, speed: float, faces: list[str | None] | None = None) -> dict:
    """Animate one segment, speeding up (within limits) to fit its duration."""
    anim = animate(tokens, app.state.lexicon, speed, faces=faces)
    duration = len(anim["frames"]) / anim["fps"]
    if seconds > 0 and duration > seconds:
        faster = min(speed * duration / seconds, speed * MAX_SPEED_UP, 3.0)
        if faster > speed * 1.05:
            anim = animate(tokens, app.state.lexicon, faster, faces=faces)
    return anim


@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), speed: float = Form(1.0)):
    """Stage 1 + 2 + 3: audio/video → Whisper transcript → gloss → animation per segment."""
    data = await file.read()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
    speed = min(max(speed, 0.25), 3.0)
    suffix = Path(file.filename or "audio").suffix or ".webm"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        path = tmp.name
    try:
        result = await run_in_threadpool(app.state.transcribe, path)
    except speech.SpeechUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(422, f"Could not transcribe this file: {exc}") from exc
    finally:
        os.unlink(path)

    segments = []
    for seg in result["segments"]:
        tokens = app.state.glosser.gloss(seg["text"])
        faces = non_manual(seg["text"], tokens)
        segments.append(
            {
                **seg,
                "gloss": tokens,
                "animation": _fit_segment(tokens, seg["end"] - seg["start"], speed, faces),
            }
        )
    return {
        "engine": app.state.glosser.name,
        "text": result["text"],
        "language": result["language"],
        "segments": segments,
    }
