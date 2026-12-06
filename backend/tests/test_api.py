import pytest
from fastapi.testclient import TestClient

from main import app
from silent_stage import speech


def fake_transcribe(path):
    return {
        "text": "Hello. I love you.",
        "language": "en",
        "segments": [
            {"start": 0.0, "end": 1.5, "text": "Hello."},
            {"start": 1.5, "end": 2.0, "text": "I love you."},
        ],
    }


@pytest.fixture
def client():
    with TestClient(app) as c:
        app.state.transcribe = fake_transcribe
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "healthy"


def test_info(client):
    body = client.get("/api/info").json()
    assert body["gloss_engine"] in {"rules", "transformer"}
    assert "HELLO" in body["signs"]["authored"]


def test_gloss(client):
    r = client.post("/api/gloss", json={"text": "Where do you live? I love you."})
    assert r.status_code == 200
    lines = r.json()["lines"]
    assert len(lines) == 2


def test_translate(client):
    r = client.post("/api/translate", json={"text": "Hello!\nI love music", "speed": 1.2})
    body = r.json()
    anim = body["animation"]
    assert anim["fps"] == 30 and len(anim["frames"]) > 30
    assert {t["line"] for t in anim["timeline"]} == {0, 1}


def test_translate_validation(client):
    assert client.post("/api/translate", json={"text": ""}).status_code == 422
    assert client.post("/api/translate", json={"text": "hi", "speed": 9}).status_code == 422


def test_animate(client):
    r = client.post("/api/animate", json={"gloss": ["ME", "LOVE", "YOU"]})
    assert [t["sign"] for t in r.json()["timeline"]] == ["ME", "LOVE", "YOU"]


def test_transcribe_segments_fit_audio(client):
    r = client.post("/api/transcribe", files={"file": ("song.mp3", b"fake-bytes", "audio/mpeg")})
    assert r.status_code == 200
    segs = r.json()["segments"]
    assert segs[0]["gloss"] == ["HELLO"]
    # The short second segment is sped up to fit its 0.5 s window as far as allowed.
    normal = client.post("/api/animate", json={"gloss": segs[1]["gloss"]}).json()
    assert len(segs[1]["animation"]["frames"]) < len(normal["frames"])


def test_transcribe_empty_file(client):
    r = client.post("/api/transcribe", files={"file": ("a.wav", b"", "audio/wav")})
    assert r.status_code == 400


def test_transcribe_whisper_missing(client):
    def unavailable(path):
        raise speech.SpeechUnavailable("Whisper is not installed")

    app.state.transcribe = unavailable
    r = client.post("/api/transcribe", files={"file": ("a.wav", b"x", "audio/wav")})
    assert r.status_code == 503


def test_translate_marks_facial_grammar(client):
    data = client.post("/api/translate", json={"text": "Where is the music?"}).json()
    faces = {item.get("face") for item in data["animation"]["timeline"]}
    assert faces == {"whq"}
    assert data["lines"][0]["faces"]
