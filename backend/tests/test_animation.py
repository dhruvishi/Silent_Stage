import json

import numpy as np
import pytest

from silent_stage.animator import animate, normalize_token
from silent_stage.clips import AUTHORED_SIGNS, fingerspell
from silent_stage.handshapes import SHAPES
from silent_stage.lexicon import Lexicon
from silent_stage.skeleton import FOREARM, POSE_INDEX, UPPER_ARM


@pytest.fixture(scope="module")
def lexicon():
    return Lexicon()


def _check_frame(frame):
    pose = np.asarray(frame["pose"])
    assert pose.shape == (9, 3)
    for side in ("left", "right"):
        hand = np.asarray(frame[side])
        assert hand.shape == (21, 3)
        assert np.isfinite(hand).all()
        # Hand is attached to the arm.
        assert np.allclose(hand[0], pose[POSE_INDEX[f"{side}_wrist"]], atol=1e-2)
        # Arms keep their length (IK keeps bones rigid).
        shoulder, elbow, wrist = (pose[POSE_INDEX[f"{side}_{j}"]] for j in ("shoulder", "elbow", "wrist"))
        assert abs(np.linalg.norm(elbow - shoulder) - UPPER_ARM) < 0.02
        assert abs(np.linalg.norm(wrist - elbow) - FOREARM) < 0.02


def test_every_letter_renders():
    for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        clip = fingerspell(letter)
        assert clip.frames, letter
        assert clip.marks[0][0] == letter
        for frame in clip.frames:
            _check_frame(frame)


def test_letters_are_distinct():
    from silent_stage.handshapes import ShapeVector, local_hand_points

    shapes = {k: local_hand_points(ShapeVector.from_shape(SHAPES[k])) for k in "ABDEFILOSUVWXY"}
    keys = list(shapes)
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            assert np.abs(shapes[a] - shapes[b]).max() > 0.02, (a, b)


def test_animation_timeline(lexicon):
    anim = animate(["HELLO", "X-I", "LOVE", "YOU", "MUSIC"], lexicon, groups=[0, 0, 0, 0, 1])
    kinds = {t["sign"]: t["kind"] for t in anim["timeline"]}
    assert kinds == {"HELLO": "authored", "ME": "authored", "LOVE": "authored", "YOU": "authored", "MUSIC": "fingerspelled"}
    starts = [t["start"] for t in anim["timeline"]]
    assert starts == sorted(starts)
    music = anim["timeline"][-1]
    assert [l["letter"] for l in music["letters"]] == list("MUSIC")
    assert music["line"] == 1
    for frame in anim["frames"]:
        _check_frame(frame)
    json.dumps(anim)  # serialisable


def test_speed_changes_length(lexicon):
    slow = animate(["CONCERT"], lexicon, speed=0.5)
    fast = animate(["CONCERT"], lexicon, speed=2.0)
    assert len(slow["frames"]) > 2 * len(fast["frames"])


def test_authored_signs_render(lexicon):
    for gloss in AUTHORED_SIGNS:
        anim = animate([gloss], lexicon)
        assert anim["timeline"][0]["kind"] == "authored"


def test_normalize_token():
    assert normalize_token("desc-happy") == "HAPPY"
    assert normalize_token("thanks!") == "THANK-YOU"
    assert normalize_token("...") == ""


def test_recorded_signs_take_priority(tmp_path):
    frames = animate(["HELLO"], Lexicon())["frames"][5:15]
    (tmp_path / "HELLO.json").write_text(json.dumps({"gloss": "hello", "fps": 30, "frames": frames}))
    lex = Lexicon(tmp_path)
    assert lex.vocabulary()["recorded"] == ["HELLO"]
    anim = animate(["HELLO"], lex)
    assert anim["timeline"][0]["kind"] == "recorded"
