"""The bundled avatar must contain every bone the frontend retargeter drives."""

import json
import struct
from pathlib import Path

import pytest

GLB = Path(__file__).resolve().parents[2] / "frontend" / "public" / "avatars" / "aria.glb"


@pytest.fixture(scope="module")
def gltf():
    if not GLB.exists():
        pytest.skip("avatar not built (python tools/avatar/build_avatar.py)")
    data = GLB.read_bytes()
    magic, version, _ = struct.unpack("<III", data[:12])
    assert magic == 0x46546C67 and version == 2
    length, kind = struct.unpack("<II", data[12:20])
    assert kind == 0x4E4F534A
    return json.loads(data[20 : 20 + length])


def test_skeleton_has_retarget_bones(gltf):
    names = {n["name"] for n in gltf["nodes"]}
    required = {"spine03", "neck01", "head"}
    for s in ("L", "R"):
        required |= {f"upperarm01.{s}", f"lowerarm01.{s}", f"wrist.{s}"}
        required |= {f"finger{f}-{k}.{s}" for f in range(1, 6) for k in range(1, 4)}
    assert required <= names


def test_bones_store_tails_and_skin_is_complete(gltf):
    skin = gltf["skins"][0]
    assert len(skin["joints"]) == 163
    for j in skin["joints"]:
        assert len(gltf["nodes"][j]["extras"]["tail"]) == 3
    prims = [p for mesh in gltf["meshes"] for p in mesh["primitives"]]
    materials = {gltf["materials"][p["material"]]["name"] for p in prims}
    assert {"Face", "Skin", "Outfit", "Hair", "HairStrands", "Lashes", "Eyes", "Teeth"} <= materials
    for p in prims:
        assert {"POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"} <= set(p["attributes"])
    for node in gltf["nodes"]:
        if "mesh" in node:
            assert node.get("skin") == 0


# The frontend's facial animation drives these morph targets by name.
EXPRESSIONS = {"blink", "squint", "eyesWide", "browsUp", "browsInnerUp", "browsDown",
               "mouthOpen", "smile", "pucker", "wide", "press"}


def test_face_has_expression_targets(gltf):
    face_mesh = gltf["meshes"][0]
    assert set(face_mesh["extras"]["targetNames"]) == EXPRESSIONS
    for p in face_mesh["primitives"]:
        assert len(p["targets"]) == len(EXPRESSIONS)


def test_eyes_follow_eye_bones(gltf):
    names = [n["name"] for n in gltf["nodes"]]
    assert {"eye.L", "eye.R", "jaw"} <= set(names)


def test_asset_credits_cc0_source(gltf):
    assert "CC0" in gltf["asset"]["copyright"]
