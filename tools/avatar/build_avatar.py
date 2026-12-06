"""Build Silent Stage's realistic signing avatar from CC0 MakeHuman assets.

The avatar ("Aria") is an ORIGINAL character, not a likeness of any real
person. It's made from the MakeHuman base mesh, shape targets, skeleton and
skin weights, which the MakeHuman team released as CC0 (public domain) in 2020.

What this script does:

1. downloads the assets it needs (pinned to one MakeHuman commit) into a cache,
2. sculpts the body with MakeHuman's macro targets (gender, age, ethnicity mix,
   proportions),
3. computes the 163-bone skeleton, including every finger joint, from MakeHuman's
   joint vertex groups,
4. fits the high-poly eyes, builds a fitted outfit and an updo hairstyle, and
   paints lips, eyebrows, lash lines and the hairline into vertex colours,
5. writes one skinned glTF binary: ``frontend/public/avatars/aria.glb``.

Usage (only numpy and Pillow are needed)::

    python tools/avatar/build_avatar.py

Every bone node stores its tail position in ``extras.tail``, so the frontend
knows each bone's rest direction when retargeting MediaPipe landmarks.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import hair
import textures

COMMIT = "a8bc2d54ff0ac92e78ff71431b1023eda42bf482"
BASE_URL = f"https://raw.githubusercontent.com/makehumancommunity/makehuman/{COMMIT}/makehuman/data/"
HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
ROOT = HERE.parents[1]
DEFAULT_OUT = ROOT / "frontend" / "public" / "avatars" / "aria.glb"

# Character recipe: (target file, weight). MakeHuman macro targets.
RECIPE = [
    ("targets/macrodetails/universal-female-young-averagemuscle-averageweight.target", 1.0),
    ("targets/macrodetails/african-female-young.target", 0.35),
    ("targets/macrodetails/asian-female-young.target", 0.3),
    ("targets/macrodetails/caucasian-female-young.target", 0.35),
    ("targets/macrodetails/proportions/female-young-averagemuscle-averageweight-idealproportions.target", 0.6),
    # Face: softer oval, narrower chin, fuller lips, higher cheekbones.
    ("targets/head/head-oval.target", 0.45),
    ("targets/chin/chin-width-decr.target", 0.35),
    ("targets/mouth/mouth-upperlip-volume-incr.target", 0.35),
    ("targets/mouth/mouth-lowerlip-volume-incr.target", 0.3),
    ("targets/cheek/l-cheek-bones-incr.target", 0.25),
    ("targets/cheek/r-cheek-bones-incr.target", 0.25),
]
SCALE = 0.1  # MakeHuman units are decimetres; glTF uses metres.



def srgb(hex_color: str) -> tuple[float, float, float]:
    """sRGB hex -> linear RGB (glTF colour factors are linear)."""
    c = np.array([int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(x) for x in lin)


SKIN = srgb("#b98468")
OUTFIT = srgb("#1b1f2a")
HAIR = srgb("#2e1f17")
LIPS = srgb("#9a5a55")
BROWS = srgb("#3a2a22")


# ----------------------------------------------------------------- assets ---


def fetch(rel: str) -> Path:
    path = CACHE / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {rel}")
        with urllib.request.urlopen(BASE_URL + rel, timeout=120) as resp:
            path.write_bytes(resp.read())
    return path


def load_obj(path: Path):
    verts, uvs, faces = [], [], []
    group = None
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            uvs.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("g "):
            group = line.split()[1]
        elif line.startswith("f "):
            corners = []
            for tok in line.split()[1:]:
                parts = tok.split("/")
                corners.append((int(parts[0]) - 1, int(parts[1]) - 1 if len(parts) > 1 and parts[1] else 0))
            faces.append((group, corners))
    return np.array(verts, float), np.array(uvs or [[0, 0]], float), faces


def apply_target(coords: np.ndarray, path: Path, weight: float) -> None:
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        idx, dx, dy, dz = line.split()
        coords[int(idx)] += weight * np.array([float(dx), float(dy), float(dz)])


def fit_proxy(mhclo: Path, coords: np.ndarray) -> np.ndarray:
    """Place a MakeHuman proxy (.mhclo) on the deformed base mesh."""
    scales = {}
    rows = []
    in_verts = False
    for line in mhclo.read_text().splitlines():
        parts = line.split()
        if not parts or line.startswith("#"):
            continue
        if parts[0] in ("x_scale", "y_scale", "z_scale"):
            axis = "xyz".index(parts[0][0])
            v1, v2, den = int(parts[1]), int(parts[2]), float(parts[3])
            scales[axis] = abs(coords[v1, axis] - coords[v2, axis]) / den
        elif parts[0] == "verts":
            in_verts = True
        elif in_verts:
            if not parts[0].lstrip("-").isdigit():
                in_verts = False
                continue
            rows.append(parts)
    scale = np.array([scales.get(0, 1.0), scales.get(1, 1.0), scales.get(2, 1.0)])
    out = []
    for parts in rows:
        if len(parts) == 1:
            out.append(coords[int(parts[0])])
        else:
            r = [int(x) for x in parts[:3]]
            w = np.array([float(x) for x in parts[3:6]])
            off = np.array([float(x) for x in parts[6:9]])
            out.append(w[0] * coords[r[0]] + w[1] * coords[r[1]] + w[2] * coords[r[2]] + off * scale)
    return np.array(out)


# --------------------------------------------------------------- geometry ---


class Part:
    """One mesh primitive with per-corner UVs flattened into glTF vertices."""

    def __init__(self, name, positions, uvs, tris, base_index, normals_from=None):
        self.name = name
        self.positions = positions
        self.uvs = uvs
        self.tris = tris
        self.base_index = base_index  # vertex -> index used for weights
        self.colors = None
        self.normals = normals_from
        self.joints = None  # optional per-vertex skinning override
        self.weights = None


def build_part(name, faces, coords, uvs, flip_v=True) -> Part:
    key_to_new = {}
    positions, out_uvs, base_index, tris = [], [], [], []
    for _, corners in faces:
        ids = []
        for vi, ti in corners:
            key = (vi, ti)
            if key not in key_to_new:
                key_to_new[key] = len(positions)
                positions.append(coords[vi])
                u, v = uvs[ti]
                out_uvs.append([u, 1 - v if flip_v else v])
                base_index.append(vi)
            ids.append(key_to_new[key])
        for k in range(1, len(ids) - 1):
            tris.append([ids[0], ids[k], ids[k + 1]])
    return Part(name, np.array(positions), np.array(out_uvs), np.array(tris), np.array(base_index))


def vertex_normals(part: Part, smooth_by_base=True) -> np.ndarray:
    p = part.positions
    t = part.tris
    fn = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    keys = part.base_index if smooth_by_base else np.arange(len(p))
    acc = np.zeros((keys.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, keys[t[:, k]], fn)
    n = acc[keys]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def nearest_distance(points: np.ndarray, cloud: np.ndarray, chunk: int = 2048) -> np.ndarray:
    out = np.empty(len(points))
    for i in range(0, len(points), chunk):
        d = ((points[i : i + chunk, None, :] - cloud[None, :, :]) ** 2).sum(-1)
        out[i : i + chunk] = np.sqrt(d.min(1))
    return out


def uv_sphere(center, radii, rings=18, segments=28):
    pos, uv, tris = [], [], []
    for r in range(rings + 1):
        th = np.pi * r / rings
        for s in range(segments + 1):
            ph = 2 * np.pi * s / segments
            pos.append(center + radii * np.array([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)]))
            uv.append([s / segments, r / rings])
    for r in range(rings):
        for s in range(segments):
            a = r * (segments + 1) + s
            b = a + segments + 1
            tris += [[a, b, a + 1], [a + 1, b, b + 1]]
    return np.array(pos), np.array(uv), np.array(tris)


# ------------------------------------------------------------------ glTF ---


class GltfWriter:
    def __init__(self):
        self.buffer = bytearray()
        self.extensions: set[str] = set()
        self.doc = {
            "asset": {"version": "2.0", "generator": "Silent Stage build_avatar.py",
                      "copyright": "Built from CC0 MakeHuman assets (makehumancommunity.org)"},
            "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "materials": [],
            "accessors": [], "bufferViews": [], "buffers": [], "skins": [], "images": [], "textures": [],
            "samplers": [{"magFilter": 9729, "minFilter": 9987}],
        }

    def _view(self, data: bytes, target=None) -> int:
        while len(self.buffer) % 4:
            self.buffer.append(0)
        view = {"buffer": 0, "byteOffset": len(self.buffer), "byteLength": len(data)}
        if target:
            view["target"] = target
        self.buffer.extend(data)
        self.doc["bufferViews"].append(view)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, array: np.ndarray, kind: str, ctype: int, target=None, minmax=False, normalized=False) -> int:
        dtype = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[ctype]
        if normalized and ctype in (5121, 5123):
            scale = 255 if ctype == 5121 else 65535
            array = np.round(np.clip(array, 0, 1) * scale)
        arr = np.ascontiguousarray(array, dtype=dtype)
        if kind == "VEC3" and ctype == 5121:
            raise ValueError("pad VEC3 byte attributes to VEC4 for 4-byte alignment")
        acc = {"bufferView": self._view(arr.tobytes(), target), "componentType": ctype,
               "count": int(arr.shape[0]), "type": kind}
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = arr.min(0).tolist() if arr.ndim > 1 else [float(arr.min())]
            acc["max"] = arr.max(0).tolist() if arr.ndim > 1 else [float(arr.max())]
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def sparse_vec3(self, dense: np.ndarray) -> int:
        """A morph-target accessor storing only the vertices that move."""
        moving = np.where(np.abs(dense).max(1) > 1e-7)[0]
        if len(moving) == 0:
            moving = np.array([0])
        idx = np.ascontiguousarray(moving, dtype=np.uint32)
        vals = np.ascontiguousarray(dense[moving], dtype=np.float32)
        acc = {"componentType": 5126, "count": int(len(dense)), "type": "VEC3",
               "min": dense.min(0).astype(np.float32).tolist(), "max": dense.max(0).astype(np.float32).tolist(),
               "sparse": {"count": int(len(moving)),
                          "indices": {"bufferView": self._view(idx.tobytes()), "componentType": 5125},
                          "values": {"bufferView": self._view(vals.tobytes())}}}
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def tex_info(self, index: int, uv_scale=None, **extra) -> dict:
        info = {"index": index, **extra}
        if uv_scale is not None:
            info["extensions"] = {"KHR_texture_transform": {"scale": [float(uv_scale[0]), float(uv_scale[1])]}}
            self.extensions.add("KHR_texture_transform")
        return info

    def material(self, name, color, roughness, *, texture=None, double_sided=False, alpha=None, cutoff=None,
                 normal=None, roughness_tex=None, extensions=None) -> int:
        pbr = {"baseColorFactor": [*color, 1.0], "metallicFactor": 0.0, "roughnessFactor": roughness}
        if texture is not None:
            pbr["baseColorTexture"] = self.tex_info(texture)
        if roughness_tex is not None:
            pbr["metallicRoughnessTexture"] = self.tex_info(roughness_tex)
        mat = {"name": name, "pbrMetallicRoughness": pbr, "doubleSided": double_sided}
        if normal is not None:
            tex, scale, uv_scale = normal
            mat["normalTexture"] = self.tex_info(tex, uv_scale, scale=scale)
        if alpha:
            mat["alphaMode"] = alpha
        if cutoff is not None:
            mat["alphaCutoff"] = cutoff
        if extensions:
            mat["extensions"] = extensions
            self.extensions.update(extensions)
        self.doc["materials"].append(mat)
        return len(self.doc["materials"]) - 1

    def texture(self, data: bytes, mime: str = "image/png") -> int:
        self.doc["images"].append({"bufferView": self._view(data), "mimeType": mime})
        self.doc["textures"].append({"source": len(self.doc["images"]) - 1, "sampler": 0})
        return len(self.doc["textures"]) - 1

    def save(self, path: Path) -> None:
        self.doc["buffers"] = [{"byteLength": len(self.buffer)}]
        if self.extensions:
            self.doc["extensionsUsed"] = sorted(self.extensions)
        for key in ("images", "textures", "skins"):
            if not self.doc[key]:
                del self.doc[key]
        js = json.dumps(self.doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        binary = bytes(self.buffer) + b"\0" * (-len(self.buffer) % 4)
        total = 12 + 8 + len(js) + 8 + len(binary)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<III", 0x46546C67, 2, total))
            fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
            fh.write(struct.pack("<II", len(binary), 0x004E4942) + binary)


# ------------------------------------------------------------- the face ---


def warm_iris(data: bytes) -> bytes:
    """MakeHuman's brown iris reads reddish under our lights: shift it to a deep brown."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    hsv = np.asarray(img.convert("HSV")).astype(float)
    iris = hsv[..., 1] > 60
    # Sclera: slightly warmer and darker than pure white.
    hsv[..., 2] = np.where(~iris, hsv[..., 2] * 0.86, hsv[..., 2])
    hsv[..., 1] = np.where(~iris, np.maximum(hsv[..., 1], 14), hsv[..., 1])
    hsv[..., 0] = np.where(~iris, 18, hsv[..., 0])
    hsv[..., 0] = np.where(iris, np.clip(hsv[..., 0] + 9, 0, 255), hsv[..., 0])
    hsv[..., 1] = np.where(iris, hsv[..., 1] * 0.85, hsv[..., 1])
    hsv[..., 2] = np.where(iris, np.clip(hsv[..., 2] * 1.05, 0, 255), hsv[..., 2])
    out = Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB")
    buf = io.BytesIO()
    out.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


class FaceMap:
    """Spherical UV layout around the head, so the face gets a dedicated,
    high-resolution texture (the body's UV atlas gives the face very few texels).

    Where two surfaces project to the same texels (the inside of the mouth
    behind the lips, the scalp behind an ear) the outermost one wins.
    """

    W, H = 2048, 1024

    def __init__(self, positions: np.ndarray):
        self.zc = float(positions[:, 2].mean())
        self.y0 = float(positions[:, 1].min())
        self.y1 = float(positions[:, 1].max())
        self.yc = self.y1 - 0.11  # about eye level
        self.radius = float(np.median(self.depth(positions)))

    def depth(self, p: np.ndarray) -> np.ndarray:
        return np.linalg.norm(p - [0.0, getattr(self, "yc", 0.0), self.zc], axis=1)

    def uv(self, p: np.ndarray) -> np.ndarray:
        q = p - [0.0, self.yc, self.zc]
        u = 0.5 + np.arctan2(q[:, 0], q[:, 2]) / (2 * np.pi)
        elev = np.arctan2(q[:, 1], np.hypot(q[:, 0], q[:, 2]))
        v = 0.5 - elev / np.pi
        return np.column_stack([u, v])

    def px(self, p: np.ndarray) -> np.ndarray:
        uv = self.uv(np.atleast_2d(p))
        return np.column_stack([uv[:, 0] * self.W, uv[:, 1] * self.H])


def unwrap_seam(part: "Part", uv: np.ndarray) -> None:
    """Give ``part`` per-vertex ``uv``; duplicate vertices of triangles that
    straddle the u=0/1 seam at the back of the head (u runs past 1 there)."""
    tris = part.tris.copy()
    span = uv[tris].max(1)[:, 0] - uv[tris].min(1)[:, 0]
    extra = {}
    new_uv = list(uv)
    for t in np.where(span > 0.5)[0]:
        for k in range(3):
            v = tris[t, k]
            if uv[v, 0] < 0.5:
                if v not in extra:
                    extra[v] = len(new_uv)
                    new_uv.append(uv[v] + [1.0, 0.0])
                tris[t, k] = extra[v]
    dup = np.array(list(extra.keys()), int)
    if len(dup):
        part.positions = np.vstack([part.positions, part.positions[dup]])
        part.base_index = np.concatenate([part.base_index, part.base_index[dup]])
        if part.normals is not None:
            part.normals = np.vstack([part.normals, part.normals[dup]])
    part.uvs = np.array(new_uv)
    part.tris = tris


def bake_face(fm: FaceMap, part, normals, hairline, landmarks):
    """Paint the face texture: skin tone variation, brows, lips, lash lines and
    the hairline, evaluated in 3D at every texel. Returns (albedo JPEG, roughness PNG)."""
    attrs = np.column_stack([part.positions, normals, hairline])
    img, mask = textures.rasterize(part.uvs, part.tris, attrs, fm.W, fm.H, depth=fm.depth(part.positions))
    sel = mask.reshape(-1)
    flat = img.reshape(-1, attrs.shape[1])[sel]
    P, N = flat[:, :3], flat[:, 3:6]
    n = len(P)
    color = np.tile(np.array(SKIN), (n, 1))
    rough = np.full(n, 0.5)
    front = N[:, 2] > 0.15

    def blend(weight, target):
        w = np.clip(weight, 0, 1)[:, None]
        color[:] = color * (1 - w) + np.asarray(target) * w

    def gauss(center, radii):
        d = (P - center) / radii
        return np.exp(-0.5 * (d ** 2).sum(1))

    # Skin tone: low-frequency mottling plus warmer cheeks, nose and ears.
    color *= (1 + 0.045 * textures.fbm(P, 0.03, 3, 1))[:, None]
    color *= (1 + 0.02 * textures.fbm(P, 0.006, 2, 2))[:, None]
    warm = srgb("#b46a58")
    eyes = landmarks["eyes"]
    for c in eyes:
        blend(0.28 * gauss(c + [0.012 * np.sign(c[0]), -0.036, 0.0], [0.02, 0.016, 0.03]) * front, warm)
        # Slightly darker, cooler skin under and around the eyes.
        color *= 1 - (0.09 * gauss(c + [0.0, -0.011, 0.0], [0.014, 0.006, 0.02]))[:, None] * np.array([1.0, 1.15, 1.0])
        color *= 1 - (0.10 * gauss(c + [0.0, 0.007, 0.0], [0.014, 0.004, 0.02]))[:, None]
    nose = landmarks["nose"]
    blend(0.2 * gauss(nose, [0.012, 0.012, 0.03]), warm)
    blend(0.18 * (np.abs(P[:, 0]) > 0.062) * (P[:, 2] < fm.zc + 0.02), warm)  # ears

    # Lips: a vermilion shape with a cupid's bow around the mouth line.
    y0, zc, w = landmarks["mouth_y"], landmarks["mouth_z"], landmarks["mouth_w"]
    x = P[:, 0] / w
    inside = np.clip(1 - x ** 2, 0, 1)
    upper = y0 + 0.0092 * inside ** 0.55 * (1 - 0.22 * np.exp(-((P[:, 0] / 0.0035) ** 2))) * (1 + 0.12 * np.exp(-(((np.abs(P[:, 0]) - 0.0065) / 0.004) ** 2)))
    lower = y0 - 0.0108 * inside ** 0.65
    edge = 0.0007
    lip = np.clip((upper - P[:, 1]) / edge, 0, 1) * np.clip((P[:, 1] - lower) / edge, 0, 1)
    lip *= (P[:, 2] > zc - 0.035) & (N[:, 2] > -0.2) & (np.abs(x) < 1)
    lip_color = np.array(LIPS) * (1 + 0.06 * textures.fbm(P, 0.002, 2, 4))[:, None]
    blend(lip * 0.92, lip_color)
    line = np.exp(-(((P[:, 1] - y0) / 0.0008) ** 2)) * (np.abs(x) < 1.05) * (P[:, 2] > zc - 0.012)
    color *= (1 - 0.45 * line * front)[:, None]
    rough = rough * (1 - lip) + 0.4 * lip

    # T-zone is a little shinier; mottled roughness everywhere.
    tzone = gauss(np.array([0.0, eyes[0][1] + 0.01, P[:, 2].max()]), [0.012, 0.04, 0.06]) + gauss(nose, [0.01, 0.025, 0.05])
    rough = rough + 0.04 - 0.05 * np.clip(tzone, 0, 1) + 0.05 * textures.fbm(P, 0.01, 2, 5)

    # Eyebrows: ~600 individual hairs per brow, rendered as a distance field
    # over the baked texel positions (only outer skin owns these texels).
    rng = np.random.default_rng(21)
    for c in eyes:
        side = np.sign(c[0])
        segs = []
        for _ in range(600):
            s = rng.uniform(-1, 1)  # -1 inner end, +1 outer end
            along = c[0] + side * (-0.004 + 0.0245 * (s + 1) / 2 + 0.004 * s)
            arch = c[1] + 0.017 + 0.0035 * np.cos(np.clip((s - 0.25) * 1.5, -1.6, 1.6)) - 0.0025 * max(s - 0.55, 0) / 0.45
            thick = 0.0042 * (1 - 0.72 * ((s + 1) / 2) ** 1.4)
            root = np.array([along, arch + rng.normal(0, 0.45) * thick - 0.25 * thick])
            angle = np.radians(np.interp(s, [-1, -0.55, 0.2, 1], [65, 32, 12, -10]) + rng.normal(0, 7))
            length = rng.uniform(0.0035, 0.006) * (1 - 0.4 * (s + 1) / 2)
            d = np.array([side * np.cos(angle), np.sin(angle)])
            mid = root + d * length * 0.5 + [0, 0.0003]
            tip = root + d * length
            segs += [(root, mid), (mid, tip)]
        a = np.array([g[0] for g in segs])
        b = np.array([g[1] for g in segs])
        box = (np.abs(P[:, 0] - c[0]) < 0.04) & (P[:, 1] > c[1] + 0.004) & (P[:, 1] < c[1] + 0.034) & (N[:, 2] > 0.2)
        ids = np.where(box)[0]
        cov = np.zeros(len(ids))
        q = P[ids, :2]
        ab = b - a
        L2 = np.maximum((ab ** 2).sum(1), 1e-12)
        for k in range(0, len(segs), 64):
            rel = q[:, None, :] - a[None, k : k + 64]
            t = np.clip((rel * ab[None, k : k + 64]).sum(-1) / L2[None, k : k + 64], 0, 1)
            dist = np.linalg.norm(rel - t[..., None] * ab[None, k : k + 64], axis=-1)
            cov = np.maximum(cov, np.clip(1 - (dist - 0.00006) / 0.00016, 0, 1).max(1))
        cov = np.clip(cov, 0, 1) * 0.88
        color[ids] = color[ids] * (1 - cov[:, None]) + np.array(BROWS) * cov[:, None]
        rough[ids] = np.maximum(rough[ids], 0.7 * cov)

    albedo = np.zeros((fm.H * fm.W, 3))
    albedo[sel] = color
    roughness = np.zeros(fm.H * fm.W)
    roughness[sel] = rough
    albedo = albedo.reshape(fm.H, fm.W, 3)
    roughness = roughness.reshape(fm.H, fm.W)

    # Hair-stroke layers drawn in texel space: eyebrows, lash lines, hairline.
    def surface_z(xy):
        """Depth of the OUTER skin surface at (x, y): the face also has inner
        surfaces (eye sockets, mouth) behind the same x, y."""
        d2 = ((part.positions[None, :, :2] - xy[:, None, :]) ** 2).sum(-1)
        z = np.where((d2 < 0.003 ** 2) & (normals[None, :, 2] > 0.2), part.positions[None, :, 2], -np.inf)
        best = z.max(1)
        return np.where(np.isfinite(best), best, part.positions[np.argmin(d2, 1), 2])

    lash_strokes = []
    for rim, weight in ((landmarks["upper_rims"], 2.8), (landmarks["lower_rims"], 1.1)):
        for curve in rim:
            lash_strokes.append((fm.px(curve), weight))
    lashes = textures.draw_strokes((fm.W, fm.H), lash_strokes, blur=0.6)
    albedo *= 1 - 0.75 * lashes[..., None]

    hair_col = np.array(HAIR)
    hl_img = img[..., 6].copy()
    # An irregular, slightly broken-up hairline rather than a ruled edge.
    hl_flat = hl_img.reshape(-1)
    hl_flat[sel] += 0.0018 * textures.fbm(P, 0.006, 3, 8) + 0.0008 * textures.fbm(P, 0.0015, 2, 9)
    # Density fades in over about 1.2 cm: skin, then a shadow of fine hairs,
    # then full coverage. No hard edge.
    t = np.clip((hl_img + 0.0025) / 0.011, 0, 1)
    cover = (t * t * (3 - 2 * t)) ** 1.6 * mask
    albedo = albedo * (1 - 0.9 * cover[..., None]) + hair_col * 0.9 * cover[..., None]
    roughness = np.maximum(roughness, 0.85 * cover)
    fine = []
    for p, d in landmarks["hairline_hairs"]:
        k = np.linspace(0, 1, 5)[:, None]
        bend = np.cross(d, [0.0, 0.0, 1.0]) * rng.normal(0, 0.15)
        pts = p + d * k + bend * k**2
        fine.append((fm.px(pts), rng.uniform(0.45, 0.9)))
    baby = textures.draw_strokes((fm.W, fm.H), fine, blur=0.25)
    albedo = albedo * (1 - 0.45 * baby[..., None]) + hair_col * 0.45 * baby[..., None]

    albedo = textures.dilate(albedo, mask, 10)
    roughness = textures.dilate(roughness[..., None], mask, 10)[..., 0]
    srgb_img = linear_to_srgb(albedo)
    orm = np.stack([np.ones_like(roughness), np.clip(roughness, 0.2, 0.9), np.zeros_like(roughness)], -1)
    small = Image.fromarray((orm * 255).astype(np.uint8)).resize((fm.W // 2, fm.H // 2), Image.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, "PNG", optimize=True)
    return textures.jpeg(srgb_img, 88), buf.getvalue()


# ------------------------------------------------------------------ build ---

# Facial expression units (MakeHuman CC0 expression targets), combined L+R.
EXPRESSIONS = {
    "blink": ["eye-left-closure", "eye-right-closure"],
    "squint": ["eye-left-slit", "eye-right-slit"],
    "eyesWide": ["eye-left-opened-up", "eye-right-opened-up"],
    "browsUp": ["eyebrows-left-up", "eyebrows-right-up"],
    "browsInnerUp": ["eyebrows-left-inner-up", "eyebrows-right-inner-up"],
    "browsDown": ["eyebrows-left-down", "eyebrows-right-down"],
    "mouthOpen": ["mouth-open"],
    "smile": ["mouth-corner-puller"],
    "pucker": ["mouth-pursing"],
    "wide": ["mouth-retraction"],
    "press": ["mouth-compression"],
}
ETHNIC_MIX = {"african": 0.35, "asian": 0.3, "caucasian": 0.35}


def load_target(path: Path, n: int) -> np.ndarray:
    delta = np.zeros((n, 3))
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            idx, dx, dy, dz = line.split()
            delta[int(idx)] = [float(dx), float(dy), float(dz)]
    return delta


def base_normals(coords: np.ndarray, faces) -> np.ndarray:
    """Smooth normals per base vertex over a set of faces (seamless across parts)."""
    acc = np.zeros_like(coords)
    for _, corners in faces:
        ids = [v for v, _ in corners]
        for k in range(1, len(ids) - 1):
            a, b, c = coords[ids[0]], coords[ids[k]], coords[ids[k + 1]]
            fn = np.cross(b - a, c - a)
            for v in (ids[0], ids[k], ids[k + 1]):
                acc[v] += fn
    return acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)


def quantize_weights(w: np.ndarray) -> np.ndarray:
    """Skin weights as bytes that still sum to exactly 255 per vertex."""
    q = np.round(w * 255)
    q[np.arange(len(q)), q.argmax(1)] += 255 - q.sum(1)
    return q / 255


def uv_density(part: Part) -> float:
    """Metres of surface per UV unit (median over edges)."""
    t = part.tris
    e3 = np.linalg.norm(part.positions[t[:, 0]] - part.positions[t[:, 1]], axis=1)
    e2 = np.linalg.norm(part.uvs[t[:, 0]] - part.uvs[t[:, 1]], axis=1)
    ok = e2 > 1e-6
    return float(np.median(e3[ok] / e2[ok]))


def build(out: Path) -> None:
    print("1/6 assets")
    coords, uvs, faces = load_obj(fetch("3dobjs/base.obj"))
    skeleton = json.loads(fetch("rigs/default.mhskel").read_text())
    weights_json = json.loads(fetch("rigs/default_weights.mhw").read_text())["weights"]
    eyes_clo = fetch("eyes/high-poly/high-poly.mhclo")
    eyes_obj = fetch("eyes/high-poly/high-poly.obj")
    eye_png = warm_iris(fetch("eyes/materials/brown_eye.png").read_bytes())

    print("2/6 sculpting")
    for rel, w in RECIPE:
        apply_target(coords, fetch(rel), w)
    n_base = len(coords)
    morphs = {}
    for name, units in EXPRESSIONS.items():
        delta = np.zeros((n_base, 3))
        for unit in units:
            for eth, w in ETHNIC_MIX.items():
                delta += w * load_target(fetch(f"targets/expression/units/{eth}/{unit}.target"), n_base)
        morphs[name] = delta * SCALE

    groups = defaultdict(list)
    for face in faces:
        groups[face[0]].append(face)

    print("3/6 skeleton")
    joint_pos = {name: coords[idx].mean(0) for name, idx in skeleton["joints"].items()}
    bones = skeleton["bones"]
    order, seen = [], set()

    def visit(name):
        if name in seen:
            return
        parent = bones[name]["parent"]
        if parent:
            visit(parent)
        seen.add(name)
        order.append(name)

    for name in bones:
        visit(name)
    head = {b: joint_pos[bones[b]["head"]] * SCALE for b in order}
    tail = {b: joint_pos[bones[b]["tail"]] * SCALE for b in order}
    bone_index = {b: i for i, b in enumerate(order)}

    per_vertex = defaultdict(list)
    for bone, pairs in weights_json.items():
        if bone in bone_index:
            for v, w in pairs:
                per_vertex[int(v)].append((w, bone_index[bone]))
    joints4 = np.zeros((n_base, 4), int)
    weights4 = np.zeros((n_base, 4))
    for v, lst in per_vertex.items():
        lst.sort(reverse=True)
        lst = lst[:4]
        total = sum(w for w, _ in lst) or 1.0
        for k, (w, j) in enumerate(lst):
            joints4[v, k] = j
            weights4[v, k] = w / total
    head_set = {bone_index["head"]}
    for b in order:
        if bones[b]["parent"] and bone_index[bones[b]["parent"]] in head_set:
            head_set.add(bone_index[b])
    head_weight = np.where(np.isin(joints4, list(head_set)), weights4, 0).sum(1)

    print("4/6 meshes")
    coords_m = coords * SCALE
    skin_normals = base_normals(coords_m, groups["body"])
    in_head = [f for f in groups["body"] if np.mean([head_weight[v] for v, _ in f[1]]) > 0.5]
    in_body = [f for f in groups["body"] if np.mean([head_weight[v] for v, _ in f[1]]) <= 0.5]
    face = build_part("face", in_head, coords_m, uvs)
    body = build_part("skin", in_body, coords_m, uvs)
    outfit = build_part("outfit", groups["helper-tights"], coords_m, uvs)

    # Hide body skin under the outfit so it can't poke through when posed.
    covered = nearest_distance(body.positions, outfit.positions) < 0.012
    body.tris = body.tris[~covered[body.tris].all(1)]
    body.normals = skin_normals[body.base_index]

    # Outfit: relax the skin-tight helper into a sweater-like fit.
    torso_bones = {bone_index[b] for b in bone_index if b.startswith(("spine", "breast", "pelvis", "clavicle"))}
    torso = np.where(np.isin(joints4, list(torso_bones)), weights4, 0).sum(1)[outfit.base_index]
    neighbours = defaultdict(set)
    for tri in outfit.tris:
        for i in range(3):
            a_, b_ = outfit.base_index[tri[i]], outfit.base_index[tri[(i + 1) % 3]]
            neighbours[a_].add(b_)
            neighbours[b_].add(a_)
    base_pos = {}
    for i, b_ in enumerate(outfit.base_index):
        base_pos[b_] = outfit.positions[i]
    keys = sorted(base_pos)
    slot = {k: i for i, k in enumerate(keys)}
    pos = np.array([base_pos[k] for k in keys])
    nb = [np.array([slot[n] for n in neighbours[k]]) for k in keys]
    torso_by_base = {b_: t for b_, t in zip(outfit.base_index, torso)}
    strength = np.array([torso_by_base[k] for k in keys]) * 0.6
    original = pos.copy()
    outfit.normals = vertex_normals(outfit)
    normal_by_base = {b_: n_ for b_, n_ in zip(outfit.base_index, outfit.normals)}
    orig_normals = np.array([normal_by_base[k] for k in keys])
    for _ in range(30):
        avg = np.array([pos[n].mean(0) if len(n) else pos[i] for i, n in enumerate(nb)])
        pos = pos + strength[:, None] * (avg - pos)
        inward = np.einsum("ij,ij->i", pos - original, orig_normals)
        pos = pos - np.minimum(inward, 0)[:, None] * orig_normals
    outfit.positions = pos[[slot[b_] for b_ in outfit.base_index]]
    outfit.normals = vertex_normals(outfit)
    ease = 0.0025 + 0.007 * np.array([torso_by_base[b_] for b_ in outfit.base_index])
    outfit.positions = outfit.positions + outfit.normals * ease[:, None]

    # Landmarks for the face.
    eye_centers = [coords_m[[v for _, c in groups[g] for v, _ in c]].mean(0) for g in ("helper-l-eye", "helper-r-eye")]
    eye_y = float(np.mean([c[1] for c in eye_centers]))
    eye_z = float(np.mean([c[2] for c in eye_centers]))
    x, y, z = coords_m[:, 0], coords_m[:, 1], coords_m[:, 2]
    # A natural hairline: a soft centre point, receding a little at the temples,
    # then curving down the sides. Corners are rounded with a smooth max/min,
    # so there is no ruled "bowl" edge.
    def smax(values, k=0.004):
        m = np.maximum.reduce(values)
        return m + k * np.log(sum(np.exp((v - m) / k) for v in values))

    ax = np.abs(x)
    crown = y - (eye_y + 0.043 + 0.009 * np.clip(ax / 0.05, 0, 1) ** 2 - 0.003 * np.exp(-((x / 0.014) ** 2))
                 - 0.04 * np.clip((eye_z - z - 0.02) / 0.06, 0, 1))
    sides = -smax([-(ax - 0.05), -((eye_z - 0.036) - z), -(y - (eye_y - 0.004))], 0.003)
    back = np.minimum((eye_z - 0.095) - z, y - (eye_y - 0.075))
    hairline = np.where(head_weight > 0.5, smax([crown, sides, back]), -1.0)
    # Keep hair off the ears (a smooth boundary, so the hairline stays smooth).
    ear_clear = smax([0.0705 - ax, y - (eye_y + 0.016), (eye_z - 0.125) - z], 0.003)
    hairline = -smax([-hairline, -ear_clear], 0.003)

    # Eyes: the high-poly proxy, rigidly attached to the eye bones (for gaze).
    eye_coords = fit_proxy(eyes_clo, coords) * SCALE
    _, eye_uvs, eye_faces = load_obj(eyes_obj)
    eye_faces = [f for f in eye_faces if not all(eye_uvs[t][0] > 0.8 and eye_uvs[t][1] < 0.2 for _, t in f[1])]
    eyes = build_part("eyes", eye_faces, eye_coords, eye_uvs)
    eye_joint = np.where(eyes.positions[:, 0] > 0, bone_index["eye.L"], bone_index["eye.R"])
    eyes.joints = np.column_stack([eye_joint, np.zeros((len(eye_joint), 3), int)])
    eyes.weights = np.column_stack([np.ones(len(eye_joint)), np.zeros((len(eye_joint), 3))])
    eye_radius = [float(np.median(np.linalg.norm(eye_coords[eye_coords[:, 0] * np.sign(c[0]) > 0] - c, axis=1))) for c in eye_centers]

    head_ids = np.where(head_weight > 0.5)[0]
    hp, hn = coords_m[head_ids], skin_normals[head_ids]
    # Lid margins. The upper margin is where the blink target moves skin the
    # most; the lower one is the skin touching the eyeball below its centre.
    upper_rims, lower_rims, rim_vertices = [], [], []
    for c, r in zip(eye_centers, eye_radius):
        d = np.linalg.norm(hp - c, axis=1) - r
        fwd = (hp[:, 2] - c[2]) > 0.3 * r
        cand = (d > -0.002) & (d < 0.0035) & fwd & (np.abs(hp[:, 0] - c[0]) < 1.3 * r)
        blink = np.linalg.norm(morphs["blink"][head_ids], axis=1)
        for upper in (True, False):
            if upper:
                near_eye = (np.abs(hp[:, 0] - c[0]) < 1.2 * r) & (hp[:, 2] > c[2]) & (np.abs(hp[:, 1] - c[1]) < r)
                ids, bins = [], np.linspace(c[0] - 1.1 * r, c[0] + 1.1 * r, 12)
                for lo, hi in zip(bins[:-1], bins[1:]):
                    inb = np.where(near_eye & (hp[:, 0] >= lo) & (hp[:, 0] < hi))[0]
                    if len(inb) and blink[inb].max() > 0.3 * blink.max():
                        ids.append(inb[np.argmax(blink[inb])])
                ids = np.array(ids)
                d_fit = np.zeros(len(hp))
            else:
                ids = np.where(cand & (hp[:, 1] < c[1] - 0.12 * r))[0]
                d_fit = d
            if len(ids) < 4:
                continue
            # Fit a smooth arc y(x) to the margin, then lay it on the eyeball.
            xs = hp[ids, 0] - c[0]
            wts = np.exp(-np.clip(d_fit[ids], 0, None) / 0.001)
            coef = np.polyfit(xs, hp[ids, 1] - c[1], 2, w=wts)
            zcoef = np.polyfit(xs, hp[ids, 2] - c[2], 2, w=wts)
            span = (xs.min(), xs.max())
            cx = np.linspace(span[0] * 0.95, span[1] * 0.95, 14)
            curve = c + np.column_stack([cx, np.polyval(coef, cx), np.polyval(zcoef, cx)])
            if upper:  # the most-moving row sits just above the actual margin
                curve[:, 1] -= 0.0011
                curve[:, 2] += 0.0009
            verts = head_ids[[ids[np.argmin(np.linalg.norm(hp[ids] - q, axis=1))] for q in curve]]
            (upper_rims if upper else lower_rims).append(curve)
            if upper:
                rim_vertices.append(np.array(verts))
    ipd = abs(eye_centers[0][0] - eye_centers[1][0])
    nose_v = head_ids[np.argmax(hp[:, 2] * (np.abs(hp[:, 0]) < 0.01))]
    # Mouth line: on the front midline, where the mouth-open target starts
    # moving vertices (the lower lip drops, the upper lip stays).
    nose_y, nose_z = coords_m[nose_v, 1], coords_m[nose_v, 2]
    mid = head_ids[(np.abs(hp[:, 0]) < 0.004) & (hp[:, 2] > nose_z - 0.03) & (hp[:, 1] < nose_y) & (hp[:, 1] > nose_y - 0.06)]
    drop = -morphs["mouthOpen"][mid, 1]
    still = mid[drop < 0.2 * drop.max()]
    moving = mid[drop > 0.5 * drop.max()]
    upper_lip_bottom = coords_m[still[coords_m[still, 1] > coords_m[moving, 1].max()], 1].min()
    lower_lip_top = coords_m[moving, 1].max()
    mouth_y = 0.5 * (upper_lip_bottom + lower_lip_top)
    mouth_z = float(coords_m[mid[np.argmin(np.abs(coords_m[mid, 1] - mouth_y))], 2])
    rng = np.random.default_rng(17)
    band = head_ids[(hairline[head_ids] > -0.0015) & (hairline[head_ids] < 0.007) & (hn[:, 2] > -0.3) & (hp[:, 1] > eye_y + 0.005)]
    grad_dir = np.array([0.0, 0.6, -0.8])
    hairline_hairs = []
    for v in rng.choice(band, min(len(band) * 12, 5000)):
        p = coords_m[v] + rng.normal(0, 0.0025, 3)
        dirv = grad_dir + rng.normal(0, 0.3, 3)
        dirv -= skin_normals[v] * dirv.dot(skin_normals[v])
        dirv /= np.linalg.norm(dirv)
        hairline_hairs.append((p, dirv * rng.uniform(0.003, 0.007)))
    landmarks = {
        "eyes": eye_centers,
        "nose": coords_m[nose_v],
        "mouth_y": float(mouth_y),
        "mouth_z": mouth_z,
        "mouth_w": 0.4 * ipd,
        "upper_rims": upper_rims,
        "lower_rims": lower_rims,
        "hairline_hairs": hairline_hairs,
    }

    print("5/6 face texture, hair and lashes")
    fm = FaceMap(face.positions)
    unwrap_seam(face, fm.uv(face.positions))
    face.normals = skin_normals[face.base_index]
    face_albedo, face_orm = bake_face(fm, face, face.normals, hairline[face.base_index][:, None], landmarks)

    # Scalp shell under the hair cards (fills gaps between cards).
    scalp = hairline > -0.006
    scalp_faces = [f for f in groups["body"] if all(scalp[v] for v, _ in f[1])]
    shell = build_part("scalp", scalp_faces, coords_m, uvs)
    shell.normals = skin_normals[shell.base_index]
    edge = hairline[shell.base_index]
    shell.positions = shell.positions + shell.normals * (0.0006 + 0.0018 * np.clip(edge / 0.012, 0, 1))[:, None]
    # Fully opaque well inside the hairline only; the visible edge itself is
    # painted into the face texture, which is smooth (vertex alpha would zigzag).
    shell_alpha = np.clip((edge - 0.005) / 0.012, 0, 1) ** 1.3
    shell.colors = np.column_stack([np.ones((len(shell.positions), 3)), shell_alpha])

    inside = hairline[shell.base_index][shell.tris].min(1) > 0.004
    back_mid = (np.abs(shell.positions[:, 0]) < 0.012) & (np.abs(shell.positions[:, 1] - (eye_y - 0.03)) < 0.01)
    tie_v = np.where(back_mid)[0][np.argmin(shell.positions[back_mid, 2])]
    gather = shell.positions[tie_v] + shell.normals[tie_v] * 0.011
    ear = head_ids[np.abs(hp[:, 0]) > 0.075]
    ear_box = (coords_m[ear, 1].max(), coords_m[ear, 2].min(), coords_m[ear, 2].max())
    cards, card_skin = hair.grow_ponytail(shell.positions, shell.normals, shell.tris, inside, gather, ear_box,
                                          hairline[shell.base_index])
    cpos, cnrm, cuv, cshade, ctris = cards.arrays()
    strands = Part("strands", cpos, cuv, ctris, shell.base_index[card_skin])
    strands.normals = cnrm
    strands.colors = np.column_stack([np.repeat(cshade[:, None], 3, 1), np.ones(len(cshade))])
    tpos, tnrm, ttri = hair.torus(gather, np.array([0.0, -1.0, -0.18]), 0.0085, 0.004)
    tie = Part("tie", tpos, np.zeros((len(tpos), 2)), ttri, np.full(len(tpos), shell.base_index[tie_v]))
    tie.normals = tnrm

    # Upper eyelashes: a curled strip along each lid margin, moving with blinks.
    lash_pos, lash_uv, lash_tri, lash_base, lash_nrm = [], [], [], [], []
    for curve, verts, c in zip(upper_rims, rim_vertices, eye_centers):
        if len(curve) < 3:
            continue
        m = len(curve)
        out_dir = curve - c
        out_dir /= np.linalg.norm(out_dir, axis=1, keepdims=True)
        up = np.array([0.0, 1.0, 0.0])
        lengths = 0.0092 * np.sin(np.linspace(0.25, np.pi - 0.15, m)) ** 0.5
        if c[0] < 0:  # longer lashes at the outer corner
            lengths = lengths[::-1] * np.linspace(1.0, 0.8, m)[::-1]
        else:
            lengths = lengths * np.linspace(0.8, 1.0, m)
        rows = []
        for k, f in enumerate((0.0, 0.5, 1.0)):
            lift = out_dir * (0.0002 + 0.75 * f * lengths[:, None]) + up * (0.6 * f ** 1.6 * lengths[:, None])
            rows.append(curve + lift)
        base = len(lash_pos) and sum(len(p) for p in lash_pos)
        for r_i, row in enumerate(rows):
            lash_pos.append(row)
            lash_uv.append(np.column_stack([np.linspace(0, 1, m), np.full(m, r_i / 2)]))
            lash_base.append(verts)
            lash_nrm.append(out_dir)
        for r_i in range(2):
            for k in range(m - 1):
                a = base + r_i * m + k
                b = a + m
                lash_tri += [[a, b, a + 1], [a + 1, b, b + 1]]
    lashes = Part("lashes", np.vstack(lash_pos), np.vstack(lash_uv), np.array(lash_tri), np.concatenate(lash_base))
    lashes.normals = np.vstack(lash_nrm)

    # Mouth: teeth, tongue and a dark cavity, all following the jaw/lip morphs.
    teeth_part = build_part("teeth", groups["helper-upper-teeth"] + groups["helper-lower-teeth"], coords_m, uvs)
    tongue = build_part("tongue", groups["helper-tongue"], coords_m, uvs)
    cav_center = np.array([0.0, landmarks["mouth_y"] - 0.004, landmarks["mouth_z"] - 0.03])
    cpos2, _, ctri2 = uv_sphere(cav_center, np.array([0.022, 0.018, 0.026]), 12, 18)
    cavity = Part("cavity", cpos2, np.zeros((len(cpos2), 2)), ctri2[:, ::-1], np.full(len(cpos2), int(head_ids[np.argmax(hp[:, 1])])))

    print("6/6 glTF")
    gw = GltfWriter()
    skin_detail = gw.texture(textures.skin_detail_normal(), "image/jpeg")
    knit = gw.texture(textures.knit_normal(), "image/jpeg")
    tile = 0.015  # metres of skin per detail tile
    body_rep = uv_density(body) / tile
    face_rep = (2 * np.pi * fm.radius / tile, np.pi * fm.radius / tile)
    outfit_rep = uv_density(outfit) / 0.012
    sheen_skin = {"KHR_materials_sheen": {"sheenColorFactor": [0.18, 0.12, 0.1], "sheenRoughnessFactor": 0.45}}
    mats = {
        "face": gw.material("Face", (1.0, 1.0, 1.0), 1.0, texture=gw.texture(face_albedo, "image/jpeg"),
                            roughness_tex=gw.texture(face_orm), normal=(skin_detail, 0.35, face_rep), extensions=sheen_skin),
        "skin": gw.material("Skin", SKIN, 0.52, normal=(skin_detail, 0.35, (body_rep, body_rep)), extensions=sheen_skin),
        "outfit": gw.material("Outfit", OUTFIT, 0.9, double_sided=True, normal=(knit, 0.8, (outfit_rep, outfit_rep)),
                              extensions={"KHR_materials_sheen": {"sheenColorFactor": [0.16, 0.17, 0.22], "sheenRoughnessFactor": 0.6}}),
        "scalp": gw.material("Hair", tuple(np.array(HAIR) * 0.75), 0.6, alpha="BLEND"),
        "strands": gw.material("HairStrands", (1.0, 1.0, 1.0), 0.55,
                               texture=gw.texture(textures.strand_texture(base=tuple(linear_to_srgb(np.array(HAIR))))),
                               alpha="MASK", cutoff=0.4),
        "tie": gw.material("HairTie", srgb("#15120f"), 0.4),
        "lashes": gw.material("Lashes", (1.0, 1.0, 1.0), 0.85, texture=gw.texture(textures.lash_texture()),
                              double_sided=True, alpha="MASK", cutoff=0.25),
        "eyes": gw.material("Eyes", (1.0, 1.0, 1.0), 0.15, texture=gw.texture(eye_png),
                            extensions={"KHR_materials_clearcoat": {"clearcoatFactor": 1.0, "clearcoatRoughnessFactor": 0.04}}),
        "teeth": gw.material("Teeth", srgb("#d9d0c0"), 0.35),
        "tongue": gw.material("Tongue", srgb("#8a4a4a"), 0.5),
        "cavity": gw.material("Mouth", srgb("#2a1213"), 0.9),
    }

    def skin_of(part):
        joints = getattr(part, "joints", None)
        weights = getattr(part, "weights", None)
        if joints is None:
            joints, weights = joints4[part.base_index], weights4[part.base_index]
        return joints, weights

    def primitive(part, with_morphs):
        normals = part.normals if part.normals is not None else vertex_normals(part)
        joints, weights = skin_of(part)
        attrs = {
            "POSITION": gw.accessor(part.positions, "VEC3", 5126, 34962, minmax=True),
            "NORMAL": gw.accessor(normals, "VEC3", 5126, 34962),
            "TEXCOORD_0": gw.accessor(part.uvs, "VEC2", 5126, 34962),
            "JOINTS_0": gw.accessor(joints, "VEC4", 5121, 34962),
            "WEIGHTS_0": gw.accessor(quantize_weights(weights), "VEC4", 5121, 34962, normalized=True),
        }
        if part.colors is not None:
            cols = part.colors if part.colors.shape[1] == 4 else np.column_stack([part.colors, np.ones(len(part.colors))])
            attrs["COLOR_0"] = gw.accessor(cols, "VEC4", 5121, 34962, normalized=True)
        index_type = 5123 if len(part.positions) < 65536 else 5125
        prim = {"attributes": attrs, "indices": gw.accessor(part.tris.reshape(-1), "SCALAR", index_type, 34963),
                "material": mats[part.name]}
        if with_morphs:
            prim["targets"] = [{"POSITION": gw.sparse_vec3(morphs[name][part.base_index])} for name in EXPRESSIONS]
        return prim

    morph_parts = (face, body, shell, lashes, teeth_part, tongue)
    static_parts = (outfit, strands, tie, eyes, cavity)
    gw.doc["meshes"].append({"name": "Aria", "primitives": [primitive(p, True) for p in morph_parts],
                             "weights": [0.0] * len(EXPRESSIONS), "extras": {"targetNames": list(EXPRESSIONS)}})
    gw.doc["meshes"].append({"name": "AriaHair", "primitives": [primitive(p, False) for p in static_parts]})

    nodes = gw.doc["nodes"]
    for b in order:
        parent = bones[b]["parent"]
        offset = head[b] - (head[parent] if parent else 0)
        nodes.append({"name": b, "translation": offset.tolist(), "extras": {"tail": (tail[b] - head[b]).tolist()}})
    for b in order:
        children = [bone_index[c] for c in order if bones[c]["parent"] == b]
        if children:
            nodes[bone_index[b]]["children"] = children
    roots = [bone_index[b] for b in order if not bones[b]["parent"]]
    ibm = np.zeros((len(order), 16))
    for i, b in enumerate(order):
        m = np.eye(4)
        m[:3, 3] = -head[b]
        ibm[i] = m.T.reshape(-1)
    gw.doc["skins"].append(
        {"name": "Armature", "joints": list(range(len(order))), "skeleton": roots[0],
         "inverseBindMatrices": gw.accessor(ibm, "MAT4", 5126)}
    )
    mesh_nodes = []
    for mi, name in enumerate(("Aria", "AriaHair")):
        mesh_nodes.append(len(nodes))
        nodes.append({"name": name, "mesh": mi, "skin": 0})
    armature = len(nodes)
    nodes.append({"name": "Armature", "children": roots})
    gw.doc["scenes"][0]["nodes"] = [armature, *mesh_nodes]
    gw.save(out)
    size = out.stat().st_size / 1e6
    verts = sum(len(p.positions) for p in morph_parts + static_parts)
    print(f"wrote {out} ({size:.1f} MB, {len(order)} bones, {verts} vertices, {len(EXPRESSIONS)} expressions)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    build(Path(args.out))
