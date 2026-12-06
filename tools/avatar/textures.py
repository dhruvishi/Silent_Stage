"""Procedural textures for the avatar: everything is generated, nothing is
downloaded, so the result stays an original, CC0-derived character.

* ``rasterize``: bakes per-texel surface attributes (position, normal…) from a
  mesh into its UV layout, so paint functions can be evaluated in 3D.
* ``tiling_normal_map``: periodic normal maps for skin pores and knitted fabric.
* ``strand_texture`` / ``lash_texture``: alpha-cut strip textures for hair
  cards and eyelashes.
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

RNG = np.random.default_rng(7)


def png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgba * 255 + 0.5, 0, 255).astype(np.uint8)).save(buf, "PNG", optimize=True)
    return buf.getvalue()


def jpeg(rgb: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


# ---------------------------------------------------------------- baking ---


def rasterize(uv: np.ndarray, tris: np.ndarray, attrs: np.ndarray, width: int, height: int, depth=None):
    """Interpolate per-vertex ``attrs`` over every texel each triangle covers.

    ``uv`` is in [0, 1] (u may run past 1 across a wrap seam; it wraps).
    With ``depth`` (per vertex), the texel keeps the triangle with the
    largest depth, so outer surfaces win over inner ones sharing texels.
    Returns (image (H, W, k), coverage mask (H, W)).
    """
    k = attrs.shape[1]
    out = np.zeros((height, width, k))
    mask = np.zeros((height, width), bool)
    zbuf = np.full((height, width), -np.inf)
    px = np.column_stack([uv[:, 0] * width - 0.5, uv[:, 1] * height - 0.5])
    for tri in tris:
        p = px[tri]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(max(y0, 0), min(y1, height - 1) + 1))
        if gy.size == 0:
            continue
        a, b, c = p
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (gx - c[0]) + (c[0] - b[0]) * (gy - c[1])) / den
        w1 = ((c[1] - a[1]) * (gx - c[0]) + (a[0] - c[0]) * (gy - c[1])) / den
        w2 = 1 - w0 - w1
        eps = -0.02
        inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not inside.any():
            continue
        w = np.stack([w0[inside], w1[inside], w2[inside]], 1)
        vals = w @ attrs[tri]
        xs = gx[inside] % width
        ys = gy[inside]
        if depth is not None:
            dz = w @ depth[tri]
            win = dz > zbuf[ys, xs]
            xs, ys, vals, dz = xs[win], ys[win], vals[win], dz[win]
            zbuf[ys, xs] = dz
        out[ys, xs] = vals
        mask[ys, xs] = True
    return out, mask


def dilate(img: np.ndarray, mask: np.ndarray, steps: int = 8) -> np.ndarray:
    """Grow baked texels into empty ones so mipmaps don't bleed background in."""
    img = img.copy()
    mask = mask.copy()
    for _ in range(steps):
        acc = np.zeros_like(img)
        cnt = np.zeros(mask.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            m = np.roll(np.roll(mask, dy, 0), dx, 1)
            acc += np.roll(np.roll(img, dy, 0), dx, 1) * m[..., None]
            cnt += m
        grow = (~mask) & (cnt > 0)
        img[grow] = acc[grow] / cnt[grow][:, None]
        mask |= grow
    return img


def value_noise(points: np.ndarray, scale: float, seed: int = 0) -> np.ndarray:
    """Smooth 3D value noise in [-1, 1] at ``points`` (metres), feature size ``scale``."""
    rng = np.random.default_rng(seed)
    lattice = rng.uniform(-1, 1, (64, 64, 64))
    q = points / scale
    i = np.floor(q).astype(int)
    f = q - i
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * lattice[(i[:, 0] + dx) % 64, (i[:, 1] + dy) % 64, (i[:, 2] + dz) % 64]
    return out


def fbm(points: np.ndarray, scale: float, octaves: int = 3, seed: int = 0) -> np.ndarray:
    total, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        total = total + amp * value_noise(points, scale / 2**o, seed + o)
        norm += amp
        amp *= 0.5
    return total / norm


# --------------------------------------------------------- normal maps ---


def _normals_from_height(h: np.ndarray, strength: float) -> np.ndarray:
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    n = np.stack([-gx * strength, gy * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n * 0.5 + 0.5


def _band_noise(size: int, low: float, high: float, seed: int) -> np.ndarray:
    """Periodic (tileable) noise with features between 1/high and 1/low of the tile."""
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(size) * size
    r = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    spectrum = np.fft.fft2(rng.normal(size=(size, size))) * ((r >= low) & (r <= high))
    out = np.real(np.fft.ifft2(spectrum))
    return out / (np.abs(out).max() + 1e-9)


def skin_detail_normal(size: int = 512) -> bytes:
    """Pores and fine skin texture; one tile covers about 1.5 cm of skin."""
    rng = np.random.default_rng(11)
    h = 0.35 * _band_noise(size, 20, 70, 1) + 0.15 * _band_noise(size, 70, 160, 2)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(900):  # pores: small round dimples
        cx, cy = rng.uniform(0, size, 2)
        r = rng.uniform(1.2, 2.6)
        dx = (xx - cx + size / 2) % size - size / 2
        dy = (yy - cy + size / 2) % size - size / 2
        h -= 0.9 * np.exp(-(dx * dx + dy * dy) / (2 * r * r))
    return jpeg(_normals_from_height(h, 0.9), 92)


def knit_normal(size: int = 256, columns: int = 8, rows: int = 11) -> bytes:
    """Stockinette knit: interlocking V-shaped loops in columns."""
    yy, xx = np.mgrid[0:size, 0:size] / size
    lx = (xx * columns) % 1.0
    ly = (yy * rows) % 1.0
    # Each stitch is two slanted loops meeting in a V.
    left = np.exp(-(((lx - 0.27 - 0.22 * ly) / 0.16) ** 2)) * np.sin(np.pi * ly) ** 0.6
    right = np.exp(-(((lx - 0.73 + 0.22 * ly) / 0.16) ** 2)) * np.sin(np.pi * ly) ** 0.6
    h = np.maximum(left, right) + 0.08 * _band_noise(size, 30, 100, 3)
    return jpeg(_normals_from_height(h, 6.0), 92)


# -------------------------------------------------------- strand textures ---


def strand_texture(width: int = 256, height: int = 1024, base=(0.17, 0.11, 0.075), seed: int = 5) -> bytes:
    """Hair-card texture: ~26 strands across, roots at v=0, staggered tips near v=1.

    RGB carries per-strand colour variation (lighter and darker strands, a
    darker root), alpha cuts the strands out.
    """
    rng = np.random.default_rng(seed)
    ss = 2  # supersample
    img = Image.new("RGBA", (width * ss, height * ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    base = np.array(base)
    for _ in range(260):
        x = rng.uniform(0.02, 0.98) * width * ss
        tip = rng.uniform(0.72, 1.0) * height * ss
        wave = rng.uniform(0.0, 3.0) * ss
        phase = rng.uniform(0, 2 * np.pi)
        tone = base * rng.uniform(0.7, 1.45) * np.array([1.0, rng.uniform(0.95, 1.05), rng.uniform(0.9, 1.05)])
        w = rng.choice([1, 2, 2, 3])
        ys = np.linspace(rng.uniform(0, 0.05) * height * ss, tip, 40)
        xs = x + wave * np.sin(ys / (height * ss) * 6 + phase)
        pts = list(zip(xs.tolist(), ys.tolist()))
        col = tuple(int(c) for c in np.clip(tone * 255, 0, 255)) + (255,)
        draw.line(pts, fill=col, width=w)
    img = img.resize((width, height), Image.LANCZOS)
    arr = np.asarray(img).astype(float) / 255
    rgb, a = arr[..., :3], arr[..., 3:]
    # Fill the gaps between strands with the base tone (no dark fringes when filtered).
    rgb = np.where(a > 0.02, rgb, base)
    v = np.linspace(0, 1, height)[:, None, None]
    rgb = rgb * (0.7 + 0.3 * np.clip(v / 0.25, 0, 1))  # darker roots
    a = np.clip(a * 1.3, 0, 1)
    return png(np.concatenate([rgb, a], -1))


def lash_texture(width: int = 512, height: int = 128, seed: int = 9) -> bytes:
    """Eyelash strip: curved, tapered dark lashes, roots at v=0 (along the lid).

    Lashes are drawn thick at the root and thin at the tip, and grow in small
    clumps, so they stay visible after mipmapping instead of breaking into dots.
    """
    rng = np.random.default_rng(seed)
    ss = 3
    img = Image.new("L", (width * ss, height * ss), 0)
    draw = ImageDraw.Draw(img)
    clumps = rng.uniform(0.02, 0.98, 46)
    for _ in range(170):
        x0 = (rng.choice(clumps) + rng.normal(0, 0.008)) * width * ss
        length = rng.uniform(0.6, 1.0) * height * ss
        lean = rng.uniform(-0.18, 0.18) * height * ss
        t = np.linspace(0, 1, 12)
        xs = x0 + lean * t**2
        ys = length * t
        root = rng.uniform(1.4, 2.3) * ss
        for k in range(len(t) - 1):
            w = max(1, int(round(root * (1 - t[k]) ** 1.1 + 0.35 * ss)))
            draw.line([(xs[k], ys[k]), (xs[k + 1], ys[k + 1])], fill=255, width=w)
    draw.rectangle([0, 0, width * ss, int(0.045 * height * ss)], fill=255)  # solid root line
    img = img.filter(ImageFilter.GaussianBlur(0.4 * ss)).resize((width, height), Image.LANCZOS)
    a = np.asarray(img).astype(float)[..., None] / 255
    rgb = np.ones((height, width, 3)) * np.array([0.06, 0.042, 0.032])
    return png(np.concatenate([rgb, np.clip(a * 1.35, 0, 1)], -1))


def draw_strokes(size: tuple[int, int], strokes: list[tuple[np.ndarray, float]], ss: int = 3, blur: float = 0.0) -> np.ndarray:
    """Draw anti-aliased polylines (in texel coords) into a coverage map in [0, 1].

    Each stroke is (points (n, 2) in pixels, width in pixels). Lines crossing
    the right edge are drawn twice so wrapped textures stay seamless.
    """
    w, h = size
    img = Image.new("L", (w * ss, h * ss), 0)
    draw = ImageDraw.Draw(img)
    for pts, width in strokes:
        for shift in (0, -w, w):
            p = (pts + [shift, 0]) * ss
            if p[:, 0].max() < 0 or p[:, 0].min() > w * ss:
                continue
            draw.line([tuple(x) for x in p.tolist()], fill=255, width=max(1, int(round(width * ss))))
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur * ss))
    img = img.resize((w, h), Image.LANCZOS)
    return np.asarray(img).astype(float) / 255
