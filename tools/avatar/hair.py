"""Strand-card hair: a swept-back low ponytail, grown procedurally.

Each card is a narrow ribbon textured with ~26 strands (``strand_texture``).
Roots are scattered over the scalp. Every card is grown towards a gathering
point at the back of the head, hugging the scalp at its own layer height, then
continues into the ponytail. A style that keeps the face and the signing
space clear is also the usual choice for interpreters on stage.
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(3)


def _nearest(points: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    out = np.empty(len(points), int)
    for i in range(0, len(points), 1024):
        d = ((points[i : i + 1024, None, :] - cloud[None]) ** 2).sum(-1)
        out[i : i + 1024] = d.argmin(1)
    return out


def sample_surface(pos: np.ndarray, tris: np.ndarray, count: int, rng=RNG):
    """Area-weighted random points on a triangle mesh. Returns (points, triangle ids, barycentrics)."""
    a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tri = rng.choice(len(tris), count, p=area / area.sum())
    r1, r2 = rng.random(count), rng.random(count)
    s = np.sqrt(r1)
    bary = np.column_stack([1 - s, s * (1 - r2), s * r2])
    pts = bary[:, :1] * a[tri] + bary[:, 1:2] * b[tri] + bary[:, 2:] * c[tri]
    return pts, tri, bary


class HairCards:
    def __init__(self):
        self.positions: list[np.ndarray] = []
        self.normals: list[np.ndarray] = []
        self.uvs: list[np.ndarray] = []
        self.shade: list[np.ndarray] = []
        self.tris: list[np.ndarray] = []
        self.count = 0

    def add(self, path: np.ndarray, side: np.ndarray, normal: np.ndarray, width: np.ndarray, u0: float, du: float, shade: np.ndarray):
        """One ribbon along ``path`` (m, 3), spread along ``side`` (m, 3)."""
        m = len(path)
        left = path - side * width[:, None] / 2
        right = path + side * width[:, None] / 2
        pos = np.empty((2 * m, 3))
        pos[0::2], pos[1::2] = left, right
        nrm = np.repeat(normal, 2, axis=0)
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        v = np.concatenate([[0], np.cumsum(seg)])
        v = v / max(v[-1], 1e-6)
        uv = np.empty((2 * m, 2))
        uv[0::2, 0], uv[1::2, 0] = u0, u0 + du
        uv[0::2, 1] = uv[1::2, 1] = v
        k = np.arange(m - 1) * 2 + self.count
        # Wind triangles so their front faces point away from the scalp.
        tris = np.concatenate([np.column_stack([k, k + 1, k + 2]), np.column_stack([k + 1, k + 3, k + 2])])
        self.positions.append(pos)
        self.normals.append(nrm)
        self.uvs.append(uv)
        self.shade.append(np.repeat(shade, 2))
        self.tris.append(tris)
        self.count += 2 * m

    def arrays(self):
        return (np.vstack(self.positions), np.vstack(self.normals), np.vstack(self.uvs),
                np.concatenate(self.shade), np.vstack(self.tris))


def grow_ponytail(scalp_pos, scalp_nrm, scalp_tris, inside, gather, ear_box, edge_distance, cards=1000, front_cards=240, rng=RNG):
    """Grow cards from the scalp to ``gather``, then a ponytail hanging from it.

    ``scalp_pos/nrm`` are the head surface (metres) the hair rests on,
    ``inside`` marks scalp triangles inside the hairline (where roots may go).
    ``ear_box`` is (ear top y, ear back z, ear front z): strands are routed
    above the ears instead of through them. ``edge_distance`` (per scalp
    vertex, metres inside the hairline) thins the hair towards its edge.
    Returns the HairCards plus, per vertex, the index of the nearest scalp
    vertex (used for skinning).
    """
    hc = HairCards()
    roots, _, _ = sample_surface(scalp_pos, scalp_tris[inside], cards, rng)
    # Extra roots right at the hairline so the front edge is dense.
    edge_tris = scalp_tris[inside]
    edge = np.zeros(len(scalp_pos), bool)
    edge[scalp_tris[~inside].reshape(-1)] = True
    on_edge = edge[edge_tris].any(1)
    if on_edge.any():
        extra, _, _ = sample_surface(scalp_pos, edge_tris[on_edge], front_cards, rng)
        roots = np.vstack([roots, extra])
    is_edge = np.arange(len(roots)) >= cards
    ear_top, ear_back, ear_front = ear_box
    over_ear = (roots[:, 1] < ear_top + 0.004) & (roots[:, 2] > ear_back + 0.01) & (np.abs(roots[:, 0]) > 0.04)
    roots = roots[~over_ear]
    is_edge = is_edge[~over_ear]
    n = len(roots)
    top_y = scalp_pos[:, 1].max()
    crown_z = scalp_pos[scalp_pos[:, 1] > top_y - 0.03, 2].mean()
    # Layer height above the scalp: hair is fuller on top and thinner at the edge.
    idx = _nearest(roots, scalp_pos)
    height = (0.0025 + 0.0055 * rng.random(n) ** 0.8) * (0.6 + 0.4 * np.clip((roots[:, 1] - (top_y - 0.12)) / 0.1, 0, 1))
    height[is_edge] *= 0.6  # hairline strands lie flatter
    # Hair is thin at the hairline and builds up volume further back.
    height *= np.clip(edge_distance[idx] / 0.025, 0.12, 1.0)
    # Fuller at the sides, so the silhouette isn't close-cropped above the ears.
    height *= 1 + 0.6 * np.clip((np.abs(roots[:, 0]) - 0.04) / 0.03, 0, 1)
    paths = [[r + scalp_nrm[i] * h] for r, i, h in zip(roots, idx, height)]
    pos = np.array([p[0] for p in paths])
    active = np.ones(n, bool)
    step = 0.009
    jitter = rng.normal(0, 1, (n, 3)) * 0.12
    for _ in range(70):
        if not active.any():
            break
        a = np.where(active)[0]
        p = pos[a]
        near = _nearest(p, scalp_pos)
        nq = scalp_nrm[near]
        d = gather - p
        dist = np.linalg.norm(d, axis=1)
        done = dist < 0.012
        dirv = d / np.maximum(dist[:, None], 1e-6) + jitter[a] * np.clip(dist[:, None] / 0.1, 0, 1)
        # Strands from the front first sweep up and back over the crown.
        front = (p[:, 2] > crown_z) & (p[:, 1] < top_y - 0.005)
        dirv[front, 1] += 0.6
        # Route around the ears: climb above them first.
        near_ear = (np.abs(p[:, 0]) > 0.045) & (p[:, 1] < ear_top + 0.014) & (p[:, 2] > ear_back - 0.005)
        dirv[near_ear, 1] += 1.6
        dirv -= nq * np.einsum("ij,ij->i", dirv, nq)[:, None]
        dirv /= np.maximum(np.linalg.norm(dirv, axis=1, keepdims=True), 1e-6)
        p = p + dirv * np.minimum(step, dist)[:, None]
        near = _nearest(p, scalp_pos)
        q, nq = scalp_pos[near], scalp_nrm[near]
        off = np.einsum("ij,ij->i", p - q, nq) - height[a]
        p = p - nq * off[:, None]
        # Pull into a tight bundle as strands reach the tie.
        tie_pull = np.clip(1 - np.linalg.norm(gather - p, axis=1) / 0.03, 0, 1)
        p = p + (gather - p) * (0.5 * tie_pull[:, None])
        pos[a] = p
        for k, j in enumerate(a):
            paths[j].append(p[k].copy())
        active[a[done]] = False

    # Ponytail: hangs down from the tie, fanning out a little.
    tail_dir = np.array([0.0, -1.0, -0.18])
    tail_dir /= np.linalg.norm(tail_dir)
    across = np.array([1.0, 0.0, 0.0])
    back = np.cross(across, tail_dir)
    tail_len = rng.uniform(0.13, 0.19, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    radius = rng.uniform(0.0, 1.0, n) ** 0.6
    skin_index = []
    for j in range(n):
        path = np.array(paths[j])
        n_scalp = len(path)
        if np.linalg.norm(path[-1] - gather) > 0.03:
            # Didn't reach the tie (rare): keep it as a short scalp strand.
            pass
        else:
            t = np.linspace(0, 1, 9)[1:]
            spread = (0.004 + 0.022 * t ** 0.8) * radius[j]
            offset = (np.cos(angle[j]) * across + np.sin(angle[j]) * back)[None] * spread[:, None]
            wave = 0.006 * np.sin(t * 7 + angle[j])[:, None] * across[None]
            # Hair rests on the back of the neck/shoulders: lean back as it falls.
            lean = (0.025 * t ** 2)[:, None] * back[None]
            tail = gather + tail_dir[None] * (t * tail_len[j])[:, None] + offset + wave + lean
            path = np.vstack([path, tail])
        if len(path) < 3:
            continue
        # Smooth the path a little.
        sm = path.copy()
        sm[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
        path = sm
        # Keep the scalp part of every card at its layer height: no strays.
        on_scalp = (np.arange(len(path)) < n_scalp) & (np.linalg.norm(path - gather, axis=1) > 0.015)
        if on_scalp.any():
            pts = path[on_scalp]
            near = _nearest(pts, scalp_pos)
            q, nq = scalp_pos[near], scalp_nrm[near]
            off = np.einsum("ij,ij->i", pts - q, nq)
            path[on_scalp] = pts - nq * (off - np.clip(off, 0.0015, height[j] + 0.0015))[:, None]
        tangent = np.gradient(path, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
        near = _nearest(path, scalp_pos)
        surf_n = scalp_nrm[near].copy()
        below_tie = np.linalg.norm(path - gather, axis=1) < 0.012
        below_tie |= path[:, 1] < gather[1] - 0.005
        # On the ponytail, shade as a cylinder around its axis.
        axis_pt = gather + tail_dir * np.clip((path - gather) @ tail_dir, 0, None)[:, None]
        radial = path - axis_pt
        radial[:, 1] = 0
        radial = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
        radial[np.linalg.norm(radial, axis=1) < 0.5] = back
        surf_n[below_tie] = radial[below_tie]
        side = np.cross(tangent, surf_n)
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
        m = len(path)
        frac = np.linspace(0, 1, m)
        hairline_card = is_edge[j]
        width = (rng.uniform(0.005, 0.008) if hairline_card else rng.uniform(0.009, 0.014)) * (1 - 0.55 * frac ** 2)
        u0 = rng.uniform(0, 0.75)
        layer = np.clip(height[j] / 0.007, 0, 1)
        shade = (0.55 + 0.45 * layer) * (0.85 + 0.15 * frac)
        hc.add(path, side, surf_n, width, u0, 0.25, shade)
        skin_index.append(np.repeat(near, 2))
    return hc, np.concatenate(skin_index)


def torus(center, axis, radius, tube, rings=24, segments=10):
    axis = axis / np.linalg.norm(axis)
    a = np.cross(axis, [1.0, 0, 0])
    if np.linalg.norm(a) < 1e-3:
        a = np.cross(axis, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(axis, a)
    pos, nrm, tris = [], [], []
    for i in range(rings):
        th = 2 * np.pi * i / rings
        ring_dir = np.cos(th) * a + np.sin(th) * b
        for j in range(segments):
            ph = 2 * np.pi * j / segments
            n = np.cos(ph) * ring_dir + np.sin(ph) * axis
            pos.append(center + ring_dir * radius + n * tube)
            nrm.append(n)
    for i in range(rings):
        for j in range(segments):
            p0 = i * segments + j
            p1 = ((i + 1) % rings) * segments + j
            p2 = ((i + 1) % rings) * segments + (j + 1) % segments
            p3 = i * segments + (j + 1) % segments
            tris += [[p0, p1, p2], [p0, p2, p3]]
    return np.array(pos), np.array(nrm), np.array(tris)
