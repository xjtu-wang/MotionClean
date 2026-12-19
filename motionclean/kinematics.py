"""Anatomical landmarks shared by diagnostics. All positions are original world coordinates."""

from __future__ import annotations

import numpy as np

from .dynamics import human_segments

# Canonical index order: trunk, left/right leg, left/right arm.
LEGS = ((3, 4, 5, 6), (7, 8, 9, 10))
ARMS = ((11, 12, 13), (14, 15, 16))
BONES = [pair for chain in (*LEGS, *ARMS) for pair in zip(chain[:2], chain[1:3])]
REGIONS = np.repeat([0, 1, 2, 3, 4], [3, 4, 4, 3, 3])


def norm(a):
    return np.linalg.norm(a, axis=-1)


def cosine(a, b):
    return np.sum(a * b, axis=-1) / np.maximum(1e-15, norm(a) * norm(b))


def landmark_ids(m):
    """Resolve 17 points by name. Missing sites are reported, never copied from another part."""
    names = {m.names[i]: i for i in m.human}

    def first(*aliases):
        for name in aliases:
            if name in names:
                return names[name]
        raise ValueError("missing landmark " + " or ".join(aliases))

    indices = [m.root, first("Spine3", "Chest"), first("Head")]
    for s in ("Left", "Right"):
        indices.extend(
            [
                first(s + "UpLeg", s + "Hip"),
                first(s + "Leg", s + "Knee"),
                first(s + "Foot", s + "Ankle"),
                first(s + "ToeBase", s + "Ankle_tip"),
            ]
        )
    for s in ("Left", "Right"):
        indices.extend(
            [first(s + "Arm", s + "Shoulder"), first(s + "ForeArm", s + "Elbow"), first(s + "Hand")]
        )
    return np.array(indices)


def length_scale(xyz, valid):
    lengths = np.column_stack(
        [norm(xyz[:, i] - xyz[:, j]) + norm(xyz[:, j] - xyz[:, k]) for i, j, k, _ in LEGS]
    )
    typical = np.median(lengths[valid]) if valid.any() else np.nan
    if not np.isfinite(typical):
        raise ValueError("no finite leg length")
    return float(np.clip(typical / 0.85, 0.65, 1.4))


def sole_pairs(m, ids):
    pairs = []
    estimated = []
    for side, (_, _, ankle, toe) in zip(("Left", "Right"), LEGS):
        sites = [side + "Sole" + k + "_Estimated" for k in ("Heel", "Toe")]
        available = all(s in m.names for s in sites)
        estimated.append(available)
        pairs.append([m.names.index(s) for s in sites] if available else [ids[ankle], ids[toe]])
    return m.xyz[:, np.array(pairs)], np.array(estimated)


def com_prior(m):
    model = human_segments(m, slice(None))
    if model is None:
        return np.full((len(m.frames), 3), np.nan)
    segments, mass = model
    return np.einsum("nkj,k->nj", segments, mass / mass.sum())


def parabola(z, dt):
    """Fit vertical position without fixing acceleration. Return m/s² and RMSE in m."""
    if len(z) < 5 or not np.isfinite(z).all():
        return np.nan, np.nan
    t = (np.arange(len(z)) - (len(z) - 1) * 0.5) * dt
    X = np.c_[np.ones(len(t)), t, 0.5 * t * t]
    params = np.linalg.lstsq(X, z, rcond=None)[0]
    return float(params[2]), float(np.sqrt(np.mean((X @ params - z) ** 2)))


def segment_distance(a, b, c, d):
    """Finite line segments with parallel and zero-length fallbacks, one pair per frame."""
    u, v, w = b - a, d - c, a - c

    def dot(x, y):
        return (x * y).sum(-1)

    uu, vv, uv, uw, vw = dot(u, u), dot(v, v), dot(u, v), dot(u, w), dot(v, w)
    det = uu * vv - uv**2
    s = (uv * vw - vv * uw) / np.maximum(det, 1e-18)
    t = (uu * vw - uv * uw) / np.maximum(det, 1e-18)
    interior = (det > 1e-16) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)

    def point(r, x, xx):
        fraction = np.clip(dot(r, x) / np.maximum(xx, 1e-18), 0, 1)
        return norm(r - fraction[:, None] * x)

    return np.minimum.reduce(
        [
            point(w, v, vv),
            point(w + u, v, vv),
            point(-w, u, uu),
            point(v - w, u, uu),
            np.where(interior, norm(w + s[:, None] * u - t[:, None] * v), np.inf),
        ]
    )
