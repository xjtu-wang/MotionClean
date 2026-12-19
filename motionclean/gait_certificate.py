"""Conditional lower bounds on the change required in a sampled centroid.

A different mass model cannot be chosen for every point of a stencil.
Every nonnegative combination of the six complete centroid trajectories
with unit total weight is covered by the common-direction calculation.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .core import ranges
from .dynamics import G
from .gait_dynamics import MODELS, norm
from .lafan import load, members
from .segment_model import prior_inputs, segment_geometry


def polar(v, mu):
    """Unit vector in the polar cone, or zero if it cannot supply a witness."""
    if v.shape[-1] != 3 or not np.isfinite(v).all() or not 0 <= mu < np.inf:
        raise ValueError("finite demands and nonnegative friction required")
    t = norm(v[..., :2])
    z = v[..., 2]
    r = np.hypot(t, z)
    outside = (t > mu * z) | (z < 0)
    inward = z + mu * t <= 0
    result = np.zeros(v.shape, float)
    scale = np.hypot(1.0, mu)
    np.divide(v[..., :2], (t * scale)[..., None], where=(t > 0)[..., None], out=result[..., :2])
    result[..., 2] = -mu / scale
    np.divide(v, r[..., None], out=result, where=(inward & (r > 0))[..., None])
    result[~outside] = 0.0
    return result


def common_margin(q, mu):
    """One direction, valid simultaneously under all priors.

    Include the individual supporting directions, the mean and the downward
    normal. This finite search may underestimate the required change.
    Maximizing individually for each model does not certify mixtures.
    """
    if q.ndim != 3 or not len(q):
        raise ValueError("models, samples, three axes expected")
    candidates = polar(np.concatenate([q, q.mean(axis=0, keepdims=True)], axis=0), mu)
    values = np.einsum("dsj,msj->dms", candidates, q)
    signed = np.min(values, axis=1)
    normal = np.maximum(-np.max(q[..., 2], axis=0), 0.0)
    common = np.maximum(normal, np.max(signed, axis=0))
    exact = np.stack([values[i, i] for i in range(len(q))])
    if (common > np.min(exact, axis=0) + 1.0e-10).any():
        raise ArithmeticError("invalid lower bound")
    return common, exact, normal


def envelope(t, tracks, mu=0.60, *, max_time=0.16, basis=None, asymmetric=False):
    """Lower bounds in metres. No selected derivative may cross a raw cut.

    Unequal strides give a nonnegative triangular time average as well.
    The vector displacement bound for that average is 4ε/(left*right)
    where the two spans are measured in seconds. If provided, the affine
    basis tests the entire box of symmetric mass and first moment changes
    using the reference supporting direction.
    """
    dt = float(t.f["dt"])
    if not (
        np.isfinite(dt)
        and 0 < dt
        and 0 < max_time < np.inf
        and np.isfinite(mu)
        and mu >= 0
        and tracks.shape == (len(MODELS), len(t.keep), 3)
    ):
        raise ValueError("expected six complete tracks")
    n = len(t.keep)
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(tracks).all((0, 2))
    np.testing.assert_allclose(tracks[0, valid], t.com[valid], atol=1e-10, rtol=0)
    stats = {k: np.full(n, np.nan) for k in ("reference", "nearest", "common", "vertical", "one_step")}
    steps = np.zeros(n, int)
    right = np.zeros(n, int)
    if basis is not None:
        if basis.ndim != 3 or basis.shape[:2] != (n, 3):
            raise ValueError("invalid affine basis")
        valid = valid & np.isfinite(basis).all((1, 2))
        stats["box"] = np.full(n, np.nan)
    for a, b in ranges(valid, cut_edges=t.cuts):
        max_span = min(int(max_time / dt + 1e-9), b - a - 1)
        for length in range(2, max_span + 1):
            if not asymmetric and length % 2:
                continue
            for u in range(1, length) if asymmetric else [length // 2]:
                v = length - u
                sl = slice(a + u, b - v)
                x = tracks[:, sl]
                q = ((tracks[:, a : b - length] - x) / u + (tracks[:, a + length : b] - x) / v) * (
                    2 / (length * G * dt**2)
                ) + [0.0, 0.0, 1.0]
                lower, exact, z = common_margin(q, mu)
                factor = G * dt**2 * u * v / 4
                change = np.isnan(stats["common"][sl]) | (lower * factor > stats["common"][sl])
                steps[sl][change] = u
                right[sl][change] = v
                for k, d in zip(
                    ("reference", "nearest", "common", "vertical"),
                    (exact[0], np.min(exact, axis=0), lower, z),
                    strict=True,
                ):
                    stats[k][sl] = np.fmax(stats[k][sl], d * factor)
                if length == 2:
                    stats["one_step"][sl] = lower * factor
                if basis is not None:
                    derivative = (
                        (basis[a : b - length] - basis[sl]) / u + (basis[a + length : b] - basis[sl]) / v
                    ) * (2 / (length * G * dt**2))
                    support = np.abs(np.einsum("ni,nik->nk", polar(q[0], mu), derivative)).sum(axis=1)
                    stats["box"][sl] = np.fmax(
                        stats["box"][sl], np.maximum(exact[0] - support, 0) * factor
                    )
    return dict(stats, steps=steps, right=right)


@lru_cache(maxsize=4)
def offsets(archive, name):
    """A pure root translation preserves the offsets between body models."""
    m, _ = load(archive, members(archive)[name])
    body = segment_geometry(m, slice(None))
    outputs = []
    for label in MODELS:
        p, weights, _ = prior_inputs(body, label)
        outputs.append(np.einsum("nkj,k->nj", p, weights / weights.sum()))
    stack = np.asarray(outputs)
    stack -= stack[0:1].copy()
    stack.flags.writeable = False
    return stack


def available(parts, archive, name=None):
    t, s, w, local, derived = parts
    if name is None:
        return derived["tracks"]
    if "tracks" in derived and name.startswith("obstacles"):
        return derived["tracks"]
    shifted = offsets(archive, name) + t.com
    if "tracks" in derived:
        orig = derived["tracks"]
        valid = np.isfinite(orig).all((0, 2))
        np.testing.assert_allclose(shifted[:, valid], orig[:, valid], atol=1e-9, rtol=0)
        return orig
    return shifted
