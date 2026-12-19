"""Fit load histories for a complete gait cycle with fixed end velocities.

Mass priors stay fixed throughout the motion. Fits describe the displacement
and residual force needed under each prior. They never overwrite BVH samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .dynamics import G
from .run_mechanics import DEFAULT
from .segment_model import PRIOR_NAMES, prior_inputs, segment_geometry

MODELS = PRIOR_NAMES[:6]


def mass_tracks(m, t):
    """Compute all models on intact spans. Do not optimize a mass per exchange."""
    tracks = np.full((len(MODELS), len(m.frames), 3), np.nan)
    for a, b in m.pieces(t.f["quality"] != 2, t.cuts):
        body = segment_geometry(m, slice(a, b))
        for i, name in enumerate(MODELS):
            points, mass, _ = prior_inputs(body, name)
            tracks[i, a:b] = np.einsum("nkj,k->nj", points, mass / mass.sum())
    valid = np.isfinite(tracks[0]).all(1)
    np.testing.assert_allclose(tracks[0, valid], t.com[valid], atol=1e-12, rtol=0)
    return tracks


def required(tracks, dt):
    if not np.isfinite(dt) or dt <= 0 or tracks.shape[-1] != 3 or tracks.shape[-2] < 3:
        raise ValueError("positions in metres and positive source step required")
    return np.diff(tracks, 2, axis=-2) / (G * dt**2) + [0.0, 0.0, 1.0]


def norm(x):
    return np.sqrt(np.einsum("...k,...k->...", x, x))


@dataclass(frozen=True)
class Fit:
    offset: np.ndarray
    force: np.ndarray
    applied: np.ndarray
    optimality: np.ndarray

    @property
    def residual(self):
        return norm(self.force - self.applied)


@lru_cache(maxsize=200)
def stencil(n):
    # For n three-point stencils there are n+2 position samples. Pin
    # both samples at each end. Every admissible translation then leaves
    # the net impulse AND its first time moment unchanged by construction.
    if n < 3:
        raise ValueError("need at least three acceleration samples")
    D = np.diff(np.eye(n + 2), 2, axis=0)[:, 2:-2].copy()
    D.flags.writeable = False
    return D


def reconstruct(q, cap, dt, *, position=0.003, force=0.14, iterations=None):
    """Penalized fit under a capped circular cone at every observed instant.

    q is normalized by body weight. For d in units of g*dt² minimize
    ||dist(q+Dd,K)||² + alpha² ||d||². K is the product of the admissible
    force cones (the origin in flight). The derivative of half the squared
    distance is the projection residual, with Lipschitz constant one.
    The largest singular value of D is at most four. Use a fixed iteration
    budget for a reproducible witness and report the final gradient norm.
    A failed fit is not a proof of infeasibility.
    """
    q = np.asarray(q, float)
    cap = np.asarray(cap, float)
    if (
        q.ndim < 2
        or q.shape[-1] != 3
        or not np.isfinite(q).all()
        or not np.isfinite(cap).all()
        or np.any(cap < 0)
    ):
        raise ValueError("nonfinite motion or invalid load bound")
    if not np.isfinite([dt, position, force]).all() or min(dt, position, force) <= 0:
        raise ValueError("finite positive scale required")
    D = stencil(q.shape[-2])
    bound = np.broadcast_to(cap, q.shape[:-1])
    step = G * dt**2
    alpha = force * step / position
    lip = 16 + alpha**2
    beta = (np.sqrt(lip) - alpha) / (np.sqrt(lip) + alpha)
    if iterations is None:
        iterations = min(2500, max(30, int(np.ceil(12 * np.sqrt(lip) / alpha))))
    if iterations < 1:
        raise ValueError("iteration budget")

    def evaluate(u):
        f = q + D @ u
        # The same circular friction law as run_mechanics.force_projection.
        normal = f[..., 2]
        tangent = np.hypot(f[..., 0], f[..., 1])
        mu = DEFAULT.mu
        z = np.clip(
            np.where(tangent <= mu * normal, normal, (mu * tangent + normal) / (1 + mu**2)), 0, bound
        )
        s = np.minimum(1.0, mu * z / np.maximum(tangent, 1e-30))
        applied = np.stack((f[..., 0] * s, f[..., 1] * s, z), axis=-1)
        grad = D.T @ (f - applied) + alpha**2 * u
        return f, applied, grad

    x = np.zeros((*q.shape[:-2], D.shape[1], 3))
    y = x
    for _ in range(iterations):
        _, _, grad = evaluate(y)
        new = y - grad / lip
        y = new + beta * (new - x)
        x = new
    f, applied, grad = evaluate(x)
    err = norm(grad).max(axis=-1)
    return Fit(x * step, f, applied, err)


def summary(q, cap, dt, **settings):
    ans = reconstruct(q, cap, dt, **settings)
    resid = ans.residual
    off = norm(ans.offset) * 1000
    n = q.shape[-2]
    miss = ans.force - ans.applied
    return dict(
        force_peak=resid.max(-1),
        force_rms=np.sqrt(np.mean(resid**2, axis=-1)),
        corr_peak=off.max(-1),
        corr_rms=np.sqrt(np.sum(off**2, axis=-1) / n),
        impulse=norm(miss.mean(-2)),
        first_moment=norm(np.mean(miss * np.linspace(-1, 1, n)[:, None], axis=-2)),
        optimality=ans.optimality,
    )
