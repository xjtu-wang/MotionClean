"""Phase-specific bounds on the vertical force behind a sampled COM path.

Time in this module is in samples. Force is expressed in body weights.
For one frame interval let L=integral (1-u)f(u)du, R=integral u f(u)du.
The centered difference at i requires R[i-1]+L[i]. These moments depend
on one common profile. Choosing them independently can accept an impossible
trajectory. No force at an exact instant can be inferred from this identity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from .dynamics import G

LOAD = 4.0


def _aligned(demand, windows, cap):
    q = np.asarray(demand, float)
    w = np.asarray(windows, float)
    if q.ndim == 0 or q.shape[-1] == 0 or w.shape != (*q.shape[:-1], q.shape[-1] + 1, 2):
        raise ValueError("n demands require n+1 adjacent contact intervals")
    if not np.isfinite(q).all() or not np.isfinite(w).all() or not 0 < cap < np.inf:
        raise ValueError("finite observations and positive cap required")
    if (w < 0).any() or (w > 1).any() or (w[..., 0] > w[..., 1]).any():
        raise ValueError("nonempty or zero-length interval inside each sample step")
    return q, np.moveaxis(w[..., 0], -1, 0), np.moveaxis(w[..., 1], -1, 0)


def _possible(q, a, b, cap, error):
    # Each feasible incoming R fills an interval, by convexity. The ratio
    # u/(1-u) increases with u. Given L, filling the earliest allowed time
    # with f=cap minimizes R. Filling the latest time maximizes R.
    hi = 0.5 * cap * (b[0] ** 2 - a[0] ** 2)
    lo = np.zeros_like(hi)
    ok = np.ones_like(hi, dtype=bool)
    for i, mid in enumerate(np.moveaxis(q, -1, 0), 1):
        x, y = a[i], b[i]
        size = 0.5 * cap * ((1 - x) ** 2 - (1 - y) ** 2)
        least = np.maximum(0.0, mid - hi - error)
        most = np.minimum(size, mid - lo + error)
        ok &= least <= most + 1e-10
        front = 1 - np.sqrt(np.maximum(0.0, (1 - x) ** 2 - 2 * np.minimum(least, size) / cap))
        back = 1 - np.sqrt(np.maximum(0.0, (1 - y) ** 2 + 2 * np.maximum(most, 0.0) / cap))
        lo = 0.5 * cap * (front**2 - x**2)
        hi = 0.5 * cap * (y**2 - back**2)
    return ok


def possible(demand, windows, *, cap=LOAD, error=0.0):
    """Existence of a bounded nonnegative load, free initial and final velocity."""
    if not np.isfinite(error) or error < 0:
        raise ValueError("nonnegative tolerance required")
    q, a, b = _aligned(demand, windows, cap)
    return _possible(q, a, b, cap, error)


def necessary(demand, windows, dt, *, cap=LOAD):
    """Lower bound in metres on the maximum sample error, not the optimum.

    A vertical error <=epsilon changes any second difference by <=4epsilon.
    The relaxed problem allows independent errors at successive samples.
    """
    if not 0 < dt < np.inf:
        raise ValueError("invalid clock")
    q, a, b = _aligned(demand, windows, cap)
    lo = np.zeros(q.shape[:-1])
    hi = np.where(_possible(q, a, b, cap, 0.0), 0.0, np.max(abs(q), axis=-1))
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        ok = _possible(q, a, b, cap, mid)
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return lo * G * dt**2 / 4


def brackets(active, tail):
    """Hold contact between samples. Vary its possible extension toward a gap."""
    contact = np.asarray(active)
    if contact.dtype != bool or contact.shape[-1] < 3 or not 0 <= tail <= 1:
        raise ValueError("boolean support samples with tail in [0,1]")
    a, b = contact[..., :-1], contact[..., 1:]
    return np.stack((np.where(~a & b, 1 - tail, 0.0), np.where(b, 1.0, np.where(a, tail, 0.0))), axis=-1)


def phase_windows(count, stride, stance, phase):
    """Exact support windows for the analytic periodic test, beginning at zero."""
    if count < 1 or not 1 <= stance <= stride - 1 or not 0 <= phase < 1:
        raise ValueError("stride or phase")
    j = np.arange(count)
    previous = np.floor((j + 1 - phase) / stride) * stride + phase
    # At integer touchdown, the preceding interval has zero measure.
    return np.clip(np.column_stack((previous - j, previous + stance - j)), 0.0, 1.0)


def shape_matrix(stride, stance, phase, subdivisions=6):
    """Integrate products of periodic tent functions and linear basis hats."""
    if not 0 <= phase < 1 or not 1 <= stance <= stride - 1 or subdivisions < 1:
        raise ValueError("invalid period")
    end = phase + stance
    grid = np.r_[phase, np.arange(1, stance + int(phase > 0)), end]
    knots = np.r_[
        np.concatenate(
            [np.linspace(a, b, subdivisions, endpoint=False) for a, b in zip(grid, grid[1:])]
        ),
        end,
    ]
    mid = np.arange(stride)

    def kernel(x):
        distance = abs(x - mid)
        return np.maximum(0, 1 - np.minimum(distance, stride - distance))

    matrix = np.zeros((stride, len(knots)))
    for k, (a, b) in enumerate(zip(knots, knots[1:])):
        # No kernel changes slope inside one cell. Simpson is exact.
        weight = (b - a) / 6
        center = kernel((a + b) / 2)
        matrix[:, k] += weight * (kernel(a) + 2 * center)
        matrix[:, k + 1] += weight * (kernel(b) + 2 * center)
    return knots, matrix


@dataclass(frozen=True)
class Witness:
    knots: np.ndarray
    force: np.ndarray
    error: np.ndarray
    mismatch: float


def witness(positions, dt, stance, phase, *, subdivisions=6, cap=LOAD):
    """Find a physical vertical profile and a sufficient position correction.

    The bound is conditional on the specified foot schedule and periodicity.
    Initial vertical speed is free. A solution is a witness for vertical
    momentum only and says nothing about COP, torques or other sources.
    """
    z = np.asarray(positions, float)
    if z.ndim != 1 or not np.isfinite(z).all() or not 0 < dt < np.inf or not 0 < cap < np.inf:
        raise ValueError("invalid position or force assumptions")
    stride = len(z)
    knots, M = shape_matrix(stride, stance, phase, subdivisions)
    A = M[:, 1:-1]
    n = A.shape[-1]
    D = np.roll(np.eye(stride), 1, axis=1) + np.roll(np.eye(stride), -1, axis=1) - 2 * np.eye(stride)
    scale = G * dt**2
    q = D @ (z - z[0]) / scale + 1
    # Optimize maximum coordinate error in g*dt² units. Infinite-dimensional
    # forces are restricted here to continuous affine elements, zero at ends.
    lhs = np.column_stack((A, -D, np.zeros(stride)))
    inequality = np.column_stack(
        (np.zeros((2 * stride, n)), np.vstack((np.eye(stride), -np.eye(stride))), -np.ones(2 * stride))
    )
    options = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}
    out = linprog(
        np.r_[np.zeros(n + stride), 1.0],
        A_ub=inequality,
        b_ub=np.zeros(2 * stride),
        A_eq=lhs,
        b_eq=q,
        bounds=[(0, cap)] * n + [(None, None)] * stride + [(0, None)],
        method="highs",
        options=options,
    )
    if not out.success:
        raise ValueError("no periodic witness for the assumed loading cap")
    delta = out.x[n:-1]
    need = q + D @ delta
    # Re-solve for smallest peak load at fixed correction.
    peak = linprog(
        np.r_[np.zeros(n), 1.0],
        A_ub=np.column_stack((np.eye(n), -np.ones(n))),
        b_ub=np.zeros(n),
        A_eq=np.column_stack((A, np.zeros(stride))),
        b_eq=need,
        bounds=(0, cap),
        method="highs",
        options=options,
    )
    weights = peak.x[:n] if peak.success else out.x[:n]
    force = np.r_[0.0, weights, 0.0]
    mismatch = np.max(abs(M @ force - need))
    if force.min() < -1e-8 or force.max() > cap + 1e-8 or mismatch > 1e-7:
        raise ArithmeticError("inconsistent pressure witness")
    return Witness(knots, force, delta * scale, float(mismatch))


def double_integral(grid, values, sample, period, dt):
    """Position of periodic acceleration g*(f-1) at arbitrary sample times.

    f is zero outside the supplied profile in one period. Time units are
    samples. Choose velocity for zero net displacement, up to a vertical
    translation. This verification does not use a tent matrix.
    """
    x = np.asarray(grid, float)
    f = np.asarray(values, float)
    if (
        not np.isfinite(x).all()
        or not np.isfinite(f).all()
        or len(f) < 2
        or f.shape != x.shape
        or np.any(np.diff(x) <= 0)
        or x[0] < 0
        or x[-1] > period
    ):
        raise ValueError("ordered force knots required")
    width = np.diff(x)
    if abs(np.sum(width * (f[:-1] + f[1:]) / 2) - period) > 1e-7:
        raise ValueError("unbalanced period")

    def integral(u):
        past = np.asarray(u)[..., None] - x[:-1]
        a = np.clip(past, 0, width)
        slope = np.diff(f) / width
        impulse = f[:-1] * a + slope * a * a / 2
        moment = f[:-1] * a * a / 2 + slope * a**3 / 3
        return (past * impulse - moment).sum(-1) - u * u / 2

    v = -integral(float(period)) / period
    time = np.remainder(np.asarray(sample, float), period)
    return G * dt**2 * (v * time + integral(time))
