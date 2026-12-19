"""Threshold certificates for flat contact points with identical Coulomb cones.

No orientation-dependent friction pyramid. A feasible force field proves an
upper bound; a vector in the dual cone proves a lower bound. These bounds
classify ONE threshold without claiming the optimizer itself is identified.
The demanding input and the candidate contact geometry remain hypotheses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dynamics import Contact, G
from .wrench_review import solve_wrench


@dataclass(frozen=True)
class Bounds:
    lower: np.ndarray
    upper: np.ndarray
    iterations: np.ndarray
    limit: float

    @property
    def conflict(self):
        return self.lower > self.limit

    @property
    def compatible(self):
        return self.upper <= self.limit

    @property
    def unknown(self):
        return ~(self.compatible | self.conflict)


def _project(force, mu):
    """Independent projection for each point onto the *continuous* cone."""
    xy = force[..., :2]
    t = np.linalg.norm(xy, axis=-1)
    a = force[..., 2]
    z = np.maximum(0, np.maximum(a, (a + mu * t) / (1 + mu * mu)))
    out = np.empty_like(force)
    out[..., :2] = xy * np.minimum(1, mu * z / np.maximum(t, 1e-30))[..., None]
    out[..., 2] = z
    return out


def _residual(u, r, b):
    a = u.sum(1) - b[:, :3]
    t = np.cross(r, u).sum(1) - b[:, 3:]
    return np.concatenate((a, t), axis=1)


def _adjoint(r, e):
    return e[:, None, :3] + np.cross(e[:, None, 3:], r)


def _certify(u, r, b, mu):
    e = _residual(u, r, b)
    grad = _adjoint(r, e)
    # Adding s to the dual force's vertical component increases the
    # directional derivative of every unit-normal ray by exactly s.
    s = np.max(mu * np.linalg.norm(grad[:, :, :2], axis=2) - grad[:, :, 2], axis=1)
    eps = 1e-12 * (1 + np.linalg.norm(b, axis=1) + np.abs(u).sum((1, 2)) * (1 + np.abs(r).max((1, 2))))
    dual = e.copy()
    dual[:, 2] += np.maximum(0, s + eps)
    dual /= np.maximum(1e-20, np.linalg.norm(dual, axis=1))[:, None] * (1 + 1e-12)
    low = np.maximum(0, -np.einsum("ij,ij->i", b, dual) - eps)
    high = np.linalg.norm(e, axis=1) + eps
    return low, high, e


def _resolve(r, b, mu, limit, steps):
    n, k, _ = r.shape
    lo = np.zeros(n)
    hi = np.full(n, np.inf)
    it = np.zeros(n, np.int32)
    eids = np.arange(n)
    # ||A||² <= sum_i ||[I; r_i cross]||². The initial iterate equally
    # distributes the best force-only solution; no point has a minimum load.
    inv = (1 / (k + np.square(r).sum((1, 2))))[:, None, None]
    u = np.repeat(_project(b[:, :3], mu)[:, None, :] / k, k, axis=1)
    prev = u
    accel = 1.0
    for i in range(steps + 1):
        lower, upper, e = _certify(u, r, b, mu)
        lo[eids] = np.maximum(lo[eids], lower)
        hi[eids] = np.minimum(hi[eids], upper)
        it[eids] = i
        pending = (lo[eids] <= limit) & (hi[eids] > limit)
        if not pending.any() or i == steps:
            break
        eids = eids[pending]
        r, b, inv = r[pending], b[pending], inv[pending]
        u, prev = u[pending], prev[pending]
        nxt = (1 + np.sqrt(1 + 4 * accel**2)) * 0.5
        y = u + (accel - 1) / nxt * (u - prev)
        accel = nxt
        grad = _adjoint(r, _residual(y, r, b))
        prev, u = u, _project(y - inv * grad, mu)
    if (lo > hi + 1e-11).any():
        raise ArithmeticError("inconsistent primal/dual bounds")
    return lo, hi, it


def certify(com, acc, ldot, points, live, height, *, limit=0.14, mu=0.6, steps=100, fallback=True):
    """Classify a batch on a common horizontal plane. Input points are already on it."""
    n = len(com)
    h = np.broadcast_to(height, (n,))
    if (
        com.shape != (n, 3)
        or acc.shape != (n, 3)
        or np.shape(ldot) != (n, 3)
        or points.shape != (*live.shape, 3)
        or live.ndim != 2
        or len(live) != n
        or live.dtype.kind != "b"
        or np.min(h, initial=1) <= 0
        or mu < 0
        or limit < 0
        or type(steps) is not int
        or steps < 0
        or not all(np.isfinite(x).all() for x in (h, com, acc, ldot, points[live], mu, limit))
    ):
        raise ValueError("require finite dynamics, angular change, mask and admitted contacts")
    b = np.column_stack((acc / G + [0, 0, 1], ldot / (G * h[:, None])))
    lo = np.zeros(n)
    hi = np.full(n, np.inf)
    it = np.zeros(n, np.int32)
    count = live.sum(1)
    for k in np.unique(count):
        ids = np.flatnonzero(count == k)
        if not k:
            # With no contact, both force and angular change must vanish.
            d = np.linalg.norm(b[ids], axis=1)
            lo[ids] = np.maximum(0, d - 1e-12)
            hi[ids] = d + 1e-12
            continue
        p = points[ids][live[ids]].reshape(len(ids), k, 3)
        if np.max(np.ptp(p[:, :, 2], axis=1), initial=0) > 1e-10:
            raise ValueError("points must be projected to one test plane")
        r = (p - com[ids, None, :]) / h[ids, None, None]
        lo[ids], hi[ids], it[ids] = _resolve(r, b[ids], mu, limit, steps)
    if fallback:
        for i in np.flatnonzero((lo <= limit) & (hi > limit)):
            pts = [Contact(point, mu=mu) for point in points[i, live[i]]]
            z = solve_wrench(com[i], acc[i], ldot[i], pts, h[i], tolerance=1e-7, max_iter=60)
            it[i] = steps + 1
            if z.get("upper_bound") is not None and z.get("lower_bound") is not None:
                hi[i] = min(hi[i], z["upper_bound"])
                lo[i] = max(lo[i], z["lower_bound"])
    if (lo > hi + 1e-10).any() or not np.isfinite(hi).all():
        raise ArithmeticError("invalid residual interval")
    return Bounds(lo, hi, it, limit)


def required_cop(com, acc, ldot, plane, *, minimum_load=0.10):
    """Intersection forced by roll and pitch for the specified net force.

    No division for unloaded frames. Yaw and friction remain separate checks.
    """
    if np.shape(ldot) != com.shape or com.shape != acc.shape or com.shape != (len(com), 3):
        raise ValueError("missing angular change or COM")
    if not np.isfinite(minimum_load) or minimum_load < 0:
        raise ValueError("invalid minimum load")
    f = acc + [0, 0, G]
    plane = np.broadcast_to(plane, (len(f),))
    out = np.full((len(f), 2), np.nan)
    good = (
        (f[:, 2] > minimum_load * G)
        & np.isfinite(f).all(1)
        & np.isfinite(com).all(1)
        & np.isfinite(ldot).all(1)
        & np.isfinite(plane)
    )
    y = ldot[good][:, [1, 0]] * [-1, 1] + (plane[good] - com[good, 2])[:, None] * f[good, :2]
    out[good] = com[good, :2] + y / f[good, 2:3]
    return out


def cop_distance(cop, points, live):
    """Unsigned distance OUTSIDE the 2-D convex hull, supporting points/lines as well."""
    if (
        live.dtype.kind != "b"
        or live.ndim != 2
        or points.ndim != 3
        or points.shape[2] < 2
        or points.shape[:2] != live.shape
        or cop.shape != (len(live), 2)
        or not np.isfinite(points[live]).all()
    ):
        raise ValueError("unknown active contact or invalid dimensions")
    out = np.full(len(live), np.nan)
    count = live.sum(1)
    for k in np.unique(count):
        ids = np.flatnonzero((count == k) & np.isfinite(cop).all(1))
        if not k or not len(ids):
            continue
        xy = points[ids][live[ids]][:, :2].reshape(len(ids), k, 2) - cop[ids, None, :]
        if k == 1:
            out[ids] = np.linalg.norm(xy[:, 0], axis=1)
            continue
        # A point lies strictly inside the convex hull if the contact
        # vectors are in no closed half-plane through the query. Collinear
        # and boundary cases are handled by the edge distance itself.
        angle = np.sort(np.arctan2(xy[:, :, 1], xy[:, :, 0]), axis=1)
        gap = np.diff(np.column_stack((angle, angle[:, 0] + 2 * np.pi)), axis=1)
        inside = gap.max(1) < np.pi - 1e-12
        a, b = np.triu_indices(k, 1)
        start = xy[:, a]
        delta = xy[:, b] - start
        step = np.clip(
            -np.sum(start * delta, axis=2) / np.maximum(1e-24, np.square(delta).sum(2)), 0.0, 1.0
        )
        distance = np.linalg.norm(start + step[:, :, None] * delta, axis=2).min(1)
        out[ids] = np.where(inside, 0, distance)
    return out
