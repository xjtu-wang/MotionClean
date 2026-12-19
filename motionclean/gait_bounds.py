"""Evidence from arbitrary support within a pair of landing samples.

The fitted cycle never alters the input to these tests. Even an unknown
contact schedule cannot supply tensile ground reaction. A nonzero bound
measures how much the sampled COM would have to change to make that true.
It is conditional on the centroid, force basis, friction and gravity.
"""

from __future__ import annotations

import numpy as np

from .core import ranges
from .dynamics import G
from .gait_dynamics import norm
from .lafan_probes import force_distance


def cone_bound(points, dt, *, max_time=0.16):
    """Lower bound from stencils with equal stride on a single intact span.

    For every spacing s, the triangular acceleration average at j is in
    the cone if the true reaction always is. Any point displacement <= e
    changes a second difference by at most 4e. This argument assumes a
    common surface normal and no other support. Values are in metres,
    with NaN at unavailable samples. No extrapolation or gap padding.
    """
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or not 0 < dt < np.inf
        or not 0 < max_time < np.inf
    ):
        raise ValueError("finite 3-D samples and positive time scales required")
    n = len(points)
    lower = np.full(n, np.nan)
    closest = np.full(n, np.nan)
    steps = np.zeros(n, int)
    for s in range(1, min(int(max_time / (2 * dt) + 1e-9), (n - 1) // 2) + 1):
        span = slice(s, n - s)
        accel = ((points[: -2 * s] - points[s:-s]) + (points[2 * s :] - points[s:-s])) / (s * dt) ** 2
        bound = force_distance(accel, True) * G * (dt * s) ** 2 / 4
        update = (bound > lower[span]) | ~np.isfinite(lower[span])
        steps[span][update] = s
        lower[span][update] = bound[update]
        if s == 1:
            closest[span] = bound
    return lower, closest, steps


def pressure(t, q):
    """Use timing, repeated unilateral evidence and low clearance separately.

    The endpoints of a short sequence are permitted to have any measured
    height. Requiring both spikes themselves to look like flight is not
    phase invariant. There must still be an intervening measured lift.
    """
    n = len(q)
    dt = float(t.f["dt"])
    signs = {k: np.zeros(n, bool) for k in ("negative", "spaced", "flat")}
    max_lag = int(0.15 / dt + 1e-9)
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(q).all(1)
    height = t.low
    mag = norm(q)
    for lo, hi in ranges(valid, cut_edges=t.cuts):
        u = q[lo:hi]
        z = u[:, 2]
        h = height[lo:hi]
        off = ~t.contact[lo:hi]
        lifted = off & (h > 0.001) & np.isfinite(h)

        def pairwise(peaks, name, minimum, shape=False):
            for j, start in enumerate(peaks):
                for stop in peaks[j + 1 :]:
                    gap = stop - start
                    if gap > max_lag:
                        break
                    if gap < minimum or not lifted[start : stop + 1].any():
                        continue
                    if shape:
                        v1, v2 = u[start], u[stop]
                        if not (h[start : stop + 1] > 0.001).all():
                            continue
                        if np.linalg.norm(v1 - v2) >= 0.25 * (np.linalg.norm(v1) + np.linalg.norm(v2)):
                            continue
                        mid = u[start + 1 : stop]
                        valley = (mid[:, 2] * z[start] < 0) | (
                            norm(mid) < 0.5 * min(np.linalg.norm(v1), np.linalg.norm(v2))
                        )
                        if not (valley & lifted[start + 1 : stop]).any():
                            continue
                    signs[name][lo + start : lo + stop + 1] = True

        pairwise(np.flatnonzero(z < -0.45), "negative", 1)
        pairwise(np.flatnonzero(abs(z) > 0.45), "spaced", 2, True)
        # This includes a near-ground unresolved interval between a
        # leaving and an arriving foot. Never require every point to
        # lack a contact, since the edge itself may be misidentified.
        for a, b in ranges(np.isfinite(h) & (h > 0.001)):
            if b - a < 2 or (b - a) * dt > 0.42:
                continue
            sl = slice(lo + a, lo + b)
            amp = mag[sl]
            if (
                lifted[a:b].any()
                and np.ptp(h[a:b]) < 0.005
                and np.max(amp) > 0.45
                and np.min(amp) < 0.14
            ):
                signs["flat"][sl] = True
    return signs


def contrast(t, q):
    """Alternative local criteria for ablation. No cycle averaging."""
    n = len(t.keep)
    dt = t.f["dt"]
    valid = t.f["valid"] & (t.f["quality"] == 0)
    out = {k: np.zeros(n, bool) for k in ("active", "horizontal", "wave")}
    eligible = valid & np.isfinite(q).all(1) & np.isfinite(t.low)
    for a, b in ranges(eligible & (t.low > 0.001), cut_edges=t.cuts):
        if b - a < 2 or (b - a) * dt > 0.42:
            continue
        s = slice(a, b)
        free = ~t.contact[s]
        inside = (t.low[s] > 0.010) & free
        if not inside.any():
            continue
        v = q[s]
        f = norm(v)
        z = v[:, 2]
        middle = np.ones(len(z), bool)
        middle[[0, -1]] = False
        for sign in (-1, 1):
            g = (sign * z > 0.18) & inside
            if g.sum() >= 2 and (g & middle).any() and (np.ptp(z[g]) <= 0.1 or g.sum() >= 3):
                out["active"][s] |= free
        raw = (norm(v[:, :2]) > 0.14) & (np.abs(z) < 0.14)
        if (raw & inside).sum() >= 2:
            out["horizontal"][s] |= free
        if ((f > 0.45) & inside).any() and (f < 0.14).any():
            out["wave"][s] |= free
    return out
