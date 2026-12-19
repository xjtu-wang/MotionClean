"""Nearby pose check on an already frozen gap. An alternative fit is not ground truth."""

from __future__ import annotations

import numpy as np

from .core import ranges
from .geometry import velocity
from .shallow_audit import landmarks

WINDOWS = (0.4, 0.6)


def local_fit(p, tip, r, plane, ids, a, b):
    """A separate fit of the ankle-local axis and distance on eligible neighbours."""
    if len(ids) < 3:
        return None
    up = np.median(r[ids, 2, :], axis=0)
    norm = np.linalg.norm(up)
    if not np.isfinite(norm) or norm < 1e-6:
        return None
    up /= norm
    front = np.median(np.einsum("ni,nij->nj", tip[ids] - p[ids], r[ids]), axis=0)
    front -= up * (up @ front)
    norm = np.linalg.norm(front)
    if not np.isfinite(norm) or norm < 1e-6:
        return None
    front /= norm
    height = np.median(p[ids, 2] - tip[ids, 2])
    offset = p[a:b, 2] + r[a:b, 2, :] @ (-height * up - 0.04 * front) - plane[a:b]
    return offset if np.isfinite(offset).all() else None


def nearby(m, d, x, *, seconds=WINDOWS):
    """Refit only the extra interval. The strict parent, geometry and gates stay frozen.

    The upright fit excludes the gap and the nearest 65 ms. Stationarity speeds
    use the same smoothed derivative as the calibrated heel in the intact piece.
    A flank can supply enough poses on its own. Report whether both did.
    """
    if not seconds or any(not np.isfinite(w) or w <= 0.065 for w in seconds):
        raise ValueError("invalid local horizon")
    extra = x["bridge"] & ~x["screened"]
    decisions = {w: x["screened"].copy() for w in seconds}
    if not extra.any():
        return decisions, []
    cuts = x["cuts"]
    plane = d["plane"]
    points = landmarks(m)
    speeds = np.full((len(plane), 2), np.inf)
    start = np.zeros(len(plane), int)
    stop = start.copy()
    for a, b in m.pieces((d["quality"] != 2) & np.isfinite(plane), cuts):
        start[a:b], stop[a:b] = a, b
        if b - a >= 3:
            v = velocity(m.xyz[a:b, points], m.time[a:b])
            speeds[a:b] = np.linalg.norm(v, axis=-1).max(2)
    sites = []
    for k, (ankle, toe) in enumerate(points):
        p, tip = m.xyz[:, ankle], m.xyz[:, toe]
        h = p[:, 2] - tip[:, 2]
        stable = (speeds[:, k] < 0.12) & (abs(tip[:, 2] - plane) < 0.025) & (h > 0.045) & (h < 0.105)
        sites.append((p, tip, m.world[:, ankle], stable))
    near = x["on"] & x["anchor"] & (x["offset"] >= -0.020) & (x["offset"] <= 0.010)
    pad = round(0.065 / m.dt)
    result = []
    for a, b in ranges(extra, cut_edges=cuts):
        if start[a] >= a or stop[a] <= b:
            raise ValueError("unbounded new interval")
        for w in seconds:
            radius = round(w / m.dt)
            ids = np.r_[
                max(a - radius, start[a]) : max(a - pad, start[a]),
                min(b + pad, stop[a]) : min(b + radius, stop[a]),
            ]
            choices = []
            for k in np.flatnonzero(near[a:b].all(0)):
                p, tip, r, stable = sites[k]
                obs = ids[stable[ids]]
                z = local_fit(p, tip, r, plane, obs, a, b)
                if z is None:
                    continue
                ok = bool((z >= -0.020).all() and (z <= 0.010).all())
                choices.append(
                    (
                        ok,
                        int(len(obs)),
                        int((obs < a).sum()),
                        int((obs >= b).sum()),
                        int(k),
                        round(float(z.min() * 1000), 6),
                        round(float(z.max() * 1000), 6),
                    )
                )
            best = max(choices) if choices else (False, 0, 0, 0, -1, "", "")
            if best[0]:
                decisions[w][a:b] = True
            result.append(
                dict(
                    start=a,
                    end=b,
                    horizon_ms=round(w * 1000),
                    frames=b - a,
                    assessed=int(bool(choices)),
                    kept=int(best[0]),
                    samples=best[1],
                    before=best[2],
                    after=best[3],
                    side=best[4],
                    min_mm=best[5],
                    max_mm=best[6],
                )
            )
    return decisions, result
