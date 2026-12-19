"""Local counterevidence for candidate strides, including frames inherited from CJH.

Slow points are measured in world coordinates before requiring any contact.
A sustained height inconsistency is a review, not a claim of a physical stair.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import ranges
from .gait_cycles import Stance
from .gait_dynamics import norm, required
from .virtual_foot import foot_ids


def foot_stops(t):
    """Estimate slow toe placements before filtering by contact or plane.

    Speeds in the source trace are computed in intact A intervals.
    Do not invent a landing on the ground when its height is missing.
    """
    f = t.f
    dt = float(f["dt"])
    valid = f["valid"] & (f["quality"] == 0) & (f["span"] >= 0)
    stops = []
    for j, k in enumerate(foot_ids(f)):
        points = f["sites"][:, k]
        ok = valid & np.isfinite(points).all(1) & (f["speed"][:, k] <= 0.27)
        for a, b in ranges(ok, cut_edges=f["cut_edges"]):
            if b - a < 2 or (b - a) * dt < 0.05 - 1e-8:
                continue
            p = points[a:b]
            drift = float(norm(np.ptp(p[:, :2], axis=0)))
            if drift > 0.055 or np.ptp(p[:, 2]) > 0.035:
                continue
            stops.append(Stance(a, b, j + 1, float(np.median(p[:, 2])), len(p), drift))
    return sorted(stops, key=lambda u: (u.start, u.end, u.side))


def terrain_watch(t, limit=0.020, *, stops=None):
    """A-B-A does not imply level ground. Also check the middle placement.

    Protect the bracket between the last stable sample and the next one
    even when the terrain estimator has already refused the central stance.
    Allow this review to approach both sides of a level cut but never cross
    a source/A boundary. Both sides use only raw toe coordinates.
    """
    stops = foot_stops(t) if stops is None else stops
    dt = float(t.f["dt"])
    pad = max(1, round(0.055 / dt))
    ok = t.f["valid"] & (t.f["quality"] == 0) & (t.f["span"] >= 0)
    active = np.zeros(len(ok), bool)
    off = active.copy()
    ramp = active.copy()
    chain = []
    for p in stops:
        if chain:
            prev = chain[-1]
            if (
                prev.side == p.side
                or (p.start - prev.end) * dt > 0.42
                or p.start < prev.end - pad
                or t.f["cut_edges"][prev.end : p.start + 1].any()
                or not ok[prev.end : p.start].all()
            ):
                chain = []
        if chain:
            prev = chain[-1]
            if abs(p.height - prev.height) > limit + 1e-9:
                active[max(prev.start, prev.end - pad) : min(p.end, p.start + pad)] = True
            if len(chain) >= 2:
                u = chain[-2]
                if min(abs(prev.height - u.height), abs(prev.height - p.height)) > limit + 1e-9:
                    active[prev.start : prev.end] = True
            # Protect a sustained bias only when both feet independently
            # support it, or both sides of the local elevation are visible.
            offsets = [x.height - np.median(t.f["plane"][x.start : x.end]) for x in (prev, p)]
            if (
                np.isfinite(offsets).all()
                and min(np.abs(offsets)) > limit + 1e-9
                and np.prod(offsets) > 0
            ):
                off[prev.start : p.end] = True
        chain.append(p)
        if len(chain) >= 4:
            a, b, c, d = chain[-4:]
            left, right = c.height - a.height, d.height - b.height
            if left * right > 0 and min(abs(left), abs(right)) > limit + 1e-9:
                ramp[a.end - 1 : d.start + 1] = True
    return dict(bracket=active, altitude=off, ramp=ramp)


@dataclass(frozen=True)
class Probe:
    a: int
    b: int
    observed: bool
    hard: bool
    hovering: bool
    oscillation: bool
    bias: bool
    force: float
    z_peak: float
    h_peak: float
    variation: float
    opposing: float
    clearance: float
    inner: int


def inspect(c, h, dt, *, height=0.005):
    """Per-axis changes before integration, at multiple lags in physical time."""
    if not np.isfinite(c).all() or not np.isfinite(h).all() or len(c) != len(h) + 2 or not len(h):
        raise ValueError("finite bounded phase")
    q = required(c, dt)
    ix = np.flatnonzero(h > height)
    if not len(ix):
        return False, False, False, False, np.nan, np.nan, np.nan, np.nan, np.nan, float(h.max()), 0
    v = q[ix]
    z = v[:, 2]
    xy = v[:, :2]
    tang = norm(xy)
    peak = norm(v).max()
    average = norm(xy.mean(0))
    variation = norm(xy - xy.mean(0)).max()
    # A measured force pulse can reverse over several frames and contain
    # near-zero samples in between. Bound the smaller of the two magnitudes.
    opposing = 0.0
    for lag in range(1, min(len(ix), round(0.068 / dt) + 1)):
        near = ix[lag:] - ix[:-lag] <= round(0.068 / dt)
        u, w = xy[:-lag], xy[lag:]
        match = near & (np.sum(u * w, axis=-1) < -0.7 * tang[:-lag] * tang[lag:])
        if match.any():
            opposing = max(opposing, np.minimum(tang[:-lag], tang[lag:])[match].max())
    high = h > 0.010
    inside = high & np.r_[False, high[:-1]] & np.r_[high[1:], False]
    # Include a lone high sample in the quantitative diagnostics.
    hard = bool(inside.any() and norm(q[inside]).max() > 0.50)
    vertical = bool(z.mean() > 0.62 or (high.any() and np.abs(q[high, 2]).max() > 0.8))
    bias = bool(
        average > 0.18
        and (variation <= 0.10 or (len(ix) >= 2 and tang.min() > 0.15 and variation < 0.55 * average))
    )
    return (
        hard,
        vertical,
        opposing > 0.22,
        bias,
        float(peak),
        float(np.abs(z).max()),
        float(average),
        float(variation),
        float(opposing),
        float(h.max()),
        int(inside.sum()),
    )


def airborne(t):
    """Also inspect swing intervals missed by the full-stride enumeration."""
    f = t.f
    dt = float(f["dt"])
    # Use the two disjoint parts of a level change, not a flight across it.
    flags = {k: np.zeros(len(t.side), bool) for k in ("hard", "hover", "opposite", "bias", "unknown")}
    events = []
    for a, b in ranges(~t.contact, cut_edges=t.cuts):
        sl = slice(a - 1, b + 1)
        if not a or b == len(t.side) or t.cuts[a] or t.cuts[b] or (b - a) * dt > 0.35 + 1e-9:
            continue
        if (int(t.side[a - 1]), int(t.side[b])) not in ((1, 2), (2, 1)):
            continue
        if not np.isfinite(t.z[sl]).all() or not np.isfinite(t.com[sl]).all():
            flags["unknown"][a:b] = True
            continue
        p = Probe(a, b, True, *inspect(t.com[sl], t.low[a:b], dt))
        events.append(p)
        flags["hard"][a:b] = p.hard
        flags["hover"][a:b] = p.hovering
        flags["opposite"][a:b] = p.oscillation
        flags["bias"][a:b] = p.bias
    return flags, events


def expanded(t, alert, *, height=0.003):
    """Include ambiguous contact tails only next to an observed conflict."""
    out = alert.copy()
    dt = float(t.f["dt"])
    depth = max(1, round(0.042 / dt))
    for a, b in ranges(alert, cut_edges=t.cuts):
        for i in range(a - 1, max(-1, a - 1 - depth), -1):
            if t.cuts[i + 1] or not t.low[i] > height:
                break
            out[i] = True
        for i in range(b, min(len(out), b + depth)):
            if t.cuts[i] or not t.low[i] > height:
                break
            out[i] = True
    return out


def variants(t, s):
    from .run_gait import VOTES, coverage

    base = s.masks["base"]
    f = s.flags
    level = terrain_watch(t)
    motion, events = airborne(t)
    surface = f["height"] | level["bracket"] | level["altitude"] | level["ramp"]
    hazard = motion["hover"] | motion["opposite"] | motion["bias"] | motion["hard"] | motion["unknown"]
    fit = f["fit"] >= VOTES
    # Keep the original MPE envelope and add independent evidence.
    guard = surface | hazard
    conservative = coverage(s.masks["ME"] & base & ~guard, (s.masks["MPE"] & ~base) & ~guard, t.cuts)

    # A separate research arm allows a mismatch with a preset acceleration
    # magnitude if the stride fit succeeds and no local violation is found.
    def admit(allow, forbid):
        return coverage(base & ~forbid, allow & ~forbid, t.cuts)

    edge = expanded(t, hazard)
    common = guard | f["risk"]
    reachable = fit & ~f["unassigned"]
    controls = dict(
        watched=conservative,
        protected=admit(reachable, common | edge),
        broad=admit(fit, guard | edge),
        layer=admit(reachable, common),
        raw=admit(fit, guard),
        no_terrain=admit(reachable, hazard | f["risk"]),
        no_force=admit(reachable, surface),
        no_lag=admit(
            reachable,
            surface | motion["unknown"] | motion["hover"] | motion["hard"] | motion["bias"] | f["risk"],
        ),
        no_bias=admit(
            reachable,
            surface
            | motion["unknown"]
            | motion["hover"]
            | motion["hard"]
            | motion["opposite"]
            | f["risk"],
        ),
        no_hover=admit(
            reachable,
            surface
            | motion["unknown"]
            | motion["hard"]
            | motion["opposite"]
            | motion["bias"]
            | f["risk"],
        ),
        no_interior=admit(
            reachable,
            surface
            | motion["unknown"]
            | motion["hover"]
            | motion["opposite"]
            | motion["bias"]
            | f["risk"],
        ),
        surface=base & ~surface,
        load=base & ~hazard,
    )
    for m in controls.values():
        if np.any(m & ~base & ~f["seen"]):
            raise ValueError("unobserved period")
    return controls, dict(**level, **motion, geometry=surface, force=hazard, edge=edge), events
