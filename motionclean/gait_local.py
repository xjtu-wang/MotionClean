"""Independent local force and elevation tests for the stride experiment.

All checks on raw samples use the A cuts, validity and applicable level
boundaries. The cycle fit cannot set any of these flags to False.
"""

from __future__ import annotations

import numpy as np

from .core import ranges
from .gait_dynamics import norm, required
from .gait_guard import foot_stops, terrain_watch
from .run_gait import VOTES, coverage


def repeated(x, n):
    """Every member of a run with >= n True values, without padding inputs."""
    m = np.zeros(len(x), bool)
    if n <= 0:
        raise ValueError("minimum length")
    if len(x) >= n:
        runs = np.lib.stride_tricks.sliding_window_view(x, n).all(1)
        for i in range(n):
            m[i : i + len(runs)] |= runs
    return m


def pulses(q, dt, *, normal=0.14, limit=0.14):
    """Horizontal load with little normal support, including delayed cancellation.

    A nonadhesive support cannot provide arbitrarily large shear with
    vanishing normal force. Report nearby repeats even when they alternate
    or have intervening quiet samples. No division by near-zero force.
    """
    q = np.asarray(q, float)
    if q.shape != (len(q), 3) or not np.isfinite(q).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("finite force samples")
    shear = norm(q[:, :2])
    small = np.abs(q[:, 2]) <= normal
    hot = (shear > limit) & small
    flagged = np.zeros_like(hot)
    # All intervening samples need small vertical demand too. Pairing
    # cannot cross a period of measured upward acceleration.
    for a, b in ranges(small):
        where = np.flatnonzero(hot[a:b])
        for i, j in zip(where, where[1:]):
            if (j - i) * dt <= 0.155 + 1e-9:
                flagged[a + i : a + j + 1] = True
    return flagged


def independent(t):
    n = len(t.side)
    dt = float(t.f["dt"])
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(t.com).all(1)
    pulse = np.zeros(n, bool)
    hover = pulse.copy()
    near = pulse.copy()
    outside = pulse.copy()
    for a, b in ranges(valid, cut_edges=t.cuts):
        if b - a < 3:
            continue
        q = required(t.com[a:b], dt)
        sl = slice(a + 1, b - 1)
        pulse[sl] = pulses(q, dt)
        steady = norm(q - [0, 0, 1.0]) <= 0.14
        z = t.low[sl]
        raised = (z > 0.003) & np.isfinite(z)
        # Isolated height readings and normal static support are insufficient.
        min_len = max(2, int(np.ceil(0.04999 / dt)))
        uniform = repeated(raised & steady, min_len)
        hover[sl] = uniform & ~t.contact[sl]
        near[sl] = uniform
        outside[sl] = (z < -0.020) & np.isfinite(z)
    return dict(pulses=pulse, hover=hover, near=near, outside=outside)


def around(t, mask, margin=0.05):
    out = mask.copy()
    count = max(1, round(margin / t.f["dt"]))
    ok = (t.f["quality"] == 0) & t.f["valid"]
    for a, b in ranges(mask & ok, cut_edges=t.cuts):
        for j in range(a - 1, max(-1, a - count - 1), -1):
            if t.cuts[j + 1] or not ok[j]:
                break
            out[j] = True
        for j in range(b, min(len(ok), b + count)):
            if t.cuts[j] or not ok[j]:
                break
            out[j] = True
    return out


def isolated_level(t, stops, threshold=0.012):
    """An isolated excursion must stand out against both adjacent contacts.

    Check the central height relative to earlier/later contacts *of the
    same foot* as well. This limits a persistent left/right offset being
    misread as alternating stair height.
    """
    out = np.zeros(len(t.side), bool)
    dt = float(t.f["dt"])
    pad = max(1, round(0.055 / dt))
    for j in range(1, len(stops) - 1):
        a, b, c = stops[j - 1 : j + 2]

        def eligible(x, y):
            return (
                x.side != y.side
                and -pad <= y.start - x.end <= 0.42 / dt
                and not t.f["cut_edges"][x.start + 1 : y.end].any()
                and t.f["valid"][x.start : y.end].all()
                and not t.f["quality"][x.start : y.end].any()
            )

        if not (eligible(a, b) and eligible(b, c)):
            continue
        u = b.height - a.height
        v = b.height - c.height
        if min(abs(u), abs(v)) <= threshold + 1e-9 or u * v <= 0:
            continue
        flank = [
            p
            for p in (stops[j - 2] if j >= 2 else None, stops[j + 2] if j + 2 < len(stops) else None)
            if p is not None
            and ((p.start < a.start and eligible(p, a)) or (p.start > c.start and eligible(c, p)))
        ]
        if not flank or any((b.height - z.height) * np.sign(u) > threshold + 1e-9 for z in flank):
            out[max(a.start, a.end - pad) : min(c.end, c.start + pad)] = True
    return out


def audit(t, s, old, flags):
    base = s.masks["base"]
    m = independent(t)
    stops = foot_stops(t)
    up = isolated_level(t, stops)
    level = flags["geometry"] | up
    short = terrain_watch(t, 0.015, stops=stops)
    level15 = level | short["bracket"] | short["altitude"] | short["ramp"]
    force = around(t, m["pulses"] | m["hover"])
    strict = level | force | flags["edge"] | s.flags["risk"]
    fit = s.flags["fit"] >= VOTES
    has = ~s.flags["unassigned"]
    masks = {}

    def collect(tag, guard, proposal, *, prior=None):
        base_allowed = base & ~guard if prior is None else prior
        masks[tag] = coverage(base_allowed, proposal & ~guard, t.cuts)

    collect("tested", strict, has & fit)
    collect("stance15", strict | level15, has & fit)
    collect("all_air", strict | around(t, m["near"]), has & fit)
    collect("no_peak", strict & ~(force & ~(flags["edge"] | level | s.flags["risk"])), has & fit)
    collect("no_curb", force | flags["edge"] | flags["geometry"] | s.flags["risk"], has & fit)
    collect("guard_MPE", strict, old["MPE"] & ~base)
    collect("guard_P", strict, old["P"] & ~base)
    collect("guard_P_near", strict, old["P"] & ~base & has)
    # Only the candidate is changed in this comparison. It reveals how
    # much of any benefit is actually removal of an inherited short tail.
    collect("additions", strict, has & fit, prior=base)
    collect("prior_only", strict, np.zeros_like(base))
    return masks, dict(**{"audit_" + k: v for k, v in m.items()}, isolated=up, strict=strict)
