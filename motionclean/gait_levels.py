"""Compare successive landing heights even when a single fitted plane
can be within its tolerance of both. A height conflict is review evidence,
not a diagnosis of elevation, contact, shoe geometry or drift.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import ranges


@dataclass(frozen=True)
class Landing:
    a: int
    b: int
    foot: int
    toe: float
    ankle: float
    heel: float
    clean: bool


def relative(m):
    """Raw, per-frame vectors. The values are invariant under root edits."""
    diff = []
    for side in ("Left", "Right"):
        a = m.names.index(side + ("Foot" if side + "Foot" in m.names else "Ankle"))
        b = m.names.index(side + ("ToeBase" if side + "ToeBase" in m.names else "Ankle_tip"))
        diff.append(m.xyz[:, a, 2] - m.xyz[:, b, 2])
    return np.column_stack(diff)


def visits(t, offset, *, duration=0.065, speed=0.18):
    dt = t.f["dt"]
    valid = t.f["valid"] & (t.f["quality"] == 0)
    stops = []
    for k in (0, 1):
        z = t.z[:, k] + t.f["plane"]
        ankle = z + offset[:, k]
        ok = valid & np.isfinite(z) & np.isfinite(ankle) & (t.speed[:, k] <= speed)
        for a, b in ranges(ok, cut_edges=t.cuts):
            if b - a < 2 or (b - a) * dt < duration - 1e-8:
                continue
            toe = z[a:b]
            joint = ankle[a:b]
            heel = t.z[a:b, k + 2] + t.f["plane"][a:b]
            if np.ptp(toe) > 0.014 or np.ptp(joint) > 0.018:
                continue
            center = float(np.median(heel)) if np.isfinite(heel).all() else np.nan
            stops.append(
                Landing(
                    a,
                    b,
                    k,
                    float(np.median(toe)),
                    float(np.median(joint)),
                    center,
                    np.ptp(toe) < 0.008 and np.ptp(joint) < 0.010,
                )
            )
    return sorted(stops, key=lambda x: (x.a, x.b, x.foot))


def differences(t, offset, *, limit=0.020, toe_limit=0.008, padding=0.065, duration=0.065, speed=0.18):
    n = len(t.keep)
    dt = t.f["dt"]
    if offset.shape != (n, 2):
        raise ValueError("two source-aligned ankle heights required")
    valid = t.f["valid"] & (t.f["quality"] == 0)
    if not (
        0 < limit < np.inf
        and 0 <= toe_limit < np.inf
        and 0 < dt < np.inf
        and 0 < duration
        and 0 < speed
        and 0 <= padding < np.inf
    ):
        raise ValueError("invalid height or sampling parameters")
    p = visits(t, offset, duration=duration, speed=speed)
    pad = max(1, int(round(padding / dt)))
    marks = {
        k: np.zeros(n, bool)
        for k in (
            "dual",
            "toe",
            "heel",
            "ankle",
            "level",
            "either",
            "matched",
            "repeat",
            "bracket",
            "coarse",
            "virtual",
            "prior",
            "confirmed",
        )
    }

    def pair(i, j):
        first, second = p[i], p[j]
        return (
            first.foot != second.foot
            and 0 <= dt * (second.a - first.b) <= 0.65
            and not t.cuts[first.a + 1 : second.b].any()
            and valid[first.a : second.b].all()
        )

    def delta(i, j, member):
        return getattr(p[j], member) - getattr(p[i], member)

    for i in range(1, len(p)):
        j = i - 1
        if not pair(j, i):
            continue
        time = slice(max(p[j].b - pad, p[j].a), min(p[i].a + pad, p[i].b))
        adj = []
        if j > 0 and pair(j - 1, j):
            adj.append((j - 1, i))
        if i + 1 < len(p) and pair(i, i + 1):
            adj.append((j, i + 1))
        u = delta(j, i, "ankle")
        v = delta(j, i, "toe")
        h = delta(j, i, "heel")
        if abs(v) > limit + 1e-9:
            marks["toe"][time] = True
        if abs(h) > limit + 1e-9:
            marks["heel"][time] = True
        if abs(u) > limit + 1e-9:
            marks["ankle"][time] = True
        # Compare a side to itself, not just one foot to the other.
        sam = [delta(x, y, "ankle") * np.sign(u) > limit * 0.8 for x, y in adj]
        sameheel = [delta(x, y, "heel") * np.sign(h) > limit * 0.8 for x, y in adj]
        step = abs(u) > limit + 1e-9
        toe = abs(v) > toe_limit and u * v > 0
        matched = step and any(sam)
        dual = step and toe
        # A single raised landing can be bracketed by the same level
        # before and after. Same-side measurements need not use a virtual heel.
        opposite = [(x, j) if y == i else (i, y) for x, y in adj]
        returned = any(
            delta(a, b, "ankle") * np.sign(u) < -limit - 1e-9
            and delta(a, b, "toe") * np.sign(v) < -toe_limit
            for a, b in opposite
        )
        confirm = any(
            delta(a, b, "ankle") * np.sign(u) > limit * 0.8
            and delta(a, b, "toe") * np.sign(v) > toe_limit
            for a, b in adj
        )
        repeat = matched and len(sam) == 2 and all(sam)
        rigid = abs(h) > limit + 1e-9 and any(sameheel)
        stable = p[i].clean and p[j].clean
        cases = dict(
            dual=dual,
            either=step or rigid,
            matched=matched,
            repeat=repeat,
            bracket=matched and stable,
            level=matched and (toe or stable),
            virtual=rigid and stable,
            coarse=dual or (matched and stable),
            prior=matched and toe,
            confirmed=dual and (returned or confirm),
        )
        for k, hit in cases.items():
            if hit:
                marks[k][time] = True
    return marks


ARMS = (
    "original",
    "bounded",
    "air",
    "landing",
    "landing_fast",
    "toe_delta",
    "ankle_delta",
    "heel_delta",
    "dual_delta",
    "either_delta",
    "stable_delta",
    "prior_delta",
    "twice_delta",
    "stance_delta",
)


def protect(t, s, w, d, tracks, offset):
    """Recheck admitted frames and proposed joins without moving the floor.

    For a change between alternating contacts require a same-side repeat,
    or a prompt reversal when a single foot lands on an isolated step.
    World positions are evaluated only at measured stable stops.
    """
    from .gait_air import evaluate
    from .gait_resolution import Closures, combined

    evaluate(t, s, w, d, tracks)
    n = len(t.keep)
    pre, late = d.diagnostic["air"]
    join = Closures(s.masks["base"], t.cuts)
    limit = combined(late, n)
    strict = differences(t, offset)
    fast = differences(t, offset, speed=0.27)
    d.scores["landing"] = strict

    def add(name, query):
        gate = dict(pre, landing_delta=query)
        d.diagnostic[name] = (gate, dict(late))
        d.masks[name] = join(combined(gate, n), limit)
        if (d.masks[name] & (~d.masks["air"] | query)).any():
            raise ValueError("extra review cannot admit any sample")

    for k, flag in (
        ("landing", "confirmed"),
        ("toe_delta", "toe"),
        ("ankle_delta", "ankle"),
        ("heel_delta", "heel"),
        ("dual_delta", "dual"),
        ("either_delta", "either"),
        ("stable_delta", "level"),
        ("prior_delta", "prior"),
        ("twice_delta", "repeat"),
        ("stance_delta", "coarse"),
    ):
        add(k, strict[flag])
    add("landing_fast", fast["confirmed"])
    return d


def fresh(m, *, scene_probe=None):
    """End-to-end measurement on motion alone, with no reference fields."""
    from .gait_bank import capture, inputs
    from .gait_consistency import assess
    from .gait_impact import pitch_ratio
    from .run_flight import trace
    from .run_gait import plan

    motion = trace(m, scene_probe=scene_probe)
    schedule = plan(m, motion)
    measurements, _ = capture(m, motion, schedule)
    data = inputs(measurements)
    d = assess(*data, pitch_ratio(m))
    t, s, w, _, v = data
    d.scores["tracks"] = v["tracks"]
    d.masks["original"] = s.masks["base"]
    return t, s, protect(t, s, w, d, v["tracks"], relative(m))
