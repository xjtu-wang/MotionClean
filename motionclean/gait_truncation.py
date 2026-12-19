"""Support evidence when only the beginning or end of a take is visible.

Index a full recording before extracting clips whenever possible. The
experimental alternatives here test genuinely unavailable source context.
They never borrow a later witness across cuts or from a different level.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .core import ranges
from .gait_anchor import MM, TOL, alignment, brackets, narrow, pose, static_check
from .gait_incline import create, score
from .gait_rigid import axes, diagnose
from .lafan_report import grouped
from .run_gait_report import long_mask

ARMS = (
    "original",
    "settled",
    "bracketed_low",
    "opening",
    "ending",
    "unobserved",
    "truncated",
    "incomplete",
    "trim_second",
)
PARTIAL_ARMS = ("bracketed_low", "truncated", "incomplete", "visible")
FIELDS = ("kind", "hz", "stride", "speed", "phase", "mm", "pitch_mm", "extra_mm", "side", "context")


def boundaries(t, seconds=1.0):
    ok, cuts = alignment(t)
    n = len(t.keep)
    edge = np.zeros(n, bool)
    height = t.z[:, :2]
    if not (0 < seconds < np.inf) or not (0 < t.f["dt"] <= seconds):
        raise ValueError("invalid duration")
    frames = int(np.floor(seconds / t.f["dt"] + TOL))
    for a, b in ranges(ok, cut_edges=cuts):
        if a == 0:
            edge[: min(frames, b)] = True
        if b == n:
            edge[max(a, b - frames) :] = True
    unknown = (
        edge & np.isfinite(height).all(1) & (height.min(1) > MM + TOL) & ~np.isfinite(t.z[:, 2:]).all(1)
    )
    return edge, unknown


def evaluate(t, s, d, obs, tracks, body):
    h = brackets(t, obs.up, radii=(0.06,), at_edges=True)[0][0.06]
    edge, uncertain = boundaries(t)
    stop = diagnose(t, tracks, np.where(t.low > MM + TOL, h, np.nan), 0.0, overrule=True)
    extra = stop & edge
    close = static_check(t, tracks, body, at_edges=True)[1]
    phases = dict(
        opening=dict(endpoint_motion=extra),
        ending=dict(endpoint_pressure=close),
        unobserved=dict(uncalibrated=uncertain),
        truncated=dict(endpoint_motion=extra, endpoint_pressure=close),
        incomplete=dict(endpoint_motion=extra, endpoint_pressure=close, uncalibrated=uncertain),
        trim_second=dict(trim=edge),
    )
    return narrow(t, s, d, "bracketed_low", phases)


def trials():
    for hz in (30, 60, 120):
        for (v, stride), phase, gap, p in product(
            ((3.1, 8), (1.1, 12)), (0.0, 0.37, 0.72), (0.0, 3.0, 5.0, 7.0), (4, 12)
        ):
            for side, keep in product(("head", "tail"), (5, 12, 27)):
                yield ("run", hz, stride, v, phase, gap, p, 0, side, keep)
        for p in (-20, 20):
            for gap, side, keep in product((0.0, 3.0, 5.0, 9.0), ("head", "tail"), (5, 9, 12)):
                yield ("still", hz, 0, 0.0, 0.0, gap, p, 0, side, keep)
        for kind, side, keep in product(("upright", "long_toe"), ("head", "tail"), (5, 9, 12)):
            yield (kind, hz, 0, 0.0, 0.0, 5.0, 20, 50, side, keep)


def cropped(spec):
    m, idx = create(spec[:8])
    hz = spec[1]
    a, b = np.flatnonzero(idx)[[0, -1]]
    margin = round(spec[-1] * hz / 30)
    window = slice(max(0, a - margin), None) if spec[-2] == "head" else slice(None, b + 1 + margin)
    region = idx[window]
    if not region.sum() == idx.sum():
        raise ValueError("clipped true challenge")
    return m.select(window), region


def heel_support(t):
    """A visible, slow heel on the support side, independent of the other heel."""
    sides = np.array([1, 2])
    valid = (t.side[:, None] & sides) != 0
    quiet = t.speed[:, 2:] <= 0.12
    on = np.abs(t.z[:, 2:]) <= MM + TOL
    return (valid & quiet & on).any(1)


def probe(t, s, d):
    """Test retaining one measured heel at a natural boundary with partial evidence."""
    _, uncertain = boundaries(t)
    return narrow(t, s, d, "truncated", dict(visible=dict(no_visible_heel=uncertain & ~heel_support(t))))


def measure(spec, *, partial=False):
    m, index = cropped(spec)
    t, d = score(m)
    # score is the full detector on the available source only.
    from types import SimpleNamespace

    s = SimpleNamespace(masks={"base": d.masks["original"]})
    evaluate(t, s, d, axes(m), d.scores["tracks"], pose(m))
    if partial:
        probe(t, s, d)
    old = d.masks["bracketed_low"]
    old_long = long_mask(old, t.cuts, m.dt)
    zone = index
    rows = []
    for arm in PARTIAL_ARMS if partial else ARMS:
        y = d.masks[arm]
        full = long_mask(y, t.cuts, m.dt)
        rows.append(
            dict(
                **dict(zip(FIELDS, spec, strict=True)),
                arm=arm,
                cases=1,
                first=int(m.frames[0]),
                end=int(m.frames[-1]) + 1,
                frames=len(y),
                target=int(zone.sum()),
                missing=int((zone & ~np.isfinite(t.z).all(1)).sum()),
                hit=int(y[zone].sum()),
                long_hit=int(full[zone].sum()),
                entire=int(y[zone].all()),
                exposure=int(full[zone].any()),
                outside_loss=int((old & ~y & ~zone).sum()),
                long_loss=int((old_long & ~full).sum()),
                retained=int(y.sum()),
                long_frames=int(full.sum()),
            )
        )
    return dict(cases=rows)


def summarize(rows):
    ordered = list(trials())
    if len(rows) != len(ordered) * len(ARMS):
        raise ValueError("wrong truncation grid")
    for i, spec in enumerate(ordered):
        for r, arm in zip(rows[i * len(ARMS) : (i + 1) * len(ARMS)], ARMS, strict=True):
            if arm != r["arm"] or tuple(r[k] for k in FIELDS) != spec:
                raise ValueError("truncation controls reordered")
    skip = (*FIELDS, "first", "end")
    return dict(
        cases=rows,
        summary=grouped(rows, ("kind", "hz", "arm"), skip=skip),
        by_height=grouped(rows, ("kind", "side", "mm", "arm"), skip=skip),
    )
