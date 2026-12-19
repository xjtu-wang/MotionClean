"""Localize positive/negative clearance at a change of the fitted plane.

Side-specific evidence is evaluated separately on each plane. A plane
edge triggers inspection; no derivative, kinematic stencil or support
witness runs through that edge. No new samples are admitted.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .core import ranges
from .gait_mass_controls import detect
from .gait_reach import evaluate as reach
from .gait_rigid import axes
from .gait_rigid import evaluate as rigid
from .gait_transition import without_anchors
from .lafan_report import grouped
from .run_gait_report import long_mask
from .scene_controls import _motion, _ramp, control_motion

ARMS = ("original", "bounded_foot", "propagate", "above", "below", "settled", "two_samples", "all_ends")
FIELDS = ("hz", "mm", "slope", "phase")


def edges(t, h, *, height=0.003, seconds=0.12):
    if h.shape != (len(t.keep),) or not 0 < height < np.inf or not 0 < seconds < np.inf:
        raise ValueError("invalid support witness")
    dt = t.f["dt"]
    n = len(h)
    plane = t.f["plane"]
    ok = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(plane)
    raw = t.f["cut_edges"]
    switch = np.r_[False, ok[1:] & ok[:-1] & (abs(np.diff(plane)) > 0.020 + 1e-9)] & ~raw & t.cuts
    positive = np.isfinite(h) & (h > height + 1e-9) & (t.side != 4)
    negative = np.isfinite(t.z[:, :2]).all(1) & (t.z[:, :2].max(axis=1) < -height - 1e-9)
    flags = {k: np.zeros(n, bool) for k in ("above", "below", "settled", "two_samples", "all_ends")}
    for a, b in ranges(ok, cut_edges=t.cuts):
        for front in (True, False):
            index = a if front else b
            # A comparison that trims every source segment regardless of evidence.
            size = min(b - a, 2)
            sl = slice(a, a + size) if front else slice(b - size, b)
            flags["all_ends"][sl] = True
            if index == n or not switch[index]:
                continue
            flags["two_samples"][sl] = True
            for i in range(min(b - a, int(np.ceil(seconds / dt)))):
                j = a + i if front else b - 1 - i
                if not (positive[j] or negative[j]):
                    break
                flags["above"][j] = positive[j]
                flags["below"][j] = negative[j]
    flags["settled"] = flags["above"] | flags["below"]
    return flags


def evaluate(t, s, d):
    parent = d.masks["propagate"]
    pre, late = d.diagnostic["propagate"]
    checks = edges(t, d.scores["reach"]["spread"])
    for arm, flag in checks.items():
        after = parent & ~flag
        missing = without_anchors(t, after)
        d.masks[arm] = after & ~missing
        d.diagnostic[arm] = (
            dict(pre, plane_boundary=flag, unanchored=pre["unanchored"] | missing),
            dict(late),
        )
    return d


def trials():
    for hz, mm, slope, phase in product(
        (30, 60, 120),
        (0, 2.95, 3.1, 35, 44, 46, 50, 55, 60, 80, 120, 180),
        (0.14, 0.25, 0.35, 0.56, 0.85),
        (0, 0.32, 0.76),
    ):
        yield hz, mm, slope, phase


def create(spec):
    hz, mm, slope, phase = spec
    m = control_motion("static", hz)
    raw = m.raw.copy()
    u = _ramp(m.time, 1.5 + phase / hz, slope) - _ramp(m.time, 2.5 + slope + phase / hz, slope)
    dz = mm * u / 1000
    raw[:, 2] += dz
    m = _motion(m, m.nodes, raw, hz)
    tip = [m.names.index(k + "Ankle_tip") for k in ("Left", "Right")]
    np.testing.assert_allclose(
        m.xyz[:, tip, 2], np.broadcast_to(dz[:, None], (len(dz), 2)), atol=1e-9, rtol=0
    )
    return m, dz


def measure(spec):
    m, dz = create(spec)
    t, s, d = detect(m)
    tracks = d.scores["tracks"]
    obs = axes(m)
    rigid(t, s, d, obs, tracks)
    reach(t, s, d, obs, tracks)
    evaluate(t, s, d)
    old = d.masks["propagate"]
    old_long = long_mask(old, t.cuts, m.dt)
    plane = t.f["plane"]
    miss = ~np.isfinite(plane)
    above = dz - plane > 0.003 + 1e-9
    below = dz - plane < -0.003 - 1e-9
    lifted = dz > 0.003 + 1e-9
    core = above | below
    rows = []
    for k in ARMS:
        y = d.masks[k]
        long = long_mask(y, t.cuts, m.dt)
        rows.append(
            dict(
                **dict(zip(FIELDS, spec, strict=True)),
                arm=k,
                cases=1,
                frames=len(dz),
                measured=int((~miss).sum()),
                unknown=int(miss.sum()),
                shifted=int((np.abs(plane) > 0.003 + 1e-9).sum()),
                quality=int((t.f["quality"] != 0).sum()),
                kept=int(y.sum()),
                long=int(long.sum()),
                new=int((long & ~old_long).sum()),
                lost=int((old_long & ~long).sum()),
                unsafe=int(core.sum()),
                elevated=int(lifted.sum()),
                lifted=int(y[lifted].sum()),
                lifted_long=int(long[lifted].sum()),
                high=int(y[above].sum()),
                deep=int(y[below].sum()),
                affected=int(y[core].sum()),
                affected_long=int(long[core].sum()),
                collateral=int((old & ~y & ~core).sum()),
                collateral_long=int((old_long & ~long & ~core).sum()),
            )
        )
    return dict(cases=rows)


def summarize(rows):
    spec = list(trials())
    if len(rows) != len(spec) * len(ARMS):
        raise ValueError("incomplete phase grid")
    for i, vals in enumerate(spec):
        for row, arm in zip(rows[i * len(ARMS) : (i + 1) * len(ARMS)], ARMS, strict=True):
            if tuple(row[k] for k in FIELDS) != vals or arm != row["arm"]:
                raise ValueError("order of paired controls")
    return dict(
        cases=rows,
        summary=grouped(rows, ("hz", "arm"), skip=FIELDS),
        by_height=grouped(rows, ("hz", "mm", "arm"), skip=FIELDS),
    )
