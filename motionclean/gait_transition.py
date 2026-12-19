"""A separate evidence tier for short, near-surface transfer impulses.

This file never modifies the clean intervals. A positive transfer at the
edge of a high phase can be explained by a timing shift in some models.
Only 'spill' requires the neighbouring force test as well. No such timing
model can establish the existence of contact or measure an actual load.
"""

from __future__ import annotations

import numpy as np

from .core import ranges
from .gait_dynamics import norm
from .gait_levels import differences, protect
from .gait_resolution import Closures, combined

ARMS = (
    "original",
    "air",
    "landing",
    "ankle16",
    "toe2",
    "pair16",
    "pair12",
    "pair1",
    "pair0",
    "anchor16",
    "anchor1",
    "anchored",
    "spill",
    "flank",
    "arc_end",
    "low_end",
    "possible_end",
    "transfer",
    "bracketed",
)


def without_anchors(t, mask):
    """Mark entire disconnected components with no inferred support.

    No minimum clip length is used. Even a one-frame observed stance is
    distinct from an unanchored flight of any duration.
    """
    no_anchor = np.zeros(len(t.keep), bool)
    for a, b in ranges(mask, cut_edges=t.cuts):
        if not t.contact[a:b].any():
            no_anchor[a:b] = True
    return no_anchor


def edges(t, d):
    """Audit a single positive boundary impulse separately from inner pulses."""
    q = d.scores["q"]
    recorded = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(q).all(1)
    raised = np.isfinite(t.low) & (t.low > 0.001)
    n = len(t.keep)
    out = {
        k: np.zeros(n, bool)
        for k in ("spill", "flank", "arc_end", "low_end", "possible_end", "transfer", "bracketed")
    }
    pre = d.diagnostic["landing"][0]
    for a, b in ranges(recorded & raised, cut_edges=t.cuts):
        sl = slice(a, b)
        if (
            b - a < 2
            or not pre["impulse"][sl].any()
            or not np.isfinite(t.z[sl]).all()
            or (b - a) * t.f["dt"] > 0.42
        ):
            continue
        idx = a + np.flatnonzero((t.low[sl] > 0.010) & ~t.contact[sl])
        if len(idx) < 2 or np.any(np.diff(idx) != 1):
            continue
        force = q[idx]
        f = norm(force)
        hot = f > 0.45
        if hot.sum() != 1 or not (hot[0] or hot[-1]):
            continue
        j = idx[0] if hot[0] else idx[-1]
        if q[j, 2] <= 0 or norm(q[j, :2]) > 0.60 * q[j, 2] + 0.14:
            continue
        out["possible_end"][sl] = True
        out["spill"][sl] = d.scores["possible"][j]
        if not (np.isfinite(t.low_min[j]) and t.low_min[j] <= 0.010):
            continue
        out["transfer"][sl] = True
        out["arc_end"][sl] = np.max(f[~hot]) <= 0.28
        out["low_end"][sl] = t.low[j] <= 0.02
        near = j - 1 if hot[0] else j + 1
        if (
            not (0 <= near < n)
            or not recorded[near]
            or t.cuts[max(j, near)]
            or not np.isfinite(t.z[near]).all()
            or t.low[near] > 0.010
        ):
            continue
        out["flank"][sl] = True
        sides = set()
        for sign in (-1, 1):
            k = j
            while 0 <= k + sign < n and abs(k + sign - j) * t.f["dt"] <= 0.30:
                if t.cuts[max(k, k + sign)] or not recorded[k + sign]:
                    break
                k += sign
                if t.contact[k]:
                    if t.side[k] in (1, 2):
                        sides.add(t.side[k])
                    break
        out["bracketed"][sl] = len(sides) == 2 and np.min(f[~hot]) < 0.14
    return out


def decide(t, s, d, offset):
    """Separate the ankle and toe tests, then vary the evidence on the load."""
    pre, late = d.diagnostic["landing"]
    n = len(t.keep)
    close = Closures(s.masks["base"], t.cuts)
    exclude = combined(late, n)

    def emit(k, guards, anchor=False):
        row = close(combined(guards, n), exclude)
        if anchor:
            lost = without_anchors(t, row)
            guards = dict(guards, unanchored=lost)
            row2 = close(combined(guards, n), exclude)
            if not np.array_equal(row2, row & ~lost):
                raise ArithmeticError("anchor affected its neighbour")
            row = row2
        d.diagnostic[k] = (dict(guards), dict(late))
        d.masks[k] = row

    for k, u, v in (
        ("ankle16", 16, 8),
        ("toe2", 20, 2),
        ("pair16", 16, 2),
        ("pair12", 12, 2),
        ("pair1", 12, 1),
        ("pair0", 12, 0),
    ):
        guard = differences(t, offset, limit=u / 1000, toe_limit=v / 1000)["confirmed"]
        emit(k, dict(pre, landing_delta=guard))
    emit("anchor16", d.diagnostic["pair16"][0], True)
    emit("anchor1", d.diagnostic["pair1"][0], True)
    context = d.diagnostic["pair12"][0]
    emit("anchored", context, True)
    opportunities = edges(t, d)
    d.scores["staggered"] = opportunities
    for key, x in opportunities.items():
        emit(key, dict(context, impulse=context["impulse"] & ~x), True)
    for arm, parent in (
        ("ankle16", "landing"),
        ("toe2", "landing"),
        ("pair16", "toe2"),
        ("pair16", "ankle16"),
        ("pair12", "pair16"),
        ("pair0", "pair1"),
        ("pair1", "pair12"),
        ("anchor1", "anchored"),
        ("anchored", "anchor16"),
        ("anchored", "pair12"),
        ("anchored", "transfer"),
        ("arc_end", "transfer"),
        ("flank", "transfer"),
        ("transfer", "possible_end"),
    ):
        if np.any(d.masks[arm] & ~d.masks[parent]):
            raise ValueError("inconsistent paired decisions")
    return d


def evaluate(t, s, w, d, tracks, offset):
    protect(t, s, w, d, tracks, offset)
    return decide(t, s, d, offset)
