"""Exact removal tests at all original and resulting discontinuities."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .gait_resolution import Closures, combined
from .run_flight import gap_runs
from .run_gait_report import paired

GROUPS = {
    "planar": (
        "landing_delta",
        "terrain",
        "ankle",
        "incline",
        "heel",
        "buried",
        "step",
        "pitch",
        "posture",
        "depth",
        "below_edge",
        "blind",
        "open_end",
    ),
    "boundaries": ("depth", "below_edge", "open_end", "impact"),
    "postures": ("step", "pitch", "posture", "ankle", "heel"),
    "vertical": ("phase", "coherent", "low_load", "stationary", "constant"),
    "horizontal": ("pair", "spin", "bias"),
    "peak": (
        "single",
        "weight",
        "risk",
        "intermittent",
        "separated",
        "impulse",
        "cone",
        "impact",
        "tensile",
        "triplet",
        "alternating",
        "proximity",
        "echo",
        "flat",
        "common",
    ),
    "coverage": ("outside", "fit"),
}


@dataclass
class Ablation:
    flags: dict
    union: dict
    tests: dict


def ablate(source, cuts, blocked, excluded):
    """Repeat the entire decision for each omission, retaining overlaps."""
    if set(blocked) & set(excluded):
        raise ValueError("ambiguous veto")
    n = len(source)
    all_flags = {**blocked, **excluded}
    labels = tuple(all_flags)
    if any(k in GROUPS for k in labels):
        raise ValueError("duplicate group")
    bridge = Closures(source, cuts)

    def evaluate(keys):
        return bridge(combined(blocked, n, keys), combined(excluded, n, keys))

    y = evaluate(())
    decisions = {}
    for label, omit in [*((k, (k,)) for k in labels), *GROUPS.items()]:
        trial = evaluate(omit)
        if (y & ~trial).any():
            raise ValueError("non-monotone veto")
        decisions[label] = trial
    # A blocked flank can also remove the option to fill a gap which
    # would otherwise be supported by the complete stride.
    lineage = {}
    for k, x in all_flags.items():
        lineage[k] = x.copy() if k in blocked else (x & ~source)
    for _, a, b, _, cut in gap_runs(source, cuts):
        if cut or a == b:
            continue
        for k, x in all_flags.items():
            span = slice(a - 1, b + 1) if k in blocked else slice(a, b)
            if x[span].any():
                lineage[k][a:b] = True
    reconstructed = bridge(np.zeros(n, bool), np.zeros(n, bool))
    for x in lineage.values():
        reconstructed &= ~x
    if not np.array_equal(y, reconstructed):
        raise ArithmeticError("incomplete attribution")
    return y, Ablation(lineage, {k: v for k, v in GROUPS.items()}, decisions)


def report(t, s, d, arm):
    before = s.masks["base"]
    dt = t.f["dt"]
    selected, ab = ablate(before, t.cuts, *d.diagnostic[arm])
    if not np.array_equal(d.masks[arm], selected):
        raise ValueError("ablation differs from candidate")
    gaps = []
    costs = []
    index = list(gap_runs(selected, t.cuts))
    for idx, (i, a, b, j, cut) in enumerate(index):
        active = [k for k, x in ab.flags.items() if x[a:b].any()]
        if cut:
            active.insert(0, "cut")
        if not active:
            raise ValueError("unexplained gap")
        singles = [
            k for k, x in ab.tests.items() if k in ab.flags and not cut and x[a - 1 : b + 1].all()
        ]
        grouped = [
            k for k, x in ab.tests.items() if k in ab.union and not cut and x[a - 1 : b + 1].all()
        ]
        if (len(active) == 1 and not cut and singles != active) or (len(active) > 1 and singles):
            raise ArithmeticError("inconsistent attribution")
        gaps.append(
            dict(
                arm=arm,
                gap=idx,
                start=a,
                end=b,
                frames=b - a,
                left=a - i,
                right=j - b,
                cut=int(cut),
                old_gap=int((~before[a:b]).sum()),
                original=int(before[a:b].sum()),
                tags="+".join(active),
                reasons=len(active),
                sole=active[0] if len(active) == 1 else "multiple",
                reopened="+".join(singles + grouped),
            )
        )
    for name, y in ab.tests.items():
        stats = paired(selected, y, t.cuts, dt)
        check = sum(name in r["reopened"].split("+") for r in gaps)
        if check != stats["joined"]:
            raise ArithmeticError("wrong closure count")
        costs.append(dict(arm=arm, omitted=name, group=int(name in ab.union), **stats))
    return gaps, costs


def decode_summary(rows):
    summary = defaultdict(list)
    for r in rows:
        summary[(r["arm"], r["sole"])].append(r)
    return [
        dict(
            arm=arm,
            sole=label,
            gaps=len(items),
            frames=sum(r["frames"] for r in items),
            inherited=sum(r["old_gap"] for r in items),
            prior_kept=sum(r["original"] for r in items),
            at_most_three=sum(r["frames"] <= 3 for r in items),
        )
        for (arm, label), items in summary.items()
    ]
