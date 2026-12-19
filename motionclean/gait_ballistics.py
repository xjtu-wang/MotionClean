"""Conditional position bounds inside apparently unsupported intervals.

No fitting to an individual gap, no modification of contacts. A vertical
position with gravity removed must be affine for a truly free body. Check
every triple, allowing a different affine function per free interval. Report
both a fixed reference and the common signed bound for any convex mixture
of the six fixed centre tracks. No samples outside a clip are used. For
the gap audit only the middle index is restricted to the omitted region.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product

import numpy as np

from .core import ranges
from .dynamics import G

ARMS = ("vacant", "nominal3", "all3", "all10")
SCOPES = ("original", "candidate", "sustained", "bout", "gap")


def bound(z, dt, start, end, first, last):
    """For triples i < j < k, constrain j to [first,last), all to [start,end).

    z is in metres with shape (models,frames). The weight of position j
    has magnitude one. The weights of i and k sum to one, so any single
    worst-case position error must be at least half the deviation.
    """
    z = np.asarray(z, dtype=float)
    if (
        z.ndim != 2
        or not z.shape[0]
        or not 0 < dt < np.inf
        or not 0 <= start < end <= z.shape[1]
        or not 0 <= first < last <= z.shape[1]
        or not np.isfinite(z[:, start:end]).all()
    ):
        raise ValueError("expected intact finite heights and source indices")
    for j in range(max(first, start + 1), min(last, end - 1)):
        left = np.arange(start, j)
        right = np.arange(j + 1, end)
        a = (j - left)[None, :, None]
        b = (right - j)[None, None, :]
        # Deviation from a chord through the endpoint positions in the
        # accelerated frame. Only differences enter, for translation stability.
        error = (
            b * (z[:, left] - z[:, j, None])[:, :, None] + a * (z[:, right] - z[:, j, None])[:, None, :]
        ) / (a + b)
        error = (error + 0.5 * G * dt**2 * a * b) * 0.5
        common = np.maximum(np.maximum(error.min(axis=0), -error.max(axis=0)), 0)

        def best(matrix):
            ii, kk = np.unravel_index(np.argmax(matrix), matrix.shape)
            return float(matrix[ii, kk]), int(left[ii]), j, int(right[kk])

        yield best(abs(error[0])), best(common)


def check(z, dt, visible, cuts, window, target):
    """Summarize one scope. Empty evidence is distinct from zero residual."""
    a, b = window
    i, k = target
    n = z.shape[1]
    if not (0 <= a <= i < k <= b <= n and len(visible) == len(cuts) == n):
        raise ValueError("query outside source scope")
    centers = 0
    best = [None, None]
    for u, v in ranges(visible[a:b], cut_edges=cuts[a:b]):
        if v - u < 3 or a + v <= i + 1 or a + u + 1 >= k:
            continue
        for results in bound(z, dt, a + u, a + v, i, k):
            centers += 1
            for h, entry in enumerate(results):
                if best[h] is None or entry[0] > best[h][0]:
                    best[h] = entry
    item = dict(centers=centers)
    for tag, top in zip(("reference", "common"), best, strict=True):
        item[tag + "_nm"] = int(np.floor(1e9 * top[0])) if top is not None else ""
        for index, field in enumerate(("i", "j", "k"), 1):
            item[tag + "_" + field] = top[index] if top is not None else ""
    return item


def levels(t, z):
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(z).all(axis=0)
    vacant = valid & ~t.contact
    measured = vacant & np.isfinite(t.z).all(axis=1)
    return dict(
        vacant=vacant,
        nominal3=measured & (t.low > 0.003),
        all3=measured & (t.low_min > 0.003),
        all10=measured & (t.low_min > 0.010),
    )


def run(job):
    from .gait_anchor import evaluate as anchored
    from .gait_anchor import pose
    from .gait_change import evaluate as edge
    from .gait_reach import evaluate as reach
    from .gait_register import raw_views
    from .gait_rim import axes
    from .gait_speed import speed
    from .gait_truncation import evaluate as protect
    from .run_flight import gap_runs
    from .run_gait_report import long_mask

    m, t, s, d, tracks, gate = raw_views(*job)
    z = tracks[:, :, 2]
    if z.shape != (6, len(m.frames)):
        raise ValueError("six fixed tracks required")
    obs = axes(m)
    reach(t, s, d, obs, tracks)
    edge(t, s, d)
    foot = pose(m)
    anchored(t, s, d, obs, tracks, foot)
    protect(t, s, d, obs, tracks, foot)
    final = d.masks["incomplete"]
    old = s.masks["base"]
    keep = d.masks["bounded_foot"]
    if (final & ~(keep & gate)).any():
        raise ValueError("non-nested masks")
    valid = t.f["valid"] & (t.f["quality"] == 0)
    hips = m.xyz[:, m.names.index("Hips"), :2]
    fast = speed(hips, valid, t.cuts, m.dt) >= 2.0
    ms = levels(t, z)
    out = []

    def report(scope, a, b, i, k):
        for label in ARMS:
            out.append(
                dict(
                    take=m.take,
                    scope=scope,
                    arm=label,
                    left=a,
                    right=b,
                    start=i,
                    end=k,
                    frames=k - i,
                    gained=int((final[i:k] & ~old[i:k]).sum()),
                    **check(z, m.dt, ms[label], t.cuts, (a, b), (i, k)),
                )
            )

    for scope, y in (
        ("original", old),
        ("candidate", final),
        ("sustained", final & fast),
        ("bout", fast),
    ):
        big = long_mask(y, t.cuts, m.dt)
        for a, b in ranges(big, cut_edges=t.cuts):
            report(scope, a, b, a, b)
            if scope == "bout":
                for _, u, v, _, cut in gap_runs(keep[a:b], t.cuts[a:b]):
                    if not cut and u < v:
                        report("gap", a, b, a + u, a + v)
    return {"spans": out}


def raw_summary(pack):
    rows = pack["spans"]
    totals = []
    by_key = defaultdict(dict)
    for row in rows:
        key = (row["take"], row["scope"], row["left"], row["right"], row["start"], row["end"])
        if row["arm"] in by_key[key]:
            raise ValueError("duplicate ballistics result")
        by_key[key][row["arm"]] = row
        for k in ("common", "reference"):
            if not row["centers"]:
                if row[k + "_nm"] != "":
                    raise ValueError("zero presented as evidence")
                continue
            a, b, c = [row[k + "_" + i] for i in "ijk"]
            if not (row["left"] <= a < b < c < row["right"] and row["start"] <= b < row["end"]):
                raise ValueError("witness escaped interval")
        if row["centers"] and row["common_nm"] > row["reference_nm"]:
            raise ArithmeticError("invalid common bound")
    for group in by_key.values():
        if set(group) != set(ARMS):
            raise ValueError("missing visibility control")
        for key in ("centers", "common_nm", "reference_nm"):
            values = [group[label][key] for label in ARMS if group[label][key] != ""]
            if values != sorted(values, reverse=True):
                raise ArithmeticError("non-monotone clearance")
    for scope, label in product(SCOPES, ARMS):
        subset = [r for r in rows if r["scope"] == scope and r["arm"] == label]
        eligible = [r for r in subset if r["centers"]]
        if len(subset) != dict(original=70, candidate=82, sustained=6, bout=84, gap=517)[scope]:
            raise ValueError("unexpected source selection")
        totals.append(
            dict(
                scope=scope,
                arm=label,
                segments=len(subset),
                observable=len(eligible),
                centers=sum(r["centers"] for r in subset),
                frames=sum(r["frames"] for r in subset),
                **{
                    k + "_over3": sum(r[k + "_nm"] > 3000000 for r in eligible)
                    for k in ("reference", "common")
                },
                **{
                    k + "_max_nm": max((r[k + "_nm"] for r in eligible), default="")
                    for k in ("reference", "common")
                },
            )
        )
    return dict(spans=rows, summary=totals)
