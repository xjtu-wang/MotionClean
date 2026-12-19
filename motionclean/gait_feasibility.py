"""Independent checks of the review queue, full clips and gait cycles.

Even a feasible witness concerns only translation. Bounds here never edit a
clip, lower an inspection priority or construct a training candidate.
"""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

import numpy as np

from .core import ranges
from .gait_moments import solve
from .gait_timing import brackets
from .virtual_foot import foot_ids

FOLDER = Path(__file__).resolve().parents[1] / "evidence" / "lafan" / "run-gait-register"
ARMS = ("half", "point_neighbor", "material", "near", "anywhere")
SIZES = (1, 2, 3, 5, 10, 20)


def material(t):
    """One adjacent observation of the same material point on its own side."""
    n = len(t.keep)
    heel = np.dstack((t.heel_xy, t.z[:, 2:]))
    toe = np.dstack((t.f["sites"][:, foot_ids(t.f), :2], t.z[:, :2]))
    delta = np.linspace(0.0, 1.0, 9)[None, None, :, None]
    p = heel[:, :, None, :] * (1 - delta) + toe[:, :, None, :] * delta
    speed = np.diff(p, axis=0) / t.f["dt"]
    eligible = t.f["valid"] & (t.f["quality"] == 0) & (t.low >= -0.020) & np.isfinite(t.f["plane"])
    paired = eligible[:-1] & eligible[1:] & ~t.cuts[1:]
    low = (p[..., 2] >= -0.020) & (p[..., 2] <= 0.010)
    stable = (np.linalg.norm(speed[..., :2], axis=-1) <= 0.27) & (abs(speed[..., 2]) <= 0.45)
    same = (stable & low[:-1] & low[1:]).any(axis=2) & paired[:, None]
    available = np.zeros(n, bool)
    for j in (0, 1):
        active = t.side & (1 << j) != 0
        available[1:] |= same[:, j] & active[:-1]
        available[:-1] |= same[:, j] & active[1:]
    return available


def calendars(t):
    extra = material(t)
    return dict(
        half=(t.contact, 0.5),
        point_neighbor=(t.contact, 1.0),
        material=(t.contact | extra, 1.0),
        near=(t.contact | (t.low <= 0.01), 1.0),
        anywhere=(np.ones_like(t.contact), 1.0),
    )


def record(tracks, dt, calendar, key, a, b, *, fixed=True, refine=2, active=None):
    state, margin = calendar[key]
    result = solve(
        tracks[:, a:b], dt, brackets(state[a:b], margin), fixed_lower=fixed, refine=refine, active=active
    )
    return dict(
        arm=key,
        start=a,
        end=b,
        samples=b - a,
        checked=int(state[a:b].sum()),
        lower_nm=int(np.floor(result.lower * 1e9)),
        upper_nm=int(np.ceil(result.upper * 1e9)),
        fixed_nm=int(np.floor(result.reference * 1e9)) if fixed else -1,
        peak_mg=round(result.peak * 1000),
        residual_1e12=round(result.residual * 1e12),
    )


def read(name):
    with (FOLDER / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def run(job):
    from .gait_register import raw_views
    from .gait_speed import speed
    from .inventory import load_arrays
    from .run_flight import trace
    from .run_gait import plan
    from .run_gait_report import long_mask

    archive, root, _, _ = job
    m, t, _, d, tracks, gate = raw_views(*job)
    trace0 = trace(m, load_arrays(root / "bridge-r1" / "masks" / (m.take + ".npz")))
    study = plan(m, trace0)
    dt = m.dt
    keep = d.masks["bounded_foot"]
    quick = (
        speed(m.xyz[:, m.names.index("Hips"), :2], t.f["valid"] & (t.f["quality"] == 0), t.cuts, dt) >= 2
    )
    fast = long_mask(quick & keep, t.cuts, dt)
    long = long_mask(keep, t.cuts, dt)
    sets = calendars(trace0)
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(t.f["plane"])
    pieces = []
    for scope, mask in (("sustained", fast), ("mixed", long)):
        for a, b in ranges(mask, cut_edges=t.cuts):
            pieces.append((scope, 0, a, b, b - a))
    for r in read("queue"):
        if (r["take"], r["scope"], r["policy"], r["budget"]) != (
            m.take,
            "sustained",
            "check_load",
            "25",
        ):
            continue
        a, b = int(r["start"]), int(r["end"])
        left, right = int(r["clip_start"]), int(r["clip_end"])
        if keep[a:b].any() or not quick[left:right].all() or not gate[left:right].all():
            raise ValueError("not a comparable fast gap")
        k = int(r["component"])
        gain = int(r["component_gain"])
        if gain:
            pieces.append(("component", k, left, right, gain))
        pieces.append(("gap", k, a - 2, b + 2, gain))

    rows = []
    incremental = []
    for scope, k, a, b, gain in pieces:
        if not 0 <= a < b <= len(keep) or t.cuts[a + 1 : b].any() or not valid[a:b].all():
            raise ValueError("requested section crosses an invalidity")
        for key in ARMS:
            outcome = record(tracks, dt, sets, key, a, b)
            rows.append(dict(take=m.take, scope=scope, component=k, gain=gain, **outcome))
            if scope == "component":
                ok = keep[a:b]
                stages = {
                    "intact": ok[:-2] & ok[1:-1] & ok[2:],
                    "rim": ok[1:-1],
                    "all": np.ones(len(ok) - 2, bool),
                }
                for stage, active in stages.items():
                    trial = (
                        outcome if stage == "all" else record(tracks, dt, sets, key, a, b, active=active)
                    )
                    incremental.append(
                        dict(
                            take=m.take,
                            stage=stage,
                            component=k,
                            gain=gain,
                            equations=int(active.sum()),
                            **trial,
                        )
                    )
    cycles = []
    for c in study.periods:
        a, b = c["start"], c["end"]
        if not valid[a - 1 : b + 1].all() or t.cuts[a : b + 1].any():
            raise ValueError("cycle not intact")
        for key in ARMS:
            outcome = record(tracks, dt, sets, key, a - 1, b + 1, fixed=False)
            cycles.append(
                dict(
                    take=m.take,
                    fast=int(quick[a:b].all()),
                    accepted=int(keep[a:b].all()),
                    long=int(long[a:b].all()),
                    **outcome,
                )
            )
    return dict(segments=rows, cycles=cycles, incremental=incremental)


def raw_summary(pack):
    data = pack["segments"]
    if len(pack["incremental"]) != 3 * 11 * len(ARMS):
        raise ValueError("missing incremental checks")
    cycles = pack["cycles"]
    if len(data) != (81 + 6 + 11 + 21) * len(ARMS) or len(cycles) != 1555 * len(ARMS):
        raise ValueError("missing stride or support segment")
    stats = []
    for key, scope in product(ARMS, ("gap", "component", "sustained", "mixed", "cycles", "fast_cycles")):
        rows = [
            r
            for r in (cycles if scope.endswith("cycles") else data)
            if r["arm"] == key
            and (
                scope == "cycles"
                or (scope == "fast_cycles" and r.get("fast"))
                or r.get("scope") == scope
            )
        ]
        lower = np.array([r["lower_nm"] for r in rows])
        upper = np.array([r["upper_nm"] for r in rows])
        gains = np.array([r.get("gain", 0) for r in rows])
        fixed = np.array([r["fixed_nm"] for r in rows])
        if np.any(lower > upper + 2) or (scope == "component" and gains.sum() != 711):
            raise ArithmeticError("inconsistent bounds")
        for mm in SIZES:
            critical = mm * 1000000
            impossible = lower > critical
            possible = upper <= critical
            if scope == "gap":
                indices = np.array([r["component"] for r in rows])
                impossible = np.isin(indices, np.unique(indices[impossible]))
                possible = ~np.isin(indices, np.unique(indices[~possible]))
            stats.append(
                dict(
                    scope=scope,
                    arm=key,
                    mm=mm,
                    sections=len(rows),
                    frames=int(gains.sum()),
                    ruled_out=int((lower > critical).sum()),
                    uncertain=int(((lower <= critical) & (upper > critical)).sum()),
                    feasible=int((upper <= critical).sum()),
                    fixed_ruled_out=int((fixed > critical).sum()) if (fixed >= 0).all() else -1,
                    ruled_out_frames=int(gains[impossible].sum()),
                    feasible_frames=int(gains[possible].sum()),
                    median_lower_nm=int(np.median(lower)),
                    median_upper_nm=int(np.median(upper)),
                )
            )
    return dict(**pack, summary=stats)
