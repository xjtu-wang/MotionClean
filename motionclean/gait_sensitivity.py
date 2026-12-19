"""Re-evaluate finite model assumptions and contact dependence of review-only runs.

The same fixed mass model applies to all the samples of every segment and
to every segment in the corresponding row. No frame is admitted or edited.
"""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path

import numpy as np

from .gait_dynamics import MODELS
from .gait_feasibility import calendars, record
from .gait_moments import solve
from .gait_timing import brackets

ARMS = ("point_neighbor", "material", "close3", "close6", "close10", "near")
ROOT = Path(__file__).resolve().parents[1] / "evidence" / "lafan" / "run-gait-moments"


def schedules(t):
    base = calendars(t)
    added = base["material"][0] & ~t.contact
    for mm in (3, 6, 10):
        base[f"close{mm}"] = (t.contact | (added & (abs(t.low) <= 0.001 * mm + 1.0e-9)), 1.0)
    return {k: base[k] for k in ARMS}


def envelope(tracks, dt, intervals, threshold=0.003, steps=8):
    """Outer necessary and inner sufficient fractions after shortening one flank.

    The one newly hypothesized support sample k has no observed load. Retain
    other windows, but shorten a single adjacent interval [0,1] to the part
    closest to k. A feasible witness here is for the reference mass model.
    """
    if type(steps) is not int or not 1 <= steps <= 24 or not 0 <= threshold < np.inf:
        raise ValueError("finite nonnegative tolerance and positive iteration count required")
    w, j, at_end = intervals
    if not np.array_equal(w[j], [0.0, 1.0]):
        raise ValueError("full interval needed")

    def check(x):
        changed = w.copy()
        changed[j] = (1.0 - x, 1.0) if at_end else (0.0, x)
        return solve(tracks, dt, changed, refine=4)

    empty = check(0.0)
    whole = check(1.0)
    if whole.upper > threshold:
        return None
    out = []
    for key in ("lower", "upper"):
        if getattr(empty, key) <= threshold:
            out.append(0.0)
            continue
        a, b = 0.0, 1.0
        for _ in range(steps):
            m = (a + b) * 0.5
            if getattr(check(m), key) > threshold:
                a = m
            else:
                b = m
        out.append(a if key == "lower" else b)
    # Bound endpoints depend only on a specific exclusion and a specific
    # witness. No monotonicity of the discretised approximations is assumed.
    return int(np.floor(dt * out[0] * 1e6)), int(np.ceil(dt * out[1] * 1e6))


def run(job):
    from .gait_register import raw_views
    from .inventory import load_arrays
    from .run_flight import trace

    _, root, _, _ = job
    m, _, _, d, tracks, gate = raw_views(*job)
    t = trace(m, load_arrays(root / "bridge-r1" / "masks" / (m.take + ".npz")))
    plans = schedules(t)
    keep = d.masks["bounded_foot"]
    values = []
    withdraw = []
    with (ROOT / "segments.csv").open(encoding="utf-8", newline="") as f:
        items = [
            r
            for r in csv.DictReader(f)
            if r["take"] == m.take
            and r["scope"] in ("component", "sustained")
            and r["arm"] == "material"
        ]
    for r in items:
        a, b = int(r["start"]), int(r["end"])
        if not gate[a:b].all() or t.cuts[a + 1 : b].any() or not 0 <= a < b <= len(keep):
            raise ValueError("incomplete queue segment")
        header = dict(take=m.take, component=int(r["component"]), gain=int(r["gain"]), scope=r["scope"])
        y = plans["material"][0]
        for arm in ARMS:
            lower = record(tracks, m.dt, plans, arm, a, b)
            if arm == "material":
                for key in ("lower_nm", "fixed_nm", "upper_nm", "checked"):
                    if abs(lower[key] - int(r[key])) > 2:
                        raise ArithmeticError(f"parent mismatch {key}")
            for i, name in enumerate(MODELS):
                if not i:
                    result = dict(lower, lower_nm=lower["fixed_nm"])
                else:
                    result = record(tracks[i : i + 1], m.dt, plans, arm, a, b, fixed=False)
                result.pop("fixed_nm")
                values.append(dict(**header, model=name, mixed_lower_nm=lower["lower_nm"], **result))
        # Withdraw exactly one additional putative support observation,
        # holding all the other contacts and reference poses fixed.
        for k in np.flatnonzero(y[a:b] & ~t.contact[a:b]) + a:
            reduced = y.copy()
            reduced[k] = False
            response = record(tracks, m.dt, {"remove": (reduced, 1.0)}, "remove", a, b, fixed=False)
            required_us = permitted_us = -1
            if int(r["upper_nm"]) <= 3000000 and response["lower_nm"] > 3000000:
                left = k > a and not y[k - 1]
                right = k + 1 < b and not y[k + 1]
                if left != right:
                    adj = brackets(y[a:b], 1.0)
                    edge = envelope(tracks[:, a:b], m.dt, (adj, k - a - int(left), left))
                    if edge is not None:
                        required_us, permitted_us = edge
            withdraw.append(
                dict(
                    **header,
                    **response,
                    frame=int(k),
                    original=int(keep[k]),
                    min_um=round(t.low[k] * 1e6),
                    max_um=round(t.low_max[k] * 1e6),
                    low_um=round(t.low_min[k] * 1e6),
                    min_us=required_us,
                    max_us=permitted_us,
                )
            )
    return dict(priors=values, withdraw=withdraw)


def raw_summary(pack):
    rows = pack["priors"]
    if len(rows) != 17 * len(ARMS) * len(MODELS):
        raise ValueError("missing sensitivity cells")
    totals = []
    for arm, scope, mm in product(ARMS, ("component", "sustained"), (1, 2, 3, 5, 10)):
        group = [r for r in rows if r["scope"] == scope and r["arm"] == arm]
        for model in MODELS:
            part = [r for r in group if r["model"] == model]
            if len(part) != (11 if scope == "component" else 6):
                raise ValueError("wrong section count")
            if any(
                x["mixed_lower_nm"] > x["lower_nm"] + 10 or x["lower_nm"] > x["upper_nm"] for x in part
            ):
                raise ArithmeticError("inconsistent position bounds")
            limit = mm * 1000000
            yes = [x for x in part if x["upper_nm"] <= limit]
            out = [x for x in part if x["lower_nm"] > limit]
            totals.append(
                dict(
                    arm=arm,
                    scope=scope,
                    mm=mm,
                    model=model,
                    sections=len(part),
                    ruled_out=len(out),
                    feasible=len(yes),
                    uncertain=len(part) - len(yes) - len(out),
                    gain=sum(r["gain"] for r in yes),
                    frames=sum(r["samples"] for r in yes),
                    mixed_excluded=sum(r["mixed_lower_nm"] > limit for r in part),
                )
            )
    return dict(**pack, summary=totals)
