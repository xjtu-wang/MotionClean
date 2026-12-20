"""Retest the two review tiers under different hypotheses about support timing.

The 24 clips and five known injected failures are selected after screening.
These are stress controls, not estimates of false positives in a population.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from motionclean.gait_controls import sequence
from motionclean.gait_dynamics import required
from motionclean.gait_feasibility import material
from motionclean.gait_moments import solve
from motionclean.gait_probes import prescribe
from motionclean.gait_timing import brackets, phase_windows
from motionclean.gait_tolerance import measures
from motionclean.kinematics import com_prior
from motionclean.lafan import load, members
from motionclean.run_flight import trace
from motionclean.run_gait_report import long_mask
from motionclean.tolerance_controls import cases, control, forces
from motionclean.tolerance_verify import compare, pressure_check
from scripts.run_tolerance_tracker import SOURCE
from scripts.tolerance_inputs import DEST, require

CONDITIONS = ("observed", "low3", "material", "half")
SHIFTS = (0.0, -0.02, 0.02, -0.2, 0.2, -0.35, 0.35)


def timing(t):
    add = material(t)
    return dict(
        observed=(t.contact, 1.0),
        low3=(t.contact | (add & (np.abs(t.low) <= 0.003)), 1.0),
        material=(t.contact | add, 1.0),
        half=(t.contact | add, 0.5),
    )


def bounds(com, dt, calendar, *, ideal=False):
    result = solve(com[None], dt, calendar, facets=16 if ideal else 8, refine=6 if ideal else 2)
    return [int(np.floor(result.lower * 1.0e9)), int(np.ceil(result.upper * 1.0e9))]


def range_bounds(t, cals, a, b):
    require(
        not t.cuts[a + 1 : b].any() and np.ptp(t.f["plane"][a:b]) <= 1.0e-9, "interval crosses boundary"
    )
    return {
        k: bounds(t.com[a:b], t.f["dt"], brackets(mask[a:b], margin))
        for k, (mask, margin) in cals.items()
    }


def prior(name):
    with (DEST / (name + ".csv")).open(newline="") as s:
        return list(csv.DictReader(s))


def clips(archive):
    groups = prior("review_groups")
    joins = {(r["take"], int(r["start"]), int(r["end"])): r for r in prior("joins")}
    names = members(archive)
    for take in SOURCE:
        chosen = [g for g in groups if g["take"] == take]
        if not chosen:
            continue
        m, _ = load(archive, names[take])
        require(m.sha256 == SOURCE[take], "source mismatch")
        t = trace(m)
        cals = timing(t)
        field = measures(t, 10)
        notice = pressure_check(t, field, minimum=0)
        for group in chosen:
            g = int(group["group"])
            a, b = int(group["start"]), int(group["end"])
            complete = range_bounds(t, cals, a, b)
            require(
                complete["material"][1] == round(float(group["merged_upper_mm"]) * 1.0e6),
                "different LP witness for complete clip",
            )
            gaps = []
            for u, v in re.findall(r"\[(\d+),(\d+)\)", group["intervals"]):
                i, j = int(u), int(v)
                item = joins[take, i, j]
                require(
                    item["pressure0"] == "0" and item["practical_solved5"] == "1", "review tier changed"
                )
                lo, hi = int(item["pad_start"]), int(item["pad_end"])
                local = range_bounds(t, cals, lo, hi)
                require(
                    local["material"][1] == round(float(item["upper_mm"]) * 1.0e6),
                    "different LP witness for gap",
                )
                sl = slice(i, j)
                high = t.low_min[sl] > 0.003
                require(notice[sl].any(), "no local load evidence")
                gaps.append(
                    dict(
                        start=i,
                        end=j,
                        context=[lo, hi],
                        bounds=local,
                        extra=int((cals["material"][0][sl] & ~t.contact[sl]).sum()),
                        no_contact=int((~t.contact[sl]).sum()),
                        flagged=int(notice[sl].sum()),
                        across_feet=int(high.sum()),
                        high_force=int((high & ~t.contact[sl] & (field.q[sl, 2] > 0.45)).sum()),
                        peak=round(float(field.q[sl, 2].max()), 6),
                    )
                )
            yield dict(panel="clip", group=g, take=take, start=a, end=b, bounds=complete, gaps=gaps)


def additive(kind, hz, phase, gap, airtime, idx):
    """Keep the genuine support contributions to sampled acceleration at the two ends."""
    c = sequence(
        "gravity",
        fps=hz,
        phase=phase,
        speed=1.07,
        stride=12,
        airtime=airtime,
        low_gap=gap,
        clearance=0.105,
    )
    t = c.air
    i, j = np.flatnonzero(t)[[0, -1]]
    com = com_prior(c.motion)
    q = required(com[i - 1 : j + 2], c.motion.dt)
    # A flat running step has constant support 12/(12-airtime) times body
    # weight and zero flight demand. Check its exact triangular time average.
    scale = hz / 30
    schedule = phase_windows(len(t), 12 * scale, (12 - airtime) * scale, phase)
    a, b = schedule[i - 1 : j + 1].T
    area = (b * b - a * a) / 2
    expected = (area[:-1] + (b - a - area)[1:]) * 12 / (12 - airtime)
    np.testing.assert_allclose(q[:, 2], expected, rtol=0, atol=2e-7)
    np.testing.assert_allclose(q[:, :2], 0, rtol=0, atol=2e-7)
    if kind == "zero":
        y = c.motion
    else:
        y = prescribe(c, q + forces(kind, len(q), idx)).motion
        for name in ("LeftAnkle", "RightAnkle", "LeftAnkle_tip", "RightAnkle_tip"):
            p = c.motion.names.index(name)
            np.testing.assert_allclose(y.xyz[:, p], c.motion.xyz[:, p], rtol=0, atol=1e-8)
    peak = np.linalg.norm(com_prior(y) - com, axis=1).max() * 1000
    return y, t, dict(com_mm=float(peak))


def challenges(*, continuous=False):
    affected = {
        (r["kind"], int(r["group"])): r
        for r in prior("force_trials")
        if r["variant"] == "practical_solved5" and r["new_whole"] == "1"
    }
    for spec in cases():
        if spec[0] != "forces" or (spec[1], spec[-1]) not in affected:
            continue
        _, kind, hz, base, gap, airtime, idx = spec
        origin = affected[kind, idx]
        for shift in SHIFTS:
            phase = (base + shift) % 1
            for signal in (kind, "zero"):
                if continuous:
                    m, target, meta = additive(signal, hz, phase, gap, airtime, idx)
                else:
                    m, target, meta = control(("forces", signal, hz, phase, gap, airtime, idx))
                t, keep = compare(m)
                i, j = np.flatnonzero(target)[[0, -1]] + [0, 1]
                a, b = int(i) - 3, int(j) + 3
                schedule = phase_windows(len(target), hz * 12 / 30, hz * (12 - airtime) / 30, phase)
                ideal = bounds(t.com[a:b], m.dt, schedule[a : b - 1], ideal=True)
                if continuous and signal == "zero":
                    require(ideal[1] <= 2, "inconsistent known support time")
                if not continuous and not shift and signal == kind:
                    require(
                        abs(ideal[1] - round(float(origin["upper_mm"]) * 1e6)) <= 1,
                        "exact timing changed",
                    )
                y0 = keep["incomplete"][target]
                results = {}
                for k in ("incomplete", "guard", "pressure0", "pressure3", "practical_solved5"):
                    y = keep[k][target]
                    long = long_mask(keep[k], t.cuts, m.dt)[target]
                    results[k] = [
                        int(v) for v in (y.sum(), long.sum(), (y & ~y0).sum(), y.all(), long.all())
                    ]
                yield dict(
                    panel="additive" if continuous else "challenge",
                    kind=kind,
                    group=idx,
                    signal=signal,
                    hz=hz,
                    shift=shift,
                    phase=phase,
                    n=int(target.sum()),
                    bounds=ideal,
                    results=results,
                    peak_mm=meta["com_mm"],
                )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("--additive", action="store_true", help="Pair with the exact running trajectory")
    args = ap.parse_args()
    todo = (challenges(continuous=True),) if args.additive else (clips(args.archive), challenges())
    for rows in todo:
        for row in rows:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
