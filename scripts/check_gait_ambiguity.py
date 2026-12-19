"""Recreate every wholly retained perturbed synthetic flight.

Fit a gravity-only position trajectory to the *interior samples only*.
Solving for allowable slopes per axis gives an exact L-infinity error;
we also build a trajectory to verify feasibility at the reported tolerance.
This cannot certify stance continuity or angular balance.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motionclean.core import ranges
from motionclean.dynamics import G
from motionclean.gait_challenge import build, controls
from motionclean.kinematics import com_prior

if __package__:
    from . import check_gait as g
    from . import check_speed as sp
    from .gait_witnesses import inventory, remove_unanchored
else:
    import check_gait as g
    import check_speed as sp
    from gait_witnesses import inventory, remove_unanchored


def segment(track, dt):
    """Find an affine approximation to the gravity-corrected samples."""
    if (
        track.ndim != 2
        or track.shape[1] != 3
        or not 0 < dt < np.inf
        or not np.isfinite(track).all()
        or not len(track)
    ):
        raise ValueError("expected finite 3D positions")
    if len(track) < 3:
        return 0.0
    t = np.arange(len(track)) * dt
    v = track - track[:1]
    v[:, 2] += G * t * t / 2
    a, b = np.triu_indices(len(t), 1)
    width = (t[b] - t[a])[:, None]
    dy = v[b] - v[a]

    def bounds(radius):
        return ((dy - 2 * radius) / width).max(axis=0), ((dy + 2 * radius) / width).min(axis=0)

    lo, hi = 0.0, float(abs(v).max()) + 1e-14
    for _ in range(48):
        e = (lo + hi) * 0.5
        p, q = bounds(e)
        if (p <= q).all():
            hi = e
        else:
            lo = e
    a0, a1 = bounds(hi)
    slope = 0.5 * (a0 + a1)
    residual = v - t[:, None] * slope
    shift = 0.5 * (residual.min(axis=0) + residual.max(axis=0))
    approximation = t[:, None] * slope + shift
    g.need(np.all(np.abs(v - approximation) <= hi + 1e-12), "no position witness")
    approximation[:, 2] -= G * t * t / 2
    np.testing.assert_allclose(
        np.diff(approximation, axis=0, n=2),
        np.tile([0, 0, -G * dt**2], (len(t) - 2, 1)),
        rtol=0,
        atol=1e-12,
    )
    return hi


def changed(panel, kind, value):
    return (
        (panel == "support" and kind != "arc")
        or (panel == "scale" and value != 1)
        or (panel == "skim" and (kind != "plain" or value != 1))
        or (panel == "flight" and kind not in ("gravity", "hover", "stall"))
        or panel in ("vary", "rotate")
    )


def whole_motion(job):
    """Fit full translation on the specified periodic synthetic contact schedule."""
    from motionclean.gait_controls import sequence
    from motionclean.gait_moments import solve

    _, _, _, hz, phase, kw = job
    trial = build(job)
    original = sequence("gravity", fps=hz, phase=phase, **kw)
    stalled = sequence("stall", fps=hz, phase=phase, **kw)
    n = len(original.motion.frames)
    step = hz * kw["stride"] / 30
    stance = step - hz * kw["airtime"] / 30
    # Intersect the analytical support span with each inter-sample cell.
    if stance < 1 or step - stance < 1:
        raise ValueError("contact calendar needs separate stance and flight cells")
    t = np.arange(n - 1)
    start = phase + step * np.floor((t + 1 - phase) / step) - t
    windows = np.clip(np.stack((start, start + stance), axis=1), 0, 1)
    report = {}
    for case, control in (("gravity", original), ("modified", trial), ("stall", stalled)):
        for key in ("toe", "heel", "air"):
            np.testing.assert_allclose(getattr(control, key), getattr(trial, key), atol=1e-8, rtol=0)
        value = solve(com_prior(control.motion)[None], 1 / hz, windows)
        report[case] = dict(lower_mm=round(1e3 * value.lower, 6), upper_mm=round(1e3 * value.upper, 6))
    return report


def check():
    g.provenance("run-gait-end-ik")
    rows = g.table("run-gait-end-ik/cases")
    count = Counter()
    worst = [0.0, 0.0]
    core_count = 0
    frames = 0
    fresh = 0
    new_full = 0
    timings = {}
    for row, job in zip(rows, controls(), strict=True):
        panel, kind, value, hz, phase, _ = job
        g.need(
            (panel, kind, hz, phase) == (row["panel"], row["kind"], int(row["hz"]), float(row["phase"]))
            and abs(value - float(row["value"])) < 1e-7,
            "control order",
        )
        if not int(row["incomplete_full"]) or not changed(panel, kind, value):
            continue
        c = build(job)
        n = int(row["frames"])
        g.need(c.air.sum() == n == int(row["incomplete_kept"]), "target mismatch")
        xyz = com_prior(c.motion)
        height = np.minimum(c.toe[:, :, 1], c.heel[:, :, 1]).min(axis=1)
        count[panel + "/" + kind] += 1
        frames += n
        fresh += int(row["incomplete_gain"])
        if not int(row["original_full"]):
            new_full += 1
            triple = whole_motion(job)
            g.need(triple["gravity"]["upper_mm"] < 1e-5, "gravity control")
            g.need(
                triple["modified"]["upper_mm"] < 3 < triple["stall"]["lower_mm"], "position sensitivity"
            )
            timings[panel + "/" + kind] = triple
        core = False
        for i, mask in enumerate([c.air, c.air & (height > 0.003 + 1e-9)]):
            for a, b in ranges(mask):
                if i and b - a >= 3:
                    core = True
                worst[i] = max(segment(xyz[a:b], 1 / hz), worst[i])
        core_count += int(core)
    g.need(sum(count.values()) == 62 and frames == 456, "missing retained challenge")
    g.need(worst[0] < 0.003 and core_count > 0, "position budget")
    g.need(new_full == len(timings) == 2, "changed set of newly accepted controls")
    return dict(
        full_recording_reference_only=timings,
        whole_by_family=dict(count),
        samples=frames,
        new_samples=fresh,
        new_whole=new_full,
        with_three_clear_samples=core_count,
        interior_only_mm=[round(x * 1000, 6) for x in worst],
    )


def replay(m):
    """Rebuild every decision from motion alone, independent of evaluation labels."""
    from motionclean.gait_anchor import pose
    from motionclean.gait_incline import score
    from motionclean.gait_rigid import axes
    from motionclean.gait_truncation import evaluate
    from motionclean.run_flight import trace
    from motionclean.run_gait import plan

    t, d = score(m)
    # Capture does not store the per-cycle reports. Recompute them from the source.
    observed = trace(m)
    s = plan(m, observed, sweep=False)
    np.testing.assert_array_equal(t.cuts, observed.cuts)
    np.testing.assert_array_equal(t.contact, observed.contact)
    np.testing.assert_array_equal(s.masks["base"], d.masks["original"])
    evaluate(t, s, d, axes(m), d.scores["tracks"], pose(m))
    base, final = (d.masks[k] for k in ("original", "incomplete"))
    cuts = set(np.flatnonzero(t.cuts))
    logs = inventory(s.periods, s.flights, cuts, len(base))
    strict = base & final
    for a, b in sp.intervals(final & ~base, cuts):
        if any(i <= a and b <= j and vote == 6 and valid for i, j, vote, valid in logs):
            strict[a:b] = True
    strict = remove_unanchored(strict, t.contact, cuts)
    conflict = s.flags["rejected"] | s.flags["unassigned"] | s.flags["disagree"]
    return t, cuts, base, final, strict, conflict


def inspect_control(args):
    """Select the edited samples only after the decisions are fixed."""
    row, job, label = args
    c = build(job)
    m = c.motion
    t, cuts, base, final, strict, conflict = replay(m)
    target = c.air
    g.need(target.sum() == int(row["frames"]) > 0, "empty or mismatched target")
    records = {}
    parents = {}
    for key, x in (("original", base), ("incomplete", final), ("cycle_all", strict)):
        for symmetric in (False, True):
            name = "symmetric_" + key if symmetric else key
            y = remove_unanchored(x & ~conflict, t.contact, cuts) if symmetric else x
            z = sp.long(y, cuts, m.dt)
            if key == "original":
                parents[symmetric] = (y, z)
            ref, ref_long = parents[symmetric]
            if name in ("original", "incomplete"):
                for suffix, value in (
                    ("kept", y[target].sum()),
                    ("long", z[target].sum()),
                    ("full", y[target].all()),
                ):
                    g.need(int(row[name + "_" + suffix]) == int(value), f"{job} {name} {suffix} changed")
            records[name] = Counter(
                cases=1,
                frames=int(target.sum()),
                raw=int(y[target].sum()),
                long=int(z[target].sum()),
                complete=int(y[target].all()),
                complete_long=int(z[target].all()),
                exposed=int(y[target].any()),
                exposed_long=int(z[target].any()),
                gained=int((target & y & ~ref).sum()),
                lost=int((target & ref & ~y).sum()),
                new_long=int((target & z & ~ref_long).sum()),
                lost_long=int((target & ref_long & ~z).sum()),
                entered_long=int((target & z).any() and not (target & ref_long).any()),
                new_whole_long=int(z[target].all() and not ref_long[target].all()),
            )
    return label, records, int(row["incomplete_full"])


def jobs():
    for row, job in zip(g.table("run-gait-end-ik/cases"), controls(), strict=True):
        panel, kind, v, *_ = job
        if changed(panel, kind, v):
            yield row, job, "perturbed"
        elif kind == "gravity" and panel in ("flight", "low"):
            yield row, job, panel


def symmetric_controls(workers):
    """Count all perturbed trials before separating the retained subset."""
    result = defaultdict(lambda: defaultdict(Counter))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label, records, full in pool.map(inspect_control, jobs(), chunksize=3):
            for k, r in records.items():
                result[label][k].update(r)
                if label == "perturbed" and full:
                    result["perturbed_full_subset"][k].update(r)
    for label, n in (("low", 60), ("flight", 12), ("perturbed", 1032), ("perturbed_full_subset", 62)):
        g.need(result[label]["original"]["cases"] == n, "incomplete control set")
        for name, r in result[label].items():
            baseline = result[label][
                "symmetric_original" if name.startswith("symmetric_") else "original"
            ]
            g.need(
                r["long"] == baseline["long"] + r["new_long"] - r["lost_long"], "long position balance"
            )
            g.need(r["raw"] == baseline["raw"] + r["gained"] - r["lost"], "raw position balance")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--symmetric", action="store_true", help="replay all gravity and modified flights"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    args = parser.parse_args()
    output = check()
    if args.symmetric:
        output["controls"] = symmetric_controls(args.workers)
    print(json.dumps(output, indent=2, sort_keys=True))
