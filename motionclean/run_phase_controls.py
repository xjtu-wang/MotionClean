"""Prescribed foot paths, terrain and noise controls for the Run transfer ablation.

The four original recordings are scored with the same code as the controls.
No predicted interval or control is written back to a training pool.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import validate
from .core import digest, ranges, write
from .dynamics import G
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped, table
from .run_balance import refine
from .run_bound import BOUNDS, risk_variants
from .run_constraints import AUX, constraints, simulation
from .run_flight import LIMIT, finite, trace
from .run_ik import PROFILES, exchange
from .run_phase import score, solve
from .run_phase_trials import ALL, EXTRA, PARENTS, verified
from .scene_controls import _motion, _ramp, control_motion
from .terrain_controls import slope_path, staircase

METHODS = ALL + AUX
RATES = (30, 60, 120)
HEIGHTS = (0.006, 0.009, 0.0101, 0.012, 0.015, 0.01999, 0.02017, 0.024, 0.035, 0.062)
RISES = (0.040, 0.0449, 0.0451, 0.050, 0.055, 0.060, 0.080, 0.170)


def evaluate(m, t):
    main, details, _ = solve(m, t)
    other, rows = refine(m, t)
    if [(r["start"], r["end"]) for r in details] != [(r["start"], r["end"]) for r in rows]:
        raise ValueError("transfer alignment")
    bounds = risk_variants(t, other)
    variants = constraints(t, other, bounds)
    masks = {**main, **{k: other[k] for k in EXTRA}, **bounds, **variants}
    for method, y in masks.items():
        adding = y & ~t.keep
        if np.any(t.keep & ~y) or np.any(adding & (t.contact | ~t.schedule.gate | ~t.x["eligible"])):
            raise ValueError("gate drift " + method)
    return masks, details


def metrics(t, masks, details, focus, special):
    """Score everything in a prescribed interval, including preexisting acceptance."""
    if not focus.any() or np.any(special & ~focus):
        raise ValueError("control interval")
    hits = [d for d in details if focus[d["start"] : d["end"]].any()]
    exact = any(focus.sum() == d["frames"] and focus[d["start"] : d["end"]].all() for d in hits)
    row = dict(
        cases=1,
        frames=int(focus.sum()),
        special=int(special.sum()),
        opportunity=int(bool(hits)),
        aligned=int(exact),
        no_contact=int(not t.contact[focus].any()),
        open_gate=int(t.schedule.gate[focus].all()),
        baseline=int(t.keep[focus].sum()),
        inherited_special=int(t.keep[special].sum()),
    )
    for k, y in masks.items():
        full = y[focus].all()
        row[k + "_full"] = int(full)
        row[k + "_new"] = int(full and not t.keep[focus].all())
        row[k + "_add"] = int((y[focus] & ~t.keep[focus]).sum())
        row[k + "_special"] = int((y[special] & ~t.keep[special]).sum())
    return row


def templates():
    for fps, n, h, speed, sweep in product(RATES, range(1, 6), HEIGHTS, (0.9, 1.15), (0, 0.03, 0.07)):
        if fps != 30 and (speed != 0.9 or h not in (0.006, 0.015, 0.024, 0.035) or sweep == 0.07):
            continue
        yield fps, n, h, speed, sweep


def matched(job):
    fps, n, h, speed, sweep = job
    result = []
    original = None
    for p in PROFILES:
        if n == 1 and p.startswith("cancel"):
            continue
        m, air, level = exchange(fps, empty=n, height=h, speed=speed, profile=p, sweep=sweep)
        feet = m.xyz[
            :, [m.names.index(s + end) for s in ("Left", "Right") for end in ("Ankle", "Ankle_tip")]
        ]
        if original is None:
            original = feet
        np.testing.assert_allclose(original, feet, atol=1e-10, rtol=0)
        t = trace(m)
        masks, details = evaluate(m, t)
        force = np.linalg.norm(np.diff(t.com, n=2, axis=0) / (G * m.dt**2) + [0, 0, 1], axis=1)
        true = np.zeros_like(air)
        true[1:-1] = force > LIMIT
        true &= air
        if not p.startswith("cancel"):
            np.testing.assert_allclose(
                force[air[1:-1]], {"gravity": 0, "lateral": 0.30, "uniform": 1}[p], atol=1e-8
            )
        elif not true.any():
            raise ValueError("missing perturbation")
        row = dict(
            fps=fps,
            air30=n,
            first_mm=round(1000 * h, 3),
            speed=speed,
            sweep=sweep,
            actual_mm=finite(np.min(level[air]), 1000),
            clearance="low" if level[air].min() <= 0.010 else "high",
            profile=p,
            **metrics(t, masks, details, air, true),
        )
        result.append(row)
    return result


def scenes():
    for fps, levels, down, rise, step in product(RATES, (1, 4), (False, True), RISES, (0.52, 1.14)):
        yield "down" if down else "up", fps, rise, levels, step
    for fps, rise in product(RATES, (0, 0.005, 0.008, 0.020)):
        yield "slope", fps, rise, 8, 1.13
    for fps, rise, width in product(RATES, (0.003, 0.012, 0.024, 0.040, 0.060, 0.080), (0.25, 0.60)):
        yield "stationary", fps, rise, 0, width
    for fps, name in product(
        RATES,
        (
            "ballistic",
            "jump_up",
            "hover",
            "stairs",
            "flat_steps",
            "rear_seat",
            "squat",
            "single_lift",
            "alternating_lift",
        ),
    ):
        yield name, fps, 0.0, 0, 0.0


def control(job):
    name, fps, rise, levels, step = job
    special = None
    if name in ("down", "up"):
        m, focus, special = staircase(
            fps,
            levels=levels,
            rise=rise,
            down=name == "down",
            step_s=step,
            swing_s=0.35,
            clearance=0.035,
        )
    elif name == "slope":
        m, focus = slope_path(fps, rise)
    else:
        m = control_motion("static" if name == "stationary" else name, fps)
        time = np.arange(len(m.frames)) / fps
        if name == "stationary":
            raw = m.raw.copy()
            raw[:, 2] += rise * (_ramp(time, 2, step) - _ramp(time, 2.5 + step, step))
            m = _motion(m, m.nodes, raw, fps)
            focus = (time > 2) & (time < 2.5 + 2 * step)
            special = (time > 2 + step) & (time < 2.5 + step)
        elif name in ("hover", "ballistic", "jump_up"):
            focus = (time > 2) & (time < 2.5)
        elif name in ("rear_seat", "squat"):
            focus = (time > 2.35) & (time < 3.65)
        elif name in ("stairs", "flat_steps"):
            focus = ((time >= 1.1) & (time < 2.25)) | ((time >= 5.65) & (time < 6.80))
        else:
            focus = (time >= 1.65) & (time < 3.11)
            if name == "alternating_lift":
                focus |= (time >= 6.25) & (time < 7.71)
    if special is None:
        special = np.zeros_like(focus)
    t = trace(m)
    masks, details = evaluate(m, t)
    return dict(
        scene=name,
        fps=fps,
        rise_mm=round(1000 * rise, 2),
        levels=levels,
        step=step,
        **metrics(t, masks, details, focus, special),
    )


def originals(archive, root):
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("source inventory")
    for name in PARENTS:
        verified(root, name)
    by_take, extra = [], []
    for r in records.values():
        if r["family"] != "run":
            continue
        m, _ = load(archive, r["member"])
        if m.take != r["take"] or m.sha256 != r["sha256"]:
            raise ValueError("source changed")
        t = trace(m, load_arrays(root / "bridge-r1/masks" / (m.take + ".npz")))
        masks, details = evaluate(m, t)
        tested = {k: masks[k] for k in (*BOUNDS, *AUX)}
        for row in score(t, tested, details):
            if row["islands"]:
                raise ValueError("isolated addition")
            by_take.append(dict(take=m.take, **row))
        for k, y in tested.items():
            extra.extend(
                dict(take=m.take, method=k, start=i, end=j, frames=j - i)
                for i, j in ranges(y & ~t.keep, cut_edges=t.cuts)
            )
        print(m.take, len(details), flush=True)
    return by_take, extra


def study(archive, root, dest, workers):
    if dest.exists() or not 1 <= workers <= 4:
        raise ValueError("output or worker count")
    tic = perf_counter()
    env = environment()
    by_take, extra = originals(archive, root)
    pairs = []
    for i, group in enumerate(parallel(matched, list(templates()), workers), 1):
        pairs.extend(group)
        if i % 20 == 0:
            print(
                i, "footprints", len(pairs), "trajectories", round(perf_counter() - tic, 1), flush=True
            )
    environments = list(parallel(control, list(scenes()), workers))
    dest.mkdir(parents=True, exist_ok=False)
    table(dest, "by_take", by_take)
    table(dest, "summary", grouped(by_take, ("method",), skip=("take",)))
    table(dest, "extra", extra)
    table(dest, "matched", pairs)
    table(dest, "scenes", environments)
    table(dest, "noise", simulation())
    table(
        dest,
        "profiles",
        grouped(
            pairs,
            ("fps", "clearance", "profile"),
            skip=("air30", "speed", "first_mm", "sweep", "actual_mm"),
        ),
    )
    table(dest, "topology", grouped(environments, ("scene", "levels", "rise_mm"), skip=("fps", "step")))
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="diagnostic",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            parents={d: digest(root / d / "checksums.json") for d in PARENTS},
            methods=METHODS,
            footprints=len(list(templates())),
            paired_controls=len(pairs),
            scene_controls=len(environments),
            noise_seed=97131,
            workers=workers,
            wall_s=round(perf_counter() - tic, 3),
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})
    print(len(pairs), len(environments), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    study(args.archive, args.root, args.dest, args.workers)
