"""Independent short-flight audit and repeatable COM noise calibration."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import validate
from .core import digest, read, write
from .dynamics import G
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped, table
from .run_confidence import SIGMA, score, timing, trajectory
from .run_exchange import GRID, runner
from .run_flight import LIMIT, finite, trace
from .run_ik import PROFILES, exchange
from .run_joint import ARMS, plan
from .run_joint_report import SOURCE, structural
from .run_level_study import read_csv
from .run_mechanics import DEFAULT, landmarks
from .run_phase import intervals, roll
from .run_phase_controls import templates
from .segment_model import PRIOR_NAMES, prior_inputs, segment_geometry
from .shallow_audit import cases, make

ARCS = {
    "gravity": {},
    "uniform": {"arc": 0.0},
    "lateral": {"horizontal": 0.3},
    "lat20": {"horizontal": 0.2},
    "cancel20": {"alternate": 0.20},
    "cancel275": {"alternate": 0.275},
    "cancel29": {"alternate": 0.29},
    "cancel45": {"alternate": 0.45},
    "cancel75": {"alternate": 0.75},
}
PRIOR = ("initial", "brake", "swing", "both")
METHODS = (*ARMS, "time_grid", "time_shift", "no_roll", "no_local", "joint_100", "joint_200")


def evaluate(m, focus, special, *, sweep=True):
    """Keep event, frame and known force-error denominators distinct."""
    t = trace(m)
    r = plan(m, t, sweep=sweep)
    base = r.masks["base"]
    relevant = [e for e in r.events if focus[e["start"] : e["end"]].any()]
    checks = dict(
        cases=1,
        frames=int(focus.sum()),
        special=int(special.sum()),
        opportunity=int(bool(relevant)),
        flanked=int(any(e["flanked"] for e in relevant)),
        quality=int(np.any(t.f["quality"][focus])),
        terrain=int(np.any(t.f["terrain"][focus] != 1)),
        contact=int(t.contact[focus].any()),
        height_flag=int(r.flags["all"][focus].sum()),
        strict_free=int(any(e["free"] for e in relevant)),
    )
    for k in METHODS if sweep else ARMS:
        y = r.masks[k] if k in r.masks else r.sweep[k]
        full = y[focus].all()
        checks.update(
            {
                k + "_kept": int(y[focus].sum()),
                k + "_full": int(full),
                k + "_new": int(full and not base[focus].all()),
                k + "_add": int((y & ~base & focus).sum()),
                k + "_lost": int((~y & base & focus).sum()),
                k + "_special": int((y & special).sum()),
                k + "_exposure": int((y & ~base & special).sum()),
            }
        )
    return checks, t


def footprints():
    for n, speed, gap in GRID:
        for k in PRIOR:
            yield k, 30, n, speed, gap, 0.0
    for n, speed, gap, fps in product(range(1, 6), (0.9, 1.2), (0.003, 0.013, 0.028, 0.045), (60, 120)):
        yield "both", fps, n, speed, gap, 0.0
    for n, speed, width in product((1, 2, 3, 4), (0.9, 1.2), (0.108, 0.112, 0.120, 0.130, 0.150)):
        yield "smooth", 30, n, speed, 0.013, width
    for n, speed, gap in product((1, 2), (0.9, 1.2), (0.006, 0.010, 0.012, 0.015, 0.017, 0.019)):
        yield "fast_rise", 30, n, speed, gap, 0.0


def flight(job):
    category, fps, n, v, gap, width = job
    args = {}
    if category in ("brake", "both"):
        args["brake"] = 4.5
    if category in ("swing", "both"):
        args["interval"] = 0.20
    if category == "smooth":
        args["smooth_width"] = width
    if category == "fast_rise":
        args["fast_rise"] = gap
    source = None
    result = []
    modes = ARCS if category not in ("brake", "swing") else ("gravity",)
    for mode in modes:
        if (n == 1 and fps == 30 and mode.startswith("cancel")) or (
            mode in ("cancel20", "cancel275", "cancel29") and category not in ("initial", "both")
        ):
            continue
        m, a, b, demand, h = runner(n, v, gap, fps=fps, **args, **ARCS[mode])
        feet = m.xyz[:, [m.names.index(s + "Ankle_tip") for s in ("Left", "Right")]]
        if source is not None:
            np.testing.assert_allclose(source, feet, atol=1e-9, rtol=0)
        source = feet
        active = (m.frames >= a) & (m.frames < b)
        strength = np.linalg.norm(demand, axis=1)
        if not (h[active] > 0).all() or (mode == "gravity") != (strength.max() < 1e-5):
            raise ArithmeticError("trajectory verification")
        special = np.zeros_like(active)
        special[active] = strength > LIMIT
        row, t = evaluate(m, active, special)
        # Three-point force at the two true contact boundaries. Diagnostic
        # only. The scanner never receives the ground-truth time or height.
        q = np.diff(t.com, n=2, axis=0)[[a - 2, b - 1]] / (G * m.dt**2) + [0, 0, 1]
        friction = np.linalg.norm(q[:, :2], axis=1) / np.maximum(q[:, 2], 1e-12)
        cause = (
            "pass"
            if row["base_full"]
            else next(
                (
                    k
                    for k, on in (
                        ("quality", row["quality"]),
                        ("terrain", row["terrain"]),
                        ("no_transfer", not row["opportunity"]),
                        ("flank", not row["flanked"]),
                        ("mechanics", True),
                    )
                    if on
                ),
                "other",
            )
        )
        result.append(
            dict(
                test=category,
                fps=fps,
                n=n,
                speed=v,
                gap_mm=round(1000 * gap, 2),
                width=width,
                profile=mode,
                true_min_mm=finite(h[active].min(), 1000),
                true_peak_mg=finite(strength.max()),
                boundary_mu=finite(friction.max()),
                cause=cause,
                **row,
            )
        )
    return result


def paired(job):
    fps, n, h, v, sweep = job
    rows = []
    for key in PROFILES:
        if n == 1 and key.startswith("cancel"):
            continue
        m, air, heights = exchange(fps, empty=n, height=h, speed=v, profile=key, sweep=sweep)
        from .kinematics import com_prior

        special = np.zeros_like(air)
        special[1:-1] = (
            np.linalg.norm(np.diff(com_prior(m), n=2, axis=0) / (G * m.dt**2) + [0, 0, 1], axis=1)
            > LIMIT
        )
        special &= air
        row, _ = evaluate(m, air, special, sweep=False)
        rows.append(
            dict(
                fps=fps,
                air30=n,
                first_mm=round(h * 1000, 3),
                speed=v,
                sweep=sweep,
                clearance="low" if heights[air].min() <= 0.010 else "high",
                profile=key,
                **row,
            )
        )
    return rows


def level(job):
    label, fps, levels, direction, mm, step = job
    m, region, mixed = make(job)
    checks, _ = evaluate(m, region, mixed, sweep=False)
    return dict(case=label, fps=fps, levels=levels, direction=direction, rise_mm=mm, step=step, **checks)


def simulation(*, seed=43311, draws=1024):
    """Known phases. The calibrated residual is isolated from the other gates."""
    rng = np.random.default_rng(seed)
    for fps, n in product((30, 60, 120), range(1, 6)):
        dt = 1 / fps
        count = (n + 1) * (fps // 30) - 1
        jitter = rng.normal(size=(draws, count + 2, 3))
        for mode in ARCS:
            if mode.startswith("cancel") and count < 2:
                continue
            required = np.zeros((count, 3))
            if mode.startswith("cancel"):
                w = (-1.0) ** np.arange(count)
                required[:, 0] = (w - w.mean()) * ARCS[mode]["alternate"]
            if mode in ("lat20", "lateral"):
                required[:, 1] = ARCS[mode]["horizontal"]
            if mode == "uniform":
                required[:, 2] = 1.0
            for sigma in (0, 0.1, 0.25, 0.5, 1.0, 2.0):
                trial = required[None] + sigma * 0.001 * np.diff(jitter, n=2, axis=1) / (G * dt**2)
                if not sigma:
                    trial = trial[:1]
                net = np.linalg.norm(trial.mean(1), axis=1)
                point = np.sqrt(np.sum(trial**2, axis=(1, 2)) / count)
                conf = score(trial, dt, SIGMA)
                oracle = score(trial, dt, sigma * 0.001)
                yield dict(
                    fps=fps,
                    n=n,
                    air_samples=count,
                    profile=mode,
                    sigma_mm=sigma,
                    draws=len(trial),
                    raw=int(sum(point <= LIMIT)),
                    calibrated=int(sum(conf <= 1)),
                    calibrated_and_net=int(sum((conf <= 1) & (net <= LIMIT))),
                    known_sigma=int(sum(oracle <= 1)),
                    known_and_net=int(sum((oracle <= 1) & (net <= LIMIT))),
                )


def prior_study(job):
    """One COM model per recording. Contact, quality and initial eligibility stay fixed."""
    archive, root, r = job
    m, _ = load(archive, r["member"])
    if m.sha256 != r["sha256"] or m.take != r["take"]:
        raise ValueError("source mismatch")
    t = trace(m, load_arrays(root / "bridge-r1/masks" / (m.take + ".npz")))
    out = plan(m, t)
    feet = landmarks(t)
    base = out.masks["base"]
    models = {key: np.full_like(t.com, np.nan) for key in PRIOR_NAMES[:6]}
    for a, b in m.pieces(t.f["quality"] != 2, t.f["cut_edges"]):
        body = segment_geometry(m, slice(a, b))
        for key, c in models.items():
            points, mass, _ = prior_inputs(body, key)
            c[a:b] = np.einsum("nkj,k->nj", points, mass / mass.sum())
    active = np.isfinite(models["reference"]).all(1)
    np.testing.assert_allclose(models["reference"][active], t.com[active], atol=1e-12, rtol=0)
    proposals = {k: base.copy() for k in models}
    events = []
    for e, info in zip(intervals(t), out.events, strict=True):
        if not info["prior"] or info["frames"] == info["parent_kept"]:
            continue
        a, b = e.a, e.b
        side, _ = roll(t, feet, e, DEFAULT)
        cap, anchored, _, _ = timing(feet, e, side, m.dt)
        grid = np.where(anchored != 0, DEFAULT.load_cap, 0.0)
        picks = {}
        for key, c in models.items():
            part = c[a - 1 : b + 1]
            ok = all(trajectory(part, m.dt, w, SIGMA)["passed"] for w in (grid, cap))
            if ok:
                proposals[key][a:b] = True
            picks[key] = int(ok)
        events.append(dict(take=m.take, start=a, end=b, votes=sum(picks.values()), **picks))
    np.testing.assert_array_equal(out.masks["CJ"], proposals["reference"])
    votes = np.stack(list(proposals.values())).sum(0)
    proposals.update(any=votes > 0, majority=votes > len(models) // 2, all=votes == len(models))
    rows = [
        dict(
            take=m.take,
            model=k,
            **structural(base, y, t.cuts, m.dt),
            lost_reference=int((~y & out.masks["CJ"]).sum()),
            added_reference=int((y & ~out.masks["CJ"]).sum()),
        )
        for k, y in proposals.items()
    ]
    return rows, events


def crosscheck(root, rows):
    parent = root / SOURCE
    checks = read(parent / "checksums.json")
    if (
        digest(parent / "matched.csv") != checks["matched.csv"]
        or digest(parent / "receipt.json") != checks["receipt.json"]
    ):
        raise ValueError("changed control parent")
    previous = read_csv(parent, "matched.csv")
    for r, f in zip(rows, previous, strict=True):
        if any(
            str(r[k]) != f[k]
            for k in (
                "fps",
                "air30",
                "first_mm",
                "speed",
                "sweep",
                "clearance",
                "profile",
                "special",
                "frames",
            )
        ):
            raise ValueError("mismatched input")
        if r["base_full"] != int(f["rms_attach_full"]) or r["base_kept"] != int(f["baseline"]) + int(
            f["rms_attach_add"]
        ):
            raise ValueError("changed baseline")


def study(archive, root, dest, workers):
    if dest.exists() or not 1 <= workers <= 4:
        raise ValueError("output or workers")
    start = perf_counter()
    env = environment()
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("archive changed")
    looks = [(archive, root, r) for r in records.values() if r["family"] == "run"]
    priors = []
    decisions = []
    for values, events in parallel(prior_study, looks, workers):
        priors.extend(values)
        decisions.extend(events)
    print("priors", len(priors), round(perf_counter() - start, 2), flush=True)
    tables = dict(
        model=priors,
        votes=decisions,
        noise=list(simulation()),
        models=grouped(priors, ("model",), skip=("take",)),
    )
    for key, process, items in (
        ("flight", flight, footprints()),
        ("paired", paired, templates()),
        ("level", level, cases()),
    ):
        rows = []
        for i, entry in enumerate(parallel(process, list(items), workers), 1):
            rows.extend(entry if isinstance(entry, list) else [entry])
            if i % 50 == 0:
                print(key, i, len(rows), round(perf_counter() - start, 2), flush=True)
        tables[key] = rows
        print(key, "total", len(rows), flush=True)
    crosscheck(root, tables["paired"])
    tables["rates"] = grouped(
        tables["flight"],
        ("test", "fps", "profile"),
        skip=("n", "speed", "gap_mm", "width", "true_min_mm", "true_peak_mg", "boundary_mu", "cause"),
    )
    tables["pairs"] = grouped(
        tables["paired"], ("fps", "clearance", "profile"), skip=("air30", "first_mm", "speed", "sweep")
    )
    tables["levels"] = grouped(
        tables["level"], ("case", "levels", "rise_mm"), skip=("fps", "direction", "step")
    )
    dest.mkdir(parents=True, exist_ok=False)
    for key, rows in tables.items():
        table(dest, key, rows)
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            parent=digest(root / SOURCE / "checksums.json"),
            methods=METHODS,
            seed=43311,
            draws=1024,
            sigma_m=SIGMA,
            workers=workers,
            rows={k: len(v) for k, v in tables.items()},
            wall_s=round(perf_counter() - start, 3),
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    study(args.archive, args.root, args.dest, args.workers)
