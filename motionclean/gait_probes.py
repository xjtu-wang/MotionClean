"""Same foot placements under altered support, noise and approach angle.

Do not pass the edited location, imposed load, true height or ground
geometry to the stance detector. Test both inherited and new errors.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest
from .gait_admission import BENCHMARK, motion_decision
from .gait_bank import capture, inputs
from .gait_boundary import audit
from .gait_challenge import pinned
from .gait_consistency import assess
from .gait_contrasts import retarget
from .gait_controls import sequence
from .gait_dynamics import norm, required
from .gait_impact import pitch_ratio
from .gait_loads import tests
from .gait_study import PARENT, records
from .inventory import environment, parallel
from .kinematics import com_prior
from .lafan import ARCHIVE_SHA256
from .lafan_report import grouped
from .run_flight import trace
from .run_gait import plan
from .run_gait_report import long_mask, save
from .scene_controls import _motion

LABELS = (
    "base",
    "phase",
    "screen",
    "selected",
    "guarded",
    "check_triplet",
    "balanced",
    "temporal",
    "tight",
    "energy",
)
MODES = (
    "arc",
    "launch_inward",
    "launch_shear",
    "land_inward",
    "land_shear",
    "launch_up",
    "land_up",
    "alternate",
    "positive",
    "negative",
    "extremes",
)


def demand(n, pattern, seed=0):
    """Prescribed dimensionless sample forces, independently of the contact forecast."""
    q = np.zeros((n, 3))
    if pattern == "arc":
        return q
    if pattern.startswith(("launch_", "land_")):
        j = 0 if pattern.startswith("launch_") else -1
        if pattern.endswith("shear"):
            q[j, 1] = 0.65
        else:
            q[j, 2] = 0.65 if pattern.endswith("up") else -0.65
    elif pattern in ("tensile_pair", "tensile_one", "tensile_late", "return_pair"):
        if n != 6:
            raise ValueError("two shifted peaks require six airborne samples")
        q[:, 2] = 0.17
        if pattern != "tensile_late":
            q[0, 2] = -0.65
        if pattern != "tensile_one":
            q[3, 2] = 0.65 if pattern == "return_pair" else -0.65
    elif pattern in MODES:
        high, low = dict(
            alternate=(0.65, -0.23),
            positive=(0.65, 0.16),
            negative=(-0.65, 0.16),
            extremes=(0.65, -0.65),
        )[pattern]
        q[::2, 2] = high
        q[1::2, 2] = low
    elif pattern in ("positive_pair", "opposed_pair", "delayed", "random"):
        rng = np.random.default_rng(seed)
        # Vary horizontal heading, direction, amplitude and peak spacing.
        degree = rng.uniform(0, 2 * np.pi, n)
        q[:, :2] = rng.uniform(0.0, 0.16, (n, 1)) * np.column_stack((np.cos(degree), np.sin(degree)))
        q[:, 2] = rng.uniform(0.145, 0.22, n)
        if pattern == "delayed":
            ids = np.arange(0, n, 3)
        elif pattern == "random":
            ids = np.sort(rng.choice(n, max(2, n // 2), replace=False))
        else:
            ids = np.arange(0, n, 2)
        q[ids, 2] = rng.uniform(0.475, 0.94, len(ids))
        if pattern == "opposed_pair":
            q[ids[1::2], 2] *= -1
        if pattern == "random":
            q[ids, 2] *= rng.choice(np.array([-1.0, 1.0]), len(ids))
    else:
        raise ValueError("unknown force profile")
    return q


def prescribe(c, force):
    """Exact inverse of the boundary-pinned three-point operator."""
    j = np.flatnonzero(c.air)
    if len(j) != len(force) or not len(j) or (np.diff(j) != 1).any():
        raise ValueError("one contiguous flight required")
    left, right = j[0] - 1, j[-1] + 2
    com = com_prior(c.motion)
    delta = pinned(com[left:right], c.motion.dt, force)
    target = c.target.copy()
    target[j] += delta[:, 1:]
    x = np.zeros(len(target))
    x[j] = delta[:, 0]
    controlled = retarget(c, target, x)
    measured = com_prior(controlled.motion)
    np.testing.assert_allclose(required(measured[left:right], c.motion.dt), force, rtol=0, atol=2e-7)
    return controlled


def protocol(extended=False):
    if extended:
        for h, p in product(
            (0.003, 0.005, 0.009, 0.017),
            (0.01, 0.06, 0.12, 0.24, 0.40, 0.50, 0.60, 0.66, 0.67, 0.68, 0.75, 0.93, 0.99),
        ):
            yield "tensile", 30, p, h, 6, 0, 0.0

    # Paired sample-level force edits separated from continuous IK positives.
    for fps, p, h, n in product((30, 60, 120), (0.0, 0.51), (0.005, 0.021, 0.045), (4, 5, 6)):
        yield "edges", fps, p, h, n, 0, 0.0
    rng = np.random.default_rng(672977)
    for j in range(40):
        yield (
            "unequal",
            30,
            float(rng.uniform(0.02, 0.98)),
            (0.005, 0.017, 0.028, 0.043, 0.060)[j % 5],
            int(rng.integers(4, 8)),
            7201 + 19 * j,
            0.0,
        )
    for fps, noise in product((30, 60, 120), (0, 0.25, 0.5, 1.0, 1.5, 2.0)):
        for seed in range(9727, 9739):
            yield "noise", fps, 0.0, 0.035, 5, seed, noise


def evaluate(m):
    t = trace(m)
    s = plan(m, t)
    summary, _ = capture(m, t, s, full=False)
    views = inputs(summary)
    d = assess(*views, pitch_ratio(m))
    tests(*views[:3], d)
    return t, d


def air_job(job):
    panel, hz, phase, height, n, seed, noise, *extra = job
    extended = bool(extra and extra[0])
    args = dict(fps=hz, phase=phase, low_gap=height, clearance=0.09, airtime=n)
    if panel == "noise":
        patterns = ("gravity", "stall")
    elif panel == "tensile":
        patterns = ("arc", "tensile_pair", "tensile_one", "tensile_late", "return_pair")
    elif panel == "unequal":
        patterns = ("arc", "positive_pair", "opposed_pair", "delayed", "random")
    else:
        patterns = MODES
    ref = sequence(**args)
    rows = []
    for j, mode in enumerate(patterns):
        if panel == "noise":
            c = ref if mode == "gravity" else sequence("stall", **args)
            m = c.motion
            shift = np.zeros((len(m.frames), 3))
            shift[:, 2] = np.random.default_rng(seed).uniform(-1, 1, len(shift)) * noise * 0.001
            if noise:
                raw = m.raw.copy()
                raw[:, 2] += shift[:, 2]
                m = _motion(m, m.nodes, raw, hz)
                np.testing.assert_allclose(com_prior(m) - com_prior(c.motion), shift, atol=1e-10)
        else:
            q = demand(int(ref.air.sum()), mode, seed + j)
            c = prescribe(ref, q)
            m = c.motion
        t, d = motion_decision(m) if extended else evaluate(m)
        core = c.air
        baseline = d.masks["base"]
        prev = long_mask(baseline, t.cuts, m.dt)
        original = baseline[core].all() and not (t.cuts[1:] & core[:-1] & core[1:]).any()
        reaction = required(com_prior(c.motion), m.dt)[core[1:-1]]
        peak = norm(reaction) > 0.45
        negative = reaction[:, 2] < -0.45
        v = d.scores["support"]
        for arm in BENCHMARK if extended else LABELS:
            y = d.masks[arm]
            long = long_mask(y, t.cuts, m.dt)
            full = y[core].all() and not (t.cuts[1:] & core[:-1] & core[1:]).any()
            rows.append(
                dict(
                    panel=panel,
                    hz=hz,
                    phase=phase,
                    height_mm=round(height * 1000),
                    steps=n,
                    seed=seed,
                    noise=noise,
                    pattern=mode,
                    arm=arm,
                    trials=1,
                    frames=int(core.sum()),
                    visible=int(np.isfinite(t.low[core]).sum()),
                    quality=int((t.f["quality"][core] != 0).sum()),
                    free=int((~t.contact[core]).sum()),
                    peak=int(peak.sum()),
                    peak_kept=int(y[core][peak].sum()),
                    peak_gain=int((y & ~baseline)[core][peak].sum()),
                    peak_long=int(long[core][peak].sum()),
                    tensile=int(negative.sum()),
                    tensile_kept=int(y[core][negative].sum()),
                    tensile_gain=int((y & ~baseline)[core][negative].sum()),
                    tensile_long=int(long[core][negative].sum()),
                    severe=int(v["severe"][core].sum()),
                    above_mm=int((v["min_change"][core] > 0.001).sum()),
                    kept=int(y[core].sum()),
                    long=int(long[core].sum()),
                    gain=int((y & core & ~baseline).sum()),
                    fresh=int((long & ~prev & core).sum()),
                    full=int(full),
                    added=int(full and not original),
                    whole_long=int(full and long[core].all()),
                    disjoint=int((~core & baseline & ~y).sum()),
                )
            )
    return rows


def tilts():
    for hz, kind, s, phase, (alpha, tilt) in product(
        (30, 60, 120),
        ("box", "stair", "curb"),
        (-1, 1),
        (0.0, 0.39),
        ((0.5, 0.0), (0.82, 0.0), (0.82, 0.025), (1.0, 0.025)),
    ):
        for h in (0.04, 0.08) if kind == "box" else (0.035,) if kind == "stair" else (0.055,):
            yield hz, kind, s * h, phase, alpha, tilt


def level_job(job):
    hz, kind, height, p, frac, tilt, *extra = job
    extended = bool(extra and extra[0])
    c = sequence(kind, height, hz, phase=p, align_toes=True, pitch_fraction=frac, pitch_wave=tilt)
    t, d = motion_decision(c.motion) if extended else evaluate(c.motion)
    kept = {k: d.masks[k] for k in (BENCHMARK if extended else LABELS)}
    return [
        dict(hz=hz, kind=kind, mm=round(height * 1000), phase=p, fraction=frac, tilt=tilt, **row)
        for row in audit(t, c, slice(None), kept)
    ]


def study(archive, root, dest, workers, extended=False):
    if dest.exists() or not 1 <= workers <= 6:
        raise ValueError("new destination and 1–6 workers required")
    start = perf_counter()
    env = environment()
    records(archive, root)
    data = {}
    for name, func, grid in [("cases", air_job, protocol), ("foot", level_job, tilts)]:
        work = [(*x, extended) for x in (grid(extended) if grid is protocol else grid())]
        rows = []
        for i, entry in enumerate(parallel(func, work, workers), 1):
            rows.extend(entry)
            if i % 10 == 0 or i == len(work):
                print(name, i, len(work), round(perf_counter() - start, 1), flush=True)
        data[name] = rows
    data["summary"] = grouped(
        data["cases"],
        ("panel", "pattern", "noise", "arm"),
        skip=("hz", "height_mm", "steps", "seed", "phase"),
    )
    data["by_rate"] = grouped(
        data["cases"],
        ("panel", "pattern", "noise", "arm", "hz", "height_mm"),
        skip=("steps", "seed", "phase"),
    )
    data["tilt"] = grouped(data["foot"], ("kind", "mm", "arm", "fraction", "tilt"), skip=("hz", "phase"))
    save(
        dest,
        data,
        dict(
            panel="local_support",
            extended=extended,
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            parent=digest(root / PARENT / "checksums.json"),
            environment=env,
            workers=workers,
            elapsed_s=round(perf_counter() - start, 2),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "root", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--extended", action="store_true")
    study(**vars(p.parse_args()))
