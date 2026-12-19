"""Evaluate common and isolated vertical impacts without a lower-body label."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest
from .gait_bank import capture, inputs
from .gait_controls import sequence
from .gait_impact import dips, pitch_ratio, screen
from .gait_study import PARENT, records
from .gait_trials import get
from .inventory import environment, parallel
from .lafan import ARCHIVE_SHA256
from .lafan_report import grouped
from .run_flight import finite, trace
from .run_gait import plan
from .run_gait_report import long_mask, save
from .run_intervention import rooted

PANELS = (
    "base",
    "located",
    "alone20",
    "alone22",
    "alone25",
    "joint22",
    "joint25",
    "test_body_only",
    "test_toe_only",
    "test_below10",
    "test_common8",
    "test_common12",
    "test_ring",
    "partial",
    "screen",
    "limited",
    "screen_weak",
)


def measure(m, t):
    s = plan(m, t)
    pack, _ = capture(m, t, s, full=False)
    return screen(*inputs(pack), pitch_ratio(m))


def indices(t, d, seed, quota=16):
    """Select intact, separated, near-plane landings before editing."""
    active = long_mask(d.masks["partial"], t.cuts, t.f["dt"])
    eligible = (
        (t.side != 0) & (t.side != 4) & np.isfinite(t.z).all(1) & (np.abs(t.z[:, :2].min(1)) < 0.006)
    )
    eligible[:5] = eligible[-5:] = False
    hits = []
    for j in np.random.default_rng(seed).permutation(np.flatnonzero(eligible & active)):
        if not active[j - 3 : j + 4].all() or t.cuts[j - 3 : j + 4].any():
            continue
        if all(abs(j - i) > 45 for i in hits):
            hits.append(int(j))
            if len(hits) == quota:
                break
    if len(hits) != quota:
        raise ValueError("insufficient independent landing points")
    return sorted(hits)


def dip_control(m, t, locations, target, width):
    n = len(t.keep)
    delta = np.zeros((n, 3))
    if target:
        for j in locations:
            values = t.z[j : j + width, :2].min(1)
            delta[j : j + width, 2] = -target * 0.001 - values
        out = rooted(m, 0, n, delta)
        scan = trace(out)
    else:
        out = m
        scan = t
    return scan, measure(out, scan), delta


def real(job):
    archive, root, r, index, target, width, individual = job
    m, t = get(archive, root, r["member"], r["take"], r["sha256"])
    scan, d, delta = dip_control(m, t, index, target, width)
    com, foot, depth = dips(scan)
    rows = []
    for j in index:
        fields = dict(
            take=m.take,
            frame=j,
            width=width,
            setting="single" if individual else "batch",
            target_mm=target,
            root_mm=finite(delta[j, 2], 1000),
            effective_mm=finite(depth[j], 1000),
            prior_mm=finite(t.z[j, :2].min(), 1000),
            com_dip_mm=finite(com[j], 1000),
            toe_dip_mm=finite(foot[j], 1000),
            force_z=finite(d.scores["q"][j, 2]),
            quality=int(scan.f["quality"][j] != 0),
            cut=int(scan.cuts[j : j + 2].any()),
            observed=int(np.isfinite(depth[j])),
        )
        for k in PANELS:
            y = d.masks[k]
            z = long_mask(y, scan.cuts, m.dt)
            rows.append(
                dict(
                    **fields,
                    arm=k,
                    trials=1,
                    center=int(y[j]),
                    long=int(z[j]),
                    frames=width,
                    kept=int(y[j : j + width].sum()),
                    all=int(y[j : j + width].all()),
                )
            )
    return rows


def trial_grid(archive, root, items):
    for i, r in enumerate([r for r in items.values() if r["family"] == "run"]):
        m, t = get(archive, root, r["member"], r["take"], r["sha256"])
        d = measure(m, t)
        where = indices(t, d, 13870 + i)
        for width in (1, 2):
            for depth in (0, 8, 12, 16, 19, 21, 24, 30):
                yield archive, root, r, where, depth, width, False
            for j in where:
                yield archive, root, r, [j], 21, width, True


def analytic(job):
    fps, stance, air, phase = job
    c = sequence("gravity", fps=fps, stride=stance + air, airtime=air, phase=phase)
    m = c.motion
    t = trace(m)
    d = measure(m, t)
    q = d.scores["q"]
    ok = (q[:, 2] >= -1e-6) & (q[:, 2] <= 4.0 + 1e-6) & (c.phase < 1e-6)
    rows = []
    for label, y in d.scores["impacts"].items():
        reference = d.masks["partial"] & ok
        rows.append(
            dict(
                fps=fps,
                stance=stance,
                air=air,
                phase=phase,
                rule=label,
                cases=1,
                stance_frames=int(ok.sum()),
                flagged=int((ok & y).sum()),
                original=int(reference.sum()),
                added=int((reference & y).sum()),
                hit=int((reference & y).any()),
            )
        )
    return rows


def study(archive, root, dest, workers):
    if dest.exists() or not 1 <= workers <= 6:
        raise ValueError("destination or worker count")
    start = perf_counter()
    env = environment()
    items = records(archive, root)
    recorded = []
    jobs = list(trial_grid(archive, root, items))
    for j, row in enumerate(parallel(real, jobs, workers), 1):
        recorded.extend(row)
        if j % 8 == 0 or j == len(jobs):
            print("run", j, len(jobs), round(perf_counter() - start), flush=True)
    controls = []
    positive = list(product((30, 60, 120), (2, 3, 4, 5, 7), (3, 4, 5, 6), (0.0, 0.24, 0.5)))
    for j, row in enumerate(parallel(analytic, positive, workers), 1):
        controls.extend(row)
        if j % 20 == 0:
            print("control", j, len(positive), round(perf_counter() - start), flush=True)
    meta = (
        "take",
        "frame",
        "prior_mm",
        "root_mm",
        "effective_mm",
        "com_dip_mm",
        "toe_dip_mm",
        "force_z",
    )
    summary = grouped(recorded, ("target_mm", "setting", "width", "arm"), skip=meta)
    simulated = grouped(controls, ("fps", "rule"), skip=("stance", "air", "phase"))
    save(
        dest,
        dict(cases=recorded, summary=summary, controls=controls, by_rate=simulated),
        dict(
            panel="strike",
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            environment=env,
            parent=digest(root / PARENT / "checksums.json"),
            workers=workers,
            elapsed_s=round(perf_counter() - start, 2),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "root", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=2)
    study(**vars(p.parse_args()))
