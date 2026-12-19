"""Compare retention and complete-segment sampling on the frozen non-test inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, lines, ranges, read, rows, write
from .coverage import Coverage, extract, fit_grid, sample_comparison
from .inventory import environment, frozen, load_arrays, load_source, parallel
from .pipeline import verify_snapshot
from .score_a import verify


def _cache(job):
    meta, root, scan, out = job
    uid = meta["id"]
    if meta["split"] not in ("development", "calibration"):
        raise ValueError("development or calibration only")
    m = load_source(root, meta)
    z = load_arrays(scan / "cache" / (uid + ".b.npz"))
    values = extract(m, z)
    with (out / "features" / (uid + ".npz")).open("xb") as f:
        np.savez_compressed(f, **values)
    return uid


def _views(x, s, arms):
    """Pair the unaltered selection with its own discontinuities and center mask."""
    if any(not np.array_equal(x[k], s[k]) for k in ("dt", "frame", "time")) or not np.array_equal(
        x["valid"], s["native"]
    ):
        raise ValueError("source and paired denominator do not match")
    pairs = {
        "raw_kept": ("raw_centers", "raw_cut"),
        "legacy_kept": ("legacy_centers", "raw_cut"),
        "quality": ("quality_centers", "quality_cut"),
        "fusion_quality": ("fusion_quality_centers", "fusion_cut"),
        "joint": ("joint_centers", "joint_cut"),
        **{name: (name + "_centers", "common_cut") for name in arms},
    }
    views = {k: s[k] for k in ("native", "raw_pass", "hoi", "terrain", "scene_union")}
    cuts = {"raw_pass": s["raw_cut"], **{k: s["fusion_cut"] for k in ("hoi", "terrain", "scene_union")}}
    centers = {"native_centers": s["native_centers"]}
    center_cuts = {}
    for name, (center, boundary) in pairs.items():
        if (s[center] & ~(s[name] & s["native_centers"])).any():
            raise ValueError("out-of-view sampling center in " + name)
        views[name], cuts[name] = s[name], s[boundary]
        centers[center], center_cuts[center] = s[center], s[boundary]
    return views, cuts, centers, center_cuts


def _sample_input(x, s):
    """Use entire flat segments with at least one safe center. Never trim to budget."""
    mask = np.zeros_like(s["native"])
    cuts = x["cut_edges"] | s["joint_cut"]
    eligible = s["joint"] & x["valid"] & (x["span"] >= 0)
    for a, b in ranges(eligible, x["frame"], x["time"], float(x["dt"]), cuts):
        if s["joint_centers"][a:b].any():
            mask[a:b] = True
    return mask, cuts


def study(run, root, tag, comparison, out, workers=1, budgets=(120.0, 300.0), seed=2026, iterations=240):
    start = perf_counter()
    if len(set(budgets)) != len(budgets) or not all(np.isfinite(b) and b > 0 for b in budgets):
        raise ValueError("distinct positive duration budgets required")
    scan = run / "scans" / tag
    verify_snapshot(scan)
    verify(comparison)
    plan = read(comparison / "protocol.json")
    if (
        plan["source_freeze"] != digest(run / "freeze.json")
        or plan["scan"] != digest(scan / "checksums.json")
        or plan["common_A"] != "A1"
    ):
        raise ValueError("requires the matched A1 scan and paired selection")
    inputs = [r for r in frozen(run) if r["split"] != "test"]
    outcomes = {r["id"]: r["status"] for r in rows(comparison / "results.jsonl")}
    if set(outcomes) != {r["id"] for r in inputs} or len(outcomes) != plan["n"]:
        raise ValueError("take denominator changed")
    valid = [r for r in inputs if outcomes[r["id"]] == "passed"]
    development = [r for r in valid if r["split"] == "development"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "features").mkdir()
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            seed=seed,
            workers=workers,
            iterations=iterations,
            split_counts=Counter(r["split"] for r in inputs),
            paired=Counter(outcomes.values()),
            missing=[r["id"] for r in inputs if outcomes[r["id"]] != "passed"],
            comparison=digest(comparison / "checksums.json"),
            source_freeze=plan["source_freeze"],
            scan=plan["scan"],
            arms=plan["variants"],
            budgets=budgets,
            authority="diagnostic",
            raw_reference="native valid frames of each split, physical features on intact shared A1 only",
            center_reference="native eligible window centers in each split",
            sample_reference="all valid development poses, joint full segments with at least one center",
            note="contact phases are inferred, not measured; no historical exclusions or test data",
        ),
    )
    jobs = [(meta, root, scan, out) for meta in valid]
    for i, _ in enumerate(parallel(_cache, jobs, workers), 1):
        if i % 20 == 0 or i == len(valid):
            print("features", i, len(valid), round(perf_counter() - start, 2), flush=True)

    def features(meta):
        return load_arrays(out / "features" / (meta["id"] + ".npz"))

    def selection(meta):
        return load_arrays(comparison / "takes" / meta["id"] / "selection.npz")

    def fit():
        for m in development:
            x = features(m)
            yield m, x, x["valid"]

    grid = fit_grid(fit())
    write(out / "grid.json", grid)
    full = Coverage(grid)
    center = Coverage(grid)
    for i, m in enumerate(valid, 1):
        x, s = features(m), selection(m)
        views, cuts, centers, center_cuts = _views(x, s, plan["variants"])
        full.add(m, x, {**views, **centers}, reference=x["valid"], cuts={**cuts, **center_cuts})
        center.add(m, x, centers, reference=s["native_centers"], cuts=center_cuts)
        if i % 20 == 0 or i == len(valid):
            print("coverage", i, len(valid), round(perf_counter() - start, 2), flush=True)
    for label, stats in (("raw", full), ("center", center)):
        lines(out / (label + ".jsonl"), stats.rows())
        lines(out / (label + "_families.jsonl"), stats.family_rows())

    def candidates():
        for m in development:
            x, s = features(m), selection(m)
            yield m, x, *_sample_input(x, s)

    sampler = []
    for i, budget in enumerate(budgets):
        result = sample_comparison(grid, candidates(), budget_s=budget, seed=seed, iterations=iterations)
        write(out / f"sampling-{i}.json", result)
        sampler.append(
            {
                k: result.get(k)
                for k in ("status", "budget_s", "matched_trials", "maximum_s", "candidates", "groups")
            }
        )
        print("selection", sampler[-1], round(perf_counter() - start, 2), flush=True)
    write(
        out / "summary.json",
        dict(
            wall_s=perf_counter() - start,
            eligible_takes=len(valid),
            total_takes=len(inputs),
            sampling=sampler,
            raw_rows=len(full.rows()),
            center_rows=len(center.rows()),
        ),
    )
    write(
        out / "checksums.json",
        {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )
    return sampler


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "root", "tag", "comparison", "out"):
        cli.add_argument(arg, type=str if arg == "tag" else Path)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--budgets", type=float, nargs="+", default=[120.0, 300.0])
    cli.add_argument("--iterations", type=int, default=240)
    cli.add_argument("--seed", type=int, default=2026)
    study(**vars(cli.parse_args()))
