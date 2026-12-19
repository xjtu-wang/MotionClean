"""Recompute published decisions from source BVH, without reusing the feature caches.

The sealed label store is never opened. Per-source failure details stay on the
evaluation host. The receipt contains no labeling or per-take information.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .build_views import build_views, flat_mask
from .core import digest, edge_mask, encode, lines, read, write
from .inventory import environment, frozen, load_source, parallel
from .pipeline import verify_snapshot
from .quality_scan import MODES, Thresholds, features, quality_scan
from .rawclean import raw_scan
from .scene_scan import SceneConfig, classify, scene_intervals, scene_scan
from .training import Windows, adapt, archival_views


def audit_centers(f, records, independent):
    """Check every possible center using cumulative counts instead of interval erosion."""
    records = [r if "center_start" in r else next(adapt([r])) for r in records]
    frame = f["frame"]
    dt = float(f["dt"])
    w = Windows.from_seconds(dt)
    a, b = w.history + w.derivative, w.future + w.derivative
    ids = np.arange(a, len(frame) - b)
    left, right = ids - a, ids + b + 1
    t = np.diff(f["time"])
    gaps = (np.diff(frame) != 1) | (~np.isfinite(t)) | (t <= 0) | (t > 1.5 * dt)
    valid = f["valid"]
    passed = valid & (f["quality"] == 0)
    legal = {
        "minimum": valid,
        "quality_pool": passed,
        "flat_candidate": passed & flat_mask(f),
        "b_only": valid & flat_mask(independent),
    }
    results = {}
    for name, allowed in legal.items():
        edges = np.r_[False, gaps]
        src = independent if name == "b_only" else f
        if name != "minimum":
            edges |= edge_mask(frame, src.get("cut_edges"))
        if name in ("flat_candidate", "b_only"):
            levels = src["plane"]
            edges[1:] |= ~np.isclose(levels[1:], levels[:-1], atol=1e-9, rtol=0, equal_nan=True)
        invalid = np.r_[0, np.cumsum(~allowed)]
        boundaries = np.r_[0, np.cumsum(edges)]
        expected = np.zeros(len(frame), bool)
        expected[ids] = (invalid[right] == invalid[left]) & (boundaries[right] == boundaries[left + 1])
        actual = np.zeros(len(frame), bool)
        for row in records:
            if row["view"] != name or row["center_start"] is None:
                continue
            i, j = np.searchsorted(frame, [row["center_start"], row["center_end"]])
            if j - i != row["center_end"] - row["center_start"] or actual[i:j].any():
                raise ValueError("overlapping centers or missing frames for " + name)
            actual[i:j] = True
        if not np.array_equal(expected, actual):
            raise ValueError("dependency replay differs for " + name)
        results[name] = int(expected.sum())
    return results


def fresh(meta, motion, params, cal):
    th = Thresholds(**params["thresholds"])
    mode = params["mode"]
    if mode in MODES:
        a = quality_scan(features(motion), mode, th, cal)
    else:
        a, _ = raw_scan(motion, mode, cal, thresholds=th)
    q = a.pop("mask")
    cuts = edge_mask(motion.frames, a["cut_edges"])
    config = SceneConfig.from_snapshot(params["scene"])
    primary, evidence = scene_scan(motion, q, config, cut_edges=cuts)
    primary.update(classify(primary, config, params["variant"]))
    primary["valid"] = motion.valid
    scene = scene_intervals(primary, evidence["assets"])
    # Recompute B-only even for sources with no estimated cuts, as an
    # independent check that uncertain A does not change the B-only export.
    control, _ = scene_scan(motion, np.zeros_like(q), config)
    control.update(classify(control, config, params["variant"]))
    views = build_views(meta, primary, b_only=control)
    if params.get("index_version", 1) < 2:
        views = list(archival_views(views))
    centers = audit_centers(primary, views, control)
    return a, scene, views, centers


def _compare(job):
    root, meta, scans = job
    m = load_source(root, meta)
    results = {}
    for tag, folder, params, cal in scans:
        ref = read(folder / "records" / (meta["id"] + ".json"))
        if ref["sha256"] != m.sha256 or ref["status"] != "passed" or ref["b_only_errors"]:
            raise ValueError("incomplete source or B-only reference")
        a, scene, views, centers = fresh(meta, m, params, cal)
        diff = [
            k
            for k, got, want in (
                ("quality", a, ref["quality"]),
                ("scene", scene, ref["scene"]["scene_intervals"]),
                ("views", views, ref["views"]),
            )
            if encode(got) != encode(want)
        ]
        results[tag] = dict(differences=diff, centers=centers, indexed_ranges=len(views))
    return dict(id=meta["id"], frames=len(m.frames), results=results)


def audit(run, root, out, tags=("pairedA1", "fusion"), workers=1):
    start = perf_counter()
    sources = frozen(run)
    if not sources or not tags or len(set(tags)) != len(tags) or not 1 <= workers <= 8:
        raise ValueError("expected at least one unique scan and 1-8 workers")
    scans = []
    hashes = {}
    for tag in tags:
        if Path(tag).name != tag or tag in ("", ".", ".."):
            raise ValueError("bad tag")
        folder = run / "scans" / tag
        verify_snapshot(folder)
        hashes[tag] = digest(folder / "checksums.json")
        scans.append((tag, folder, read(folder / "params.json"), read(folder / "calibration.json")))
    out.mkdir(parents=True, exist_ok=False)
    results = list(parallel(_compare, [(root, meta, scans) for meta in sources], workers))
    lines(out / "records.jsonl", results)
    counts = {}
    for tag in tags:
        cols = [r["results"][tag] for r in results]
        totals = Counter()
        for r in cols:
            totals.update(r["centers"])
        counts[tag] = dict(
            takes=len(cols),
            differences=Counter(k for r in cols for k in r["differences"]),
            indexed_ranges=sum(r["indexed_ranges"] for r in cols),
            centers=totals,
        )
    snapshot = dict(
        environment=environment(),
        scans=hashes,
        source_freeze=digest(run / "freeze.json"),
        workers=workers,
        wall_s=perf_counter() - start,
        results=counts,
        takes=len(sources),
        frames=sum(r["frames"] for r in results),
        labels_opened=False,
        approved_training_seconds=0,
        status="failed" if any(v["differences"] for v in counts.values()) else "passed",
    )
    write(out / "summary.json", snapshot)
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir())})
    if snapshot["status"] != "passed":
        raise ValueError("source replay differences, inspect the private audit ledger")
    return snapshot


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "root", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--tags", nargs="+", default=["pairedA1", "fusion"])
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    print(encode(audit(**vars(cli.parse_args()))))
