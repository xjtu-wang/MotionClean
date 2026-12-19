"""Rebuild frozen decisions directly from the ZIP without creating another scan.

The caller checks the published manifests. No source intervals, scene masks
or review labels are passed into either the detector or its counterfactuals.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .build_views import build_views
from .core import digest, encode, read, rows
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_scan import analyze
from .lafan_wrench import unpack
from .scene_scan import SceneConfig
from .wrench_ablation import run_arms

SCANS = {
    "global-r1": SceneConfig(terrain_mode="global"),
    "local-r2": SceneConfig(),
    "check-empty-r1": SceneConfig(verify_empty=True),
    "guard-empty-r1": SceneConfig(verify_empty=True, guard_empty=True),
}


def identical(expected, observed, path):
    if expected.keys() != observed.keys():
        raise ValueError(f"field mismatch in {path}: {expected.keys() ^ observed.keys()}")
    for key, value in expected.items():
        np.testing.assert_array_equal(observed[key], value, strict=True, err_msg=f"{path}: {key}")


def _replay(job):
    archive, folder, record = job
    m, meta = load(archive, record["member"])
    if (m.take, m.sha256, len(m.frames), m.dt) != (
        record["take"],
        record["sha256"],
        record["frames"],
        record["dt"],
    ):
        raise ValueError("changed recording or clock")
    path = Path("masks") / (m.take + ".npz")
    out = Counter(takes=1, frames=len(m.frames))
    for name, cfg in SCANS.items():
        scan = folder / name
        computed, quality, f, control = analyze(m, cfg)
        if name == "global-r1":
            # The pre-localization run predates the posture ablation and clean indexes.
            computed.pop("no_posture_veto")
        identical(load_arrays(scan / path), computed, scan / path)
        out["scan_arrays"] += len(computed)
        if name == "global-r1":
            continue
        proposals = build_views(meta, f, b_only=control)
        stored = list(rows(scan / "indexes" / (m.take + ".jsonl")))
        if encode(proposals) != encode(stored):
            raise ValueError(f"index replay changed {scan} {m.take}")
        out["view_rows"] += len(stored)
        expected = read(scan / "boundaries" / (m.take + ".json"))
        keys = ("invalid_frames", "cut_edges", "review_intervals", "quality_intervals")
        boundary = dict(take=m.take, sha256=m.sha256, **{k: quality[k] for k in keys})
        if encode(boundary) != encode(expected):
            raise ValueError(f"quality boundary replay changed {scan} {m.take}")
        out["boundaries"] += 1
        if name == "local-r2":
            fresh = run_arms(m, f, cfg)
            original = unpack(folder / "wrench-r1" / path)
            identical(original.masks, fresh.masks, path)
            identical(original.signals, fresh.signals, path)
            diag = list(rows(folder / "wrench-r1" / "diagnostics" / (m.take + ".jsonl")))
            if encode(diag) != encode(fresh.diagnostics):
                raise ValueError(f"changed physics denominators {m.take}")
            out.update(
                paired_masks=len(original.masks),
                signal_arrays=len(original.signals),
                paired_frame_decisions=len(original.masks) * len(m.frames),
                diagnostics=len(diag),
            )
    return out


def replay(archive, folder, workers):
    if not 1 <= workers <= 4:
        raise ValueError("use one to four replay workers")
    start = perf_counter()
    env = environment()
    listing = members(archive)
    manifests = {}
    for name, scene in SCANS.items():
        params = read(folder / name / "params.json")
        if (
            params["archive_sha256"] != ARCHIVE_SHA256
            or SceneConfig.from_snapshot(params["scene"]) != scene
        ):
            raise ValueError("changed replay settings " + name)
        manifests[name] = digest(folder / name / "checksums.json")
    manifests["wrench-r1"] = digest(folder / "wrench-r1/checksums.json")
    jobs = [(archive, folder, r) for r in rows(folder / "local-r2/takes.jsonl")]
    if len(jobs) != len(listing) or {r["take"]: r["member"] for _, _, r in jobs} != listing:
        raise ValueError("replay denominator changed")
    counts = Counter()
    for i, data in enumerate(parallel(_replay, jobs, workers), 1):
        counts.update(data)
        if i % 10 == 0:
            print(f"raw replay {i}/{len(jobs)}", file=sys.stderr, flush=True)
    if (
        counts["paired_frame_decisions"] != 496672 * 214
        or counts["frames"] != 496672
        or environment() != env
    ):
        raise ValueError("incomplete replay or environment changed")
    return dict(
        counts=counts,
        environment=env,
        inputs=manifests,
        archive_sha256=ARCHIVE_SHA256,
        workers=workers,
        wall_s=round(perf_counter() - start, 3),
    )
