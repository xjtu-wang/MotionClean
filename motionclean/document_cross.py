"""Rebuild the document subset and the local R2 candidate on the same source clock.

This is a read-only experiment. A cut precedes a frame and never removes it.
The common-support controls fit both scene detectors anew on identical spans.
No robot inputs or training windows are used.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .benchmark_b import legacy_masks, segments
from .build_views import flat_mask
from .hoi_v4 import legacy_features
from .lafan import load, members
from .rawclean import layers, raw_scan
from .scene_scan import SceneConfig, classify, replay_dynamics, scene_features
from .terrain_audit import witnesses


def pack(mask):
    x = np.asarray(mask)
    if x.ndim != 1 or x.dtype != bool:
        raise ValueError("Expected one Boolean per native frame")
    return np.packbits(x).tobytes().hex()


def change(z):
    return np.r_[False, ~np.isclose(z[1:], z[:-1], rtol=0, atol=1e-9, equal_nan=True)]


def quality_pair(m):
    """Keep the full independent scans, including their own floor fits and hints."""
    out = {}
    reason = defaultdict(list)
    for label, mode in [("doc", "rawclean"), ("now", "fusion")]:
        scan, _ = raw_scan(m, mode)
        events = scan["events"]
        q, c = layers(m.frames, events)
        if not np.array_equal(q, scan["mask"]):
            raise AssertionError(mode)
        out[label] = m.valid & (q == 0)
        out[label + "_cut"] = c | ~m.clock_valid
        out[label + "_invalid"] = q == 2
        out[label + "_review"] = q == 1
        for e in events:
            i, j = np.searchsorted(m.frames, [e["start"], e["end"]])
            k = label + "/" + e["action"] + "/" + e.get("module", "a1") + "/" + e["reason"]
            reason[k].append([int(i), int(j)])
        if label == "doc":
            old = events
    return out, dict(reason), old


def local(m, q, cuts):
    cfg = SceneConfig()
    f, _ = scene_features(m, q, cfg, cuts)
    f.update(replay_dynamics(f, cfg))
    f.update(classify(f, cfg, "fusion"))
    return f


def v4(f, domain):
    return domain & ~f["v4_semantic"] & ~f["v4_kinematic"]


def scene_pair(m, out, old):
    """Native exports, equal clocks, common input, and no-A controls."""
    _, doc = legacy_masks(m, old)
    qa = out["now_review"].astype(np.int8) + 2 * out["now_invalid"]
    f = local(m, qa, out["now_cut"])
    q = out["doc"] & out["now"]
    union = out["doc_cut"] | out["now_cut"]
    shared = local(m, 2 * (~q).astype(np.int8), union)
    independent = local(m, np.zeros(len(q), np.int8), np.zeros_like(q))
    fullraw = segments(m, out["doc"], out["doc_cut"], 0.0)
    raw_v4 = legacy_features(m, fullraw)[0]
    current = out["now"] & flat_mask(f)
    allowed = doc["raw_kept"] & ~doc["legacy_sem"] & ~doc["legacy_kin"]
    if not (
        np.array_equal(out["doc"], doc["raw_pass"]) and np.array_equal(out["doc_cut"], doc["raw_cut"])
    ):
        raise AssertionError("Unexpected document cuts")
    out.update(
        doc1=doc["raw_kept"],
        doc_before_final=allowed,
        doc_native=doc["legacy_kept"],
        doc_nogate=v4(raw_v4, out["doc"]),
        now_flat=current,
        floor_change=change(f["plane"]),
        doc_sem=doc["legacy_sem"],
        doc_kin=doc["legacy_kin"],
        current_terrain=f["terrain"] != 1,
        current_edge=f["edge"] | ~f["proposal_guard"],
        current_policy=f["policy_review"],
        current_asset=f["asset_review"] | (f["interaction_bits"] != 0),
        current_conflict=f["conflict"],
        current_slide=f["slide_review"],
        current_unavailable=f["support"] != 2,
        current_no_d=out["now"] & flat_mask({**f, **classify(f, SceneConfig(), "fusion-no-D")}),
        elevated=current & (np.abs(f["plane"]) > 0.10),
    )
    for tag, ev, domain in (("both", shared, q), ("free", independent, m.valid)):
        if not np.array_equal(ev["span"] >= 0, domain):
            raise AssertionError("Inconsistent source intervals")
        out[tag + "_doc"] = v4(ev, domain)
        out[tag + "_now"] = flat_mask(ev) & domain
        out[tag + "_plane"] = change(ev["plane"])
        for name in ("jump", "seat", "step", "platform", "semantic", "kinematic_available"):
            out[tag + "_v4_" + name] = domain & ev["v4_" + name]
    # Cross both quality inputs with both scene rules and the SAME pre/post
    # 1 s gates. Each rejected pose is a hard break in this experiment alone.
    for tag in ("doc", "now"):
        c = out[tag + "_cut"]
        kept = segments(m, out[tag], c, 1.0) >= 0
        paired = local(m, 2 * (~kept).astype(np.int8), c)
        if not np.array_equal(paired["span"] >= 0, kept):
            raise AssertionError("scene spans crossed an excluded pose")
        out[tag + "1"] = kept
        out[tag + "1_v4"] = v4(paired, kept)
        out[tag + "1_flat"] = kept & flat_mask(paired)
        out[tag + "1_plane"] = change(paired["plane"])
    np.testing.assert_array_equal(out["doc1_v4"], out["doc_before_final"])
    w = witnesses(m)
    for key in ("three_up", "three_down", "split_raw_35_10"):
        out[key] = w[key]


def scan(job):
    archive, member = job
    m, meta = load(archive, member)
    if not (
        m.valid.all() and m.clock_valid.all() and np.array_equal(m.frames, np.arange(len(m.frames)))
    ):
        raise AssertionError("Unexpected source clock")
    out, reason, old = quality_pair(m)
    scene_pair(m, out, old)
    return dict(
        take=m.take,
        source=m.sha256,
        n=len(m.frames),
        family=meta["family"],
        dt=m.dt,
        flags={k: pack(v) for k, v in out.items()},
        events=reason,
    )


def run(archive, workers=1):
    if not 1 <= workers <= 4:
        raise ValueError("use 1 to 4 workers")
    jobs = [(archive, member) for member in members(archive).values()]
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(scan, jobs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    for row in run(args.archive, args.workers):
        print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)
