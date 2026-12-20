"""Factorial A × locomotion-filter replay. Rebuild all downstream observations.

No masks from the modified examples are fed back across trials. The scene
callback takes only a quality decision and original cut edges. It does not
receive the perturbation sites, reference labels or solver outcomes.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from motionclean.document_cross import pack
from motionclean.gait_incline import axes, change, detect, evaluate, pose, reach, rigid
from motionclean.gait_speed import speed
from motionclean.gait_tolerance import Review, variants
from motionclean.gait_truncation import evaluate as truncate
from motionclean.lafan import load, members
from motionclean.quality_scan import quality_scan
from motionclean.rawclean import fuse_events, inspect_raw, layers, raw_events
from motionclean.run_flight import trace
from motionclean.run_quality import new_jitter
from motionclean.scene_scan import scene_scan
from motionclean.tolerance_study import validate
from motionclean.tolerance_verify import pressure_check, solution
from scripts.document_thresholds import angular_reversals, challenge, new_sites
from scripts.run_tolerance_damage import source
from scripts.run_tolerance_tracker import SOURCE

JOBS = (
    ("originals", "clean"),
    ("aligned", "jitter_3"),
    ("aligned", "shelf_30"),
    ("fresh", "foot1"),
    ("fresh", "foot3"),
    ("fresh", "jitter_3"),
    ("fresh", "jitter_10"),
    ("fresh", "mixed"),
)
METHODS = ("base", "doc", "amp125", "angular125")


def settings(m):
    a = inspect_raw(m)
    events = fuse_events(a, quality_scan(a["features"], "A1"))
    q, edge = layers(m.frames, events)
    other, legacy = layers(m.frames, raw_events(a))
    fixed = [e for e in events if e["module"] != "jitter"]
    mild, c = layers(m.frames, fixed + new_jitter(a, q, edge, 1.25, 0.4608))
    np.testing.assert_array_equal(c, edge)
    np.testing.assert_array_equal(q == 2, mild == 2)
    guard = np.where(angular_reversals(m, q, edge), q, mild).astype(q.dtype)
    return {
        "base": (q, edge),
        "doc": (other, legacy),
        "amp125": (mild, edge),
        "angular125": (guard, edge),
    }


def rebuild(m, z, c):
    def scene(motion, _default, cfg, _edges):
        return scene_scan(motion, z, cfg, cut_edges=c)[0]

    t, s, d = detect(m, scene_probe=scene)
    np.testing.assert_array_equal(t.f["quality"], z)
    tracks = d.scores["tracks"]
    obs = axes(m)
    rigid(t, s, d, obs, tracks)
    reach(t, s, d, obs, tracks)
    change(t, s, d)
    evaluate(t, s, d, obs, tracks, pose(m))
    d.masks["original"] = s.masks["base"]
    truncate(t, s, d, obs, tracks, pose(m))
    r = Review(t, d)
    masks = variants(r)
    y = {k: masks[k] for k in ("incomplete", "practical")}
    original = trace(m, scene_probe=scene)
    for k in ("com", "cuts", "contact", "side"):
        np.testing.assert_array_equal(getattr(original, k), getattr(t, k))
    fitted = solution(original, y["practical"], y["incomplete"])
    y["practical_solved5"] = fitted
    veto = pressure_check(t, r.field(10), minimum=0.0)
    y["pressure0"] = r.connect(np.zeros(len(z), bool), ~fitted | veto)
    validate(t, y)
    band = speed(m.xyz[:, m.root, :2], m.valid & (z == 0), t.cuts, m.dt) >= 2.0
    return dict(
        allowed=pack(z == 0),
        source_edge=pack(c),
        edge=pack(t.cuts),
        fast=pack(band),
        keep={key: pack(v) for key, v in y.items()},
    )


def perform(job):
    archive, member, index, take, panel, mode = job
    x, _ = load(archive, member)
    if x.sha256 != SOURCE[take]:
        raise ValueError(take)
    if panel == "fresh":
        sites = new_sites(take, len(x.time), index)
        m = challenge(x, sites, index, mode)
    elif panel == "aligned":
        m, sites = source(archive, take, mode)
    else:
        m = x
        sites = np.array([], int)
    results = {}
    cache = {}
    for k, (z, c) in settings(m).items():
        key = z.tobytes(), c.tobytes()
        if key not in cache:
            cache[key] = rebuild(m, z, c)
        results[k] = cache[key]
    return dict(
        panel=panel,
        mode=mode,
        take=take,
        sha256=m.sha256,
        n=len(m.frames),
        variants=results,
        sites=sites.tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = p.parse_args()
    names = members(args.archive)
    jobs = [
        (args.archive, names[k], list(names).index(k), k, panel, mode)
        for panel, mode in JOBS
        for k in SOURCE
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(perform, jobs):
            print(json.dumps(r, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
