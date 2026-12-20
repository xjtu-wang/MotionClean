"""Reconstruct all four native records after paired root-height perturbations.

Use the identical schedule and draws as the pre-retarget G1 experiment. Other
challenge modes inject a one-frame outlier or a hidden missing source sample.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from motionclean.gait_speed import speed
from motionclean.gait_tolerance import Review, variants
from motionclean.lafan import load, members
from motionclean.run_intervention import rooted
from motionclean.tolerance_controls import relative_review, replay
from motionclean.tolerance_study import stat, validate
from scripts.run_tolerance_tracker import NATIVE, SEED, SOURCE, offsets, select_windows
from scripts.run_tolerance_tracker import variants as injections


def source(archive, take, key):
    from dataclasses import replace

    m, _ = load(archive, members(archive)[take])
    if m.sha256 != SOURCE[take]:
        raise ValueError(take)
    n = len(m.frames)
    positions = select_windows(n, "human", False)
    sites = np.asarray(positions) + 60
    if key == "missing":
        keep = np.ones(n, bool)
        keep[sites] = False
        x = m.select(keep)
        index = np.arange(len(x.frames))
        return replace(x, frames=index, time=index * x.dt), sites - np.arange(len(sites))
    signal = np.zeros((n, 3))
    for i, a in enumerate(positions):
        seed = SEED + list(SOURCE).index(take) * len(positions) + i
        signal[a : a + 121, 2] += offsets(121, NATIVE, key, seed)
    # At cos(pi/2), squaring can leave a nonzero sub-attometre residue.
    signal[np.abs(signal) < 1e-15] = 0.0
    return rooted(m, 0, n, signal), sites


def packed(z):
    return np.packbits(z).tobytes().hex()


def run(job):
    archive, take, key = job
    m, sites = source(archive, take, key)
    t, d = replay(m)
    r = Review(t, d)
    arms = variants(r)
    for mode in ("double", "both"):
        arms[mode] = relative_review(r, d, mode)
    validate(t, arms)
    y = {
        k: arms[k]
        for k in (
            "incomplete",
            "guard",
            "practical",
            "practical_relaxed",
            "practical_wide",
            "none",
            "ceiling",
            "both",
            "double",
        )
    }
    ok = t.f["valid"] & (t.f["quality"] == 0)
    band = speed(m.xyz[:, m.names.index("Hips"), :2], ok, t.cuts, r.dt) >= 2
    return dict(
        take=take,
        key=key,
        n=len(ok),
        dt=m.dt,
        sites=sites.tolist(),
        flags={
            k: packed(v)
            for k, v in dict(
                fast=band,
                bad=~ok,
                cuts=t.cuts,
                source_cuts=t.f["cut_edges"],
                terrain=r.pre["terrain"],
                contact=t.contact,
            ).items()
        },
        masks={k: packed(v) for k, v in y.items()},
        stats={k: stat(v, t.cuts, m.dt, band, r.current, closed=True) for k, v in y.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    modes = [k for k in injections("human") if k != "duplicate"] + ["tap_120", "tap_300", "missing"]
    jobs = [(args.archive, k, mode) for mode in modes for k in SOURCE]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(run, jobs):
            print(json.dumps(r, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
