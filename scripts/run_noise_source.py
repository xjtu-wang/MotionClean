"""Rebuild quality, floor, contact and load checks after matched source offsets.

Read whole original recordings and only emit interval decisions and metadata.
Run from MotionClean on the 30 Hz archive with no retargeting dependency.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from motionclean.build_views import flat_mask
from motionclean.document_cross import change, local, pack
from motionclean.lafan import load, members
from motionclean.run_intervention import rooted
from scripts.document_chain import rebuild, settings
from scripts.noise_signals import CROSS_CASES, SOURCE_CASES, experiment
from scripts.run_tolerance_tracker import SOURCE


def process(job):
    archive, member, take, condition, crossed = job
    m, _ = load(archive, member)
    if m.sha256 != SOURCE[take] or not m.valid.all() or abs(m.dt - 0.033333) > 1e-9:
        raise ValueError("source or native clock changed")
    n = len(m.frames)
    sites, z = experiment(take, n, condition)
    delta = np.zeros((n, 3))
    delta[:, 2] = z
    x = rooted(m, 0, n, delta)
    y = settings(x)
    q, edge = y["base"]
    if crossed:
        # Both diagnostic combinations are off the normal execution path.
        # In one we change only the quality labels seen downstream. In the
        # other we hold them at their clean values and change only the poses.
        clean_q, clean_edge = settings(m)["base"]
        return dict(
            take=take,
            source=m.sha256,
            condition=condition,
            labels=rebuild(m, q, edge),
            poses=rebuild(x, clean_q, clean_edge),
        )
    f = local(x, q, edge)
    flags = dict(
        r2=pack((q == 0) & flat_mask(f)),
        r2_edge=pack(change(f["plane"]) | edge),
        doc=pack(y["doc"][0] == 0),
        doc_edge=pack(y["doc"][1]),
    )
    cached = {}
    methods = {}
    for variant in ("base", "angular125"):
        a, b = y[variant]
        key = a.tobytes(), b.tobytes()
        if key not in cached:
            cached[key] = rebuild(x, a, b)
        methods[variant] = cached[key]
    return dict(
        take=take,
        source=m.sha256,
        n=n,
        dt=m.dt,
        starts=sites,
        condition=condition,
        flags=flags,
        methods=methods,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--only", nargs="+", choices=SOURCE_CASES)
    p.add_argument("--cross", action="store_true", help="Diagnostic A decisions × observed poses")
    args = p.parse_args()
    names = members(args.archive)
    conditions = args.only or (CROSS_CASES if args.cross else SOURCE_CASES)
    jobs = [(args.archive, names[t], t, k, args.cross) for k in conditions for t in SOURCE]
    with ProcessPoolExecutor(args.workers) as pool:
        for item in pool.map(process, jobs):
            print(json.dumps(item, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
