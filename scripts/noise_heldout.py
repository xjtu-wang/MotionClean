"""Repeat the contact-edge controls at fresh phases after fixing all review thresholds."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from scripts.noise_boundary import load_alerts
from scripts.noise_loads import run
from scripts.noise_repair import certify

KINDS = ("zero", "constant", "edges", "tilt", "pulse")


def jobs():
    # Each condition has the same stance fraction and amplitude as its
    # matched counterpart. Only compare with controls from this panel.
    random = np.random.default_rng(410293)
    for group, (airtime, gap, hz) in enumerate(
        product((3, 4, 5, 6), (0.004, 0.005, 0.008, 0.021), (30, 60, 120))
    ):
        phase = float(random.uniform(0.01, 0.99))
        for kind in KINDS:
            yield "forces", kind, hz, phase, gap, airtime, group


def replay(job):
    item = run(job)
    return dict(record=item, bounds=certify(job), audit=load_alerts(job, item))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 17))
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(replay, jobs()):
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
