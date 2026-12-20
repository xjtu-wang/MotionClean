"""Geometric witnesses for original LAFAN disagreements, without exporting poses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from motionclean.kinematics import landmark_ids, sole_pairs
from motionclean.lafan import load, members
from motionclean.rawclean import raw_scan


def diameter(v):
    return np.max(np.linalg.norm(v[:, None] - v[None, :], axis=-1), axis=(0, 1))


def observe(m):
    result, _ = raw_scan(m, "rawclean")
    soles, estimated = sole_pairs(m, landmark_ids(m))
    if estimated.any():
        raise ValueError("Expected ankle/toe")
    rows = []
    width = max(2, round(0.18 / m.dt)) + 1
    for e in result["events"]:
        if e["reason"] != "two_end_slide":
            continue
        foot = ("LeftFoot", "RightFoot").index(e["part"])
        for i in range(e["start"], e["end"] - width + 1):
            v = soles[i : i + width]
            a = v[:, foot]
            other = v[:, 1 - foot]
            diff = a[-1, :, :2] - a[0, :, :2]
            travel = np.linalg.norm(diff, axis=1)
            if (
                travel.min() < 0.055 * result["scale"]
                or np.ptp(a[:, :, 2], axis=0).max() >= 0.017 * result["scale"]
            ):
                continue
            if diff[0] @ diff[1] <= 0.85 * np.prod(travel):
                continue
            # The other foot need not be loaded. This only measures world-space motion.
            d = diameter(other)
            rel = np.max(other[:, :, 2] - a[:, :, 2], axis=0)

            def size(z):
                return np.round(z * 1000, 5).tolist()

            rows.append([int(i), foot, size(travel), size(d), size(rel)])
    return dict(take=m.take, sha256=m.sha256, width=width, windows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    for member in members(args.archive).values():
        print(json.dumps(observe(load(args.archive, member)[0]), allow_nan=False), flush=True)
