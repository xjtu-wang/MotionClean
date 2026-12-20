"""Perturb one bridge at a time and rescan its full recording with the normal clocks.

All tests use source-only decisions. No duration or location is sent to the
detectors. The 71 and 38 eligible intervals are selected from frozen masks
before the intervention, without using a robot or a controller.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from motionclean.lafan import load as load_motion
from motionclean.lafan import members
from motionclean.run_gait_report import long_mask
from motionclean.run_intervention import rooted
from motionclean.wrench_report import split
from scripts.document_chain import rebuild, settings
from scripts.noise_contacts import prior
from scripts.noise_signals import SOURCE
from scripts.tolerance_inputs import DEST, bits, load, require

PANEL = ("smooth_up", "smooth_down", "rapid_up", "rapid_down")
TIERS = ("pressure0", "practical_solved5")


def pulse(key, hz=30):
    """A 1 s wave with a given sign. Both sample orders peak halfway through."""
    if hz not in (30, 60, 120) or key not in PANEL:
        raise ValueError("unknown pulse")
    j = np.arange(hz)
    phase = j * (7 if key.startswith("rapid") else 1) % hz
    table = np.sin(j * np.pi / hz) ** 2
    return np.r_[table[phase], 0.0] * (0.003 if key.endswith("up") else -0.003)


def center(a, b):
    """First of the middle two samples for even-length gaps."""
    return (a + b - 1) // 2


def references():
    return {r["take"]: r for r in load(DEST, "doc-chain") if r["mode"] == "clean"}


def targets():
    ref = references()
    assigned = {
        (r["take"], int(a), int(b)): int(r["group"])
        for r in prior("review_groups")
        for a, b in re.findall(r"\[(\d+),(\d+)\)", r["intervals"])
    }
    slots = {}
    for take, digest in SOURCE.items():
        item = ref[take]
        require(item["sha256"] == digest, "take has changed")
        n = item["n"]
        c = item["variants"]["base"]
        cuts = bits(c["edge"], n)
        untouched = bits(c["keep"]["incomplete"], n)
        for tier in TIERS:
            y = bits(c["keep"][tier], n)
            long = long_mask(y, cuts, 0.033333)
            slots[take, tier] = (y, long, cuts, untouched, list(zip(*split(long, cuts), strict=True)))
    result = []
    for j in prior("joins"):
        name, a, b = j["take"], int(j["start"]), int(j["end"])
        group = assigned.get((name, a, b), 0)
        if not group and j["pressure0"] != "1":
            continue
        tier = TIERS[int(bool(group))]
        y, long, cuts, untouched, spans = slots[name, tier]
        require(j[tier] == "1" and (j["pressure0"] == "0") == bool(group), "wrong assignment")
        require(
            y[a - 1 : b + 1].all() and not cuts[a : b + 1].any() and not untouched[a:b].any(),
            "not a bridge",
        )
        if not long[a:b].all():
            require(not group, "missing target")
            continue
        [(lo, hi)] = [(int(i), int(j)) for i, j in spans if i < a and b < j]
        mid = center(a, b)
        require(mid >= 15 and mid + 15 < len(y), "missing context")
        result.append((name, a, b, group, lo, hi))
    require(
        len(set(result)) == len(result) == 109 and sum(s[3] != 0 for s in result) == len(assigned) == 38,
        "bridge count",
    )
    return result


@lru_cache(maxsize=1)
def original(archive, take):
    m, _ = load_motion(archive, members(archive)[take])
    require(m.sha256 == SOURCE[take] and abs(m.dt - 0.033333) < 1e-9, "wrong source")
    return m


def run(job):
    archive, target, key = job
    take, a, b, *_ = target
    m = original(archive, take)
    dz = pulse(key)
    i = center(a, b) - 15
    shift = np.zeros((len(m.frames), 3))
    shift[i : i + len(dz), 2] = dz
    x = rooted(m, 0, len(m.frames), shift)
    q, c = settings(x)["base"]
    return dict(
        take=take,
        start=a,
        end=b,
        condition=key,
        source=m.sha256,
        n=len(m.frames),
        decisions=rebuild(x, q, c),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    args = p.parse_args()
    todo = [(args.archive, site, key) for site in targets() for key in PANEL]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(run, todo):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
