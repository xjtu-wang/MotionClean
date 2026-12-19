"""Stress the first unsupported exchange in newly restored long footage.

Select once from the unedited 4-run ledger. Intervention, observations and
evaluation stay separate. No temporal independence or random sample of the
population is implied. Several windows may share their adjacent foot contacts.
"""

from __future__ import annotations

import numpy as np

from .core import digest, read
from .gait_study import PARENT, frozen
from .gait_trials import FIELDS, Trial, choose
from .run_level_study import read_csv

TARGET = "run-gait-bounds-raw-r1"
MODES = (
    "gravity",
    "arc",
    "flat22",
    "flat41",
    "slant",
    "rotating",
    "wave22",
    "center",
    "edges",
    "sparse",
    "cross",
    "down",
    "up",
    "shift30",
    "shift-30",
    "shift40",
    "shift-40",
    "shift60",
    "shift-60",
    "shift80",
    "shift-80",
    "shift170",
    "shift-170",
)


def select(root, rec):
    source = root / TARGET
    if any(digest(source / k) != val for k, val in read(source / "checksums.json").items()):
        raise ValueError("edited selection")
    name = rec["take"]
    n = rec["frames"]
    base = frozen(root, name, n, "base")
    kept = base.copy()
    for r in read_csv(source, "changes.csv"):
        if r["arm"] == "bounded" and r["take"] == name:
            kept[int(r["start"]) : int(r["end"])] = r["action"] == "gain"
    # Use the recorded constant-offset/cut boundaries, even when their two
    # samples would separately be usable. 0.033333 s × 60 falls short.
    from .run_gait_report import long_mask

    cuts = np.zeros(n, bool)
    for row in read_csv(root / PARENT, "cuts.csv"):
        if row["take"] == name:
            cuts[int(row["frame"])] = True
    long = long_mask(kept, cuts, 0.033333)
    for r in read_csv(source, "by_take.csv"):
        if r["arm"] == "bounded" and r["take"] == name:
            if long.sum() != int(r["two_seconds"]):
                raise ValueError("incorrect long-frame count")
    fresh = long & ~base
    history = np.zeros(n, bool)
    for e in choose(root, rec):
        history[e.a : e.v + 1] = True
    prior = 0
    out = []
    for row in read_csv(root / PARENT, "cycles.csv"):
        if row["take"] != name:
            continue
        a, b, j, k, v, w = map(int, (row[key] for key in FIELDS))
        if not (a + 2 < b < j < v - 1 and j <= k < v and fresh[b:j].any()):
            continue
        if prior > b:
            raise ValueError("overlapping edited steps")
        prior = j
        group = "overlap" if history[a : v + 1].any() else "separate"
        out.append(Trial(group, len(out), a, b, j, k, v, w))
    if not out:
        raise ValueError("no eligible exchange")
    return out


def jobs(archive, root, items):
    for rec in items.values():
        if rec["family"] != "run":
            continue
        loc = select(root, rec)
        yield archive, root, rec, "source", loc
        for item in loc:
            for mode in MODES:
                yield archive, root, rec, mode, [item]
            if item.j - item.b >= 2:
                yield archive, root, rec, "cancel45", [item]
