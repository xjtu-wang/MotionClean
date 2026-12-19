"""Locate original and newly overlapping evidence on the 17 obstacle recordings.

Summarize durations and conditional flags, never raw source poses. Scored
before revealing any reference. No overlap amounts to a ground-truth label.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motionclean.gait_replay import read_truth, verified
from motionclean.lafan import load, members

if __package__:
    from . import check_gait as g
    from . import check_speed as sp
    from .check_gait_ambiguity import replay
else:
    import check_gait as g
    import check_speed as sp
    from check_gait_ambiguity import replay


def compare(mask, x, long, base, before):
    return Counter(
        frames=int(mask.sum()),
        base=int((base & mask).sum()),
        kept=int((x & mask).sum()),
        gain=int((x & ~base & mask).sum()),
        loss=int((base & ~x & mask).sum()),
        long=int((long & mask).sum()),
        new_long=int((long & ~before & mask).sum()),
        fresh=int((long & ~base & mask).sum()),
    )


def source(args):
    arc, member, bank, row, expected = args
    (info,) = row["info"]
    take = info["take"]
    m, _ = load(arc, member)
    g.need(m.sha256 == info["sha256"] and m.take == take, "source mismatch")
    t, cuts, base, final, strict, _ = replay(m)
    g.need(not (strict & ~final).any(), "strict widened eligibility")
    masks = read_truth(bank, row)["flags"]
    g.need({k for k, v in masks.items() if v.any()} == expected.keys(), "reference names")
    before = sp.long(base, cuts, m.dt)
    out = {}
    hits = []
    for arm, x in (("incomplete", final), ("cycle_all", strict)):
        spans = sp.long(x, cuts, m.dt)
        for name in sorted(expected):
            mask = masks[name]
            counts = compare(mask, x, spans, base, before)
            if arm == "incomplete":
                for key, value in counts.items():
                    g.need(value == int(expected[name][key]), f"{take} {name} {key}")
            out[arm, name] = counts
            watch = mask & ((x & ~base) | (spans & ~before))
            if name == "wide":
                watch |= mask & x
            for a, b in sp.intervals(watch, cuts):
                h = t.low[a:b]
                known = h[np.isfinite(h)]
                hits.append(
                    dict(
                        take=take,
                        arm=arm,
                        reference=name,
                        start=a,
                        end=b,
                        gained=int((~base[a:b]).sum()),
                        long=int(spans[a:b].sum()),
                        new_long=int((spans[a:b] & ~before[a:b]).sum()),
                        support=int(t.contact[a:b].sum()),
                        unknown=int(len(h) - len(known)),
                        nominal_low_range_mm=[
                            round(float(q) * 1000, 3) for q in (known.min(), known.max())
                        ]
                        if len(known)
                        else [],
                    )
                )
    return out, hits


def audit(archive, runs, workers):
    g.provenance("run-gait-end")
    bank, _, all_rows = verified(archive, runs, "raw")
    lookup = members(archive)
    refs = g.matching(g.table("run-gait-end/risks"), arm="incomplete", family="obstacles")
    targets = [r for r in all_rows if r["info"][0]["family"] == "obstacles"]
    jobs = []
    for row in targets:
        name = row["info"][0]["take"]
        expected = {r["reference"]: r for r in refs if r["take"] == name}
        jobs.append((archive, lookup[name], bank, row, expected))
    g.need(len(jobs) == 17 and sum(len(j[-1]) for j in jobs) == len(refs), "incomplete input")
    output = defaultdict(lambda: defaultdict(Counter))
    positions = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for tally, hits in pool.map(source, jobs):
            for (arm, name), counts in tally.items():
                output[arm][name].update(counts)
            positions.extend(hits)
    return dict(authority="review_only", takes=len(jobs), totals=output, windows=positions)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 7), default=1)
    print(json.dumps(audit(**vars(cli.parse_args())), sort_keys=True, indent=2))
