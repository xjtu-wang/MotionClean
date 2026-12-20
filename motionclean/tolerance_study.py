"""Paired run study, using the read-only, hash-checked evidence on the data server.

Only numeric data and intervals go to stdout. No trajectory or production index
is written. Labels, interventions and old tracker outcomes are not inputs to a
decision. All windows are computed after deciding the frame masks.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .core import ranges
from .gait_bank import check
from .gait_replay import read_truth, reconstruct
from .gait_speed import speed
from .gait_tolerance import Review, envelope, grid, variants
from .lafan import load, members
from .run_gait_report import long_mask
from .wrench_report import split


def stat(y, cuts, dt, band, before, *, closed=False):
    """Lengths refer to frames, including short pieces. Report unique long-frame change."""
    if y.ndim != 1 or y.dtype != bool or not len(y):
        raise ValueError("a complete decision track is required")
    left, right = split(y, cuts)
    length = right - left
    b = long_mask(before, cuts, dt)
    lo = long_mask(y, cuts, dt)
    fast = long_mask(y & band, cuts, dt)
    short = length * dt < 1 - 1e-9
    f0 = long_mask(before & band, cuts, dt)
    if closed and ((before & ~y).any() or (b & ~lo).any() or (f0 & ~fast).any()):
        raise ValueError("partial gap or lost source")
    return [
        int(value)
        for value in (
            y.sum(),
            len(length),
            (length == 1).sum(),
            short.sum(),
            length[short].sum(),
            (length * dt >= 2 - 1e-9).sum(),
            lo.sum(),
            (lo & band).sum(),
            fast.sum(),
            len(split(fast, cuts)[0]),
            (y & ~before).sum(),
            (before & ~y).sum(),
            (lo & ~before).sum(),
            (lo & ~b & before).sum(),
            (b & ~lo).sum(),
            (fast & ~f0).sum(),
            (f0 & ~fast).sum(),
        )
    ]


STATS = (
    "kept clips single short short_frames long_clips long_frames fast_in_long sustained "
    "sustained_clips added lost new_long carried lost_long fast_gain fast_loss"
).split()
EVENT = (
    "hit whole retained long_hit long_whole long_kept gain gain_long loss loss_long "
    "new_long_from_added new_long_from_existing"
).split()


def rates(masks, cuts, dt):
    return {k: (v, long_mask(v, cuts, dt)) for k, v in masks.items()}


def event(idx, views):
    if idx.dtype != bool or not idx.any():
        raise ValueError("no nonempty target")
    base, before = views["incomplete"]
    out = {}
    for key, (y, lo) in views.items():
        new = idx & lo & ~before
        out[key] = [
            int(value)
            for value in (
                y[idx].any(),
                y[idx].all(),
                y[idx].sum(),
                lo[idx].any(),
                lo[idx].all(),
                lo[idx].sum(),
                (idx & y & ~base).sum(),
                new.sum(),
                (idx & base & ~y).sum(),
                (idx & before & ~lo).sum(),
                (new & ~base).sum(),
                (new & base).sum(),
            )
        ]
    return out


def validate(t, masks):
    safe = t.f["valid"] & (t.f["quality"] == 0)
    for k, y in masks.items():
        if (y & ~safe).any():
            raise ValueError(f"{k} accepted damaged samples")
        if k not in ("original", "cycle_all") and (masks["incomplete"] & ~y).any():
            raise ValueError("not an add-only comparison")


def raw(archive, info, t, r, masks, ref):
    name = info["take"]
    m, _ = load(archive, members(archive)[name])
    if m.sha256 != info["sha256"] or len(m.frames) != r.n:
        raise ValueError("source misalignment")
    band = (
        speed(m.xyz[:, m.names.index("Hips"), :2], t.f["valid"] & (t.f["quality"] == 0), t.cuts, r.dt)
        >= 2
    )
    run = info["family"] == "run"
    out = dict(take=name, family=info["family"], sha256=m.sha256, n=r.n, dt=r.dt)
    out["risk"] = {
        k: event(issue, rateset)
        for rateset in (rates(masks, t.cuts, r.dt),)
        for k, issue in ref.items()
        if issue.any()
    }
    out["den"] = {k: int(issue.sum()) for k, issue in ref.items() if issue.any()}
    out["stats"] = {
        k: stat(y, t.cuts, r.dt, band, r.current, closed=k != "original") for k, y in masks.items()
    }
    if run:
        out["cuts"] = np.flatnonzero(t.cuts).tolist()
        out["fast"] = [list(map(int, x)) for x in ranges(band)]
        out["contact"] = [list(map(int, x)) for x in ranges(t.contact)]
        out["spans"] = {}
        out["sweep"] = {}
        out["issues"] = {}
        for key, y in masks.items():
            if (y & (ref["test_scene"] | ref["test_ground"])).any():
                raise ValueError("scene or floor gate changed")
            data = []
            for i, j in ranges(y, cut_edges=t.cuts):
                z = t.f["plane"][i:j]
                if not np.isfinite(z).all() or np.ptp(z) > 1e-9:
                    raise ValueError("changing plane in an interval")
                data.append([int(i), int(j), float(-z[0])])
            out["spans"][key] = data
        for key, active in {**r.pre, **r.fresh}.items():
            out["issues"][key] = [list(map(int, x)) for x in ranges(active)]
        for level in ("none", "guard", "practical"):
            stop = envelope(r, level)
            out["sweep"][level] = {}
            for budget in grid():
                y = r.reopen(stop | r.detect(budget))
                out["sweep"][level][budget.name] = stat(y, t.cuts, r.dt, band, r.current, closed=True)
    return out


def evaluate(job):
    archive, folder, panel, row = job
    t, s, d, c, _ = reconstruct((archive, folder, panel, row, "end"))
    r = Review(t, d)
    masks = variants(r)
    validate(t, masks)
    # Scoring begins only after the decision stage.
    truth = read_truth(folder, row)
    if panel == "raw":
        return [raw(archive, row["info"][0], t, r, masks, truth["flags"])]
    views = rates(masks, t.cuts, r.dt)
    out = []
    for j, item in enumerate(row["info"]):
        record = dict(source=panel, case=row["index"], event=j)
        ref = truth.get("test", {})
        if panel == "ik":
            record.update(item)
            core = ref["core"]
            support = ref["support"]
            wrong = ref["wrong"]
            if c is None:
                raise ValueError("expected measured IK toes")
            # For flat synthetic flights these are known geometric heights,
            # not fitted detector values. A nonflat trial uses its own truth.
            if not np.any(c.level):
                height = np.minimum(c.toe[:, :, 1], c.heel[:, :, 1]).min(1)
                for mm in (3, 10, 20):
                    extra = core & (height > mm / 1000 + 1e-9)
                    record[f"above{mm}"] = int(extra.sum())
                    if extra.any():
                        record[f"clear{mm}"] = event(extra, views)
        else:
            record.update({k: v for k, v in item.items() if not k.startswith(("phase_", "original_"))})
            core = np.zeros(r.n, bool)
            core[item["start"] : item["end"]] = True
            support = np.zeros_like(core)
            wrong = np.zeros_like(core)
            if item["mode"].startswith("shift"):
                support[item["landing"] : item["release"]] = True
                wrong = support & ref["wrong"]
        if tuple(int(x.sum()) for x in (core, support, wrong)) != (
            item["frames"],
            item["stance"],
            item["wrong"],
        ):
            raise ValueError("unaligned controls")
        record["score"] = event(core, views)
        for region, test in (("land", support), ("bad", wrong)):
            if test.any():
                record[region] = event(test, views)
        out.append(record)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--panel", choices=("raw", "batch", "single", "ik", "controls"), required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.workers < 1 or (args.limit and args.limit < 1):
        p.error("positive counts only")
    if args.panel == "controls":
        from .tolerance_controls import cases, measure

        fn = measure
        work = list(cases())
    else:
        folder = args.root / f"run-gait-bank-{args.panel}-r1"
        rows = check(folder)[1]
        work = [(args.archive, folder, args.panel, row) for row in rows]
        fn = evaluate
    jobs = work[: args.limit]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j, records in enumerate(pool.map(fn, jobs, chunksize=2)):
            for row in records:
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
            if (j + 1) % 100 == 0 or j == len(jobs) - 1:
                print(args.panel, j + 1, len(jobs), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
