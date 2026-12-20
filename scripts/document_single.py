"""Delete just one pose at a time; preserve each other raw channel, hide the clock gap."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from motionclean.core import ranges
from motionclean.document_cross import quality_pair
from motionclean.kinematics import landmark_ids
from motionclean.lafan import load, members
from scripts.document_stress import intervene, native_views, sites_for


def errors(m, i):
    """Held-out midpoint diagnostic, not an interpolation-based classifier."""
    ids = landmark_ids(m)
    a, b, c = m.xyz[i - 1 : i + 2, ids]
    mm = np.linalg.norm(b - (a + c) * 0.5, axis=1) * 1e3
    left, q, r = m.local[i - 1 : i + 2, ids]
    mid = left + np.where((left * r).sum(1, keepdims=True) < 0, -r, r)
    mid /= np.linalg.norm(mid, axis=1, keepdims=True)
    deg = np.rad2deg(2 * np.arccos(np.clip(np.abs((mid * q).sum(1)), 0, 1)))
    return dict(
        root_mm=round(mm[0], 6),
        maximum_mm=round(mm.max(), 6),
        joint=m.names[ids[mm.argmax()]],
        maximum_deg=round(deg.max(), 6),
    )


def seam(y, edge, i):
    if not (y[i - 1] and y[i] and not edge[i]):
        return None
    return next([a, b] for a, b in ranges(y, cut_edges=edge) if a < i < b)


def check(job):
    source, member, index, exercise = job
    m, _ = load(source, member)
    result = []
    slots = sites_for(len(m.frames), index)
    if exercise == "context":
        if m.take not in ("obstacles2_subject5", "obstacles5_subject2"):
            return []
        target, distant = (6942, 5901) if m.take == "obstacles2_subject5" else (859, 2256)
        if not {target, distant} <= set(slots):
            raise ValueError("source indices changed")
        for picks in ([], [target], [distant], [target, distant]):
            x, _ = intervene(m, np.array(sorted(picks), dtype=int), "missing")
            flags, reason, _ = quality_pair(x)
            i = target - int(distant in picks and distant < target)
            zone = slice(i - 1, i + (1 if target in picks else 2))
            evidence = [
                (k, a, b)
                for k, v in reason.items()
                if "/hint/" not in k
                for a, b in v
                if a < zone.stop and b > zone.start
            ]
            result.append(
                dict(
                    take=m.take,
                    at=target,
                    distant=distant,
                    remove_target=int(target in picks),
                    remove_other=int(distant in picks),
                    doc_loss=int(not flags["doc"][zone].all() or flags["doc_cut"][i]),
                    now_loss=int(not flags["now"][zone].all() or flags["now_cut"][i]),
                    causes=evidence,
                )
            )
        return result
    for center in slots:
        i = int(center)
        x, z = intervene(m, np.array([i]), "missing")
        assert z[0] == i and x.clock_valid.all() and len(x.frames) + 1 == len(m.frames)
        flags, _, old = quality_pair(x)
        if exercise == "edges":
            result.append(
                dict(
                    take=m.take,
                    at=i,
                    **{
                        k: [int(flags[k + "_cut"][i]), int(not flags[k][i - 1 : i + 1].all())]
                        for k in ("doc", "now")
                    },
                )
            )
            continue
        native_views(x, flags, old)
        row = dict(take=m.take, source=m.sha256, at=i, **errors(m, i))
        for key in ("doc", "now", "doc_native", "now_flat"):
            cut = flags[key[:3] + "_cut"].copy()
            if key == "now_flat":
                cut |= flags["floor_change"]
            row[key] = seam(flags[key], cut, i)
        result.append(row)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    p.add_argument("--exercise", choices=("full", "edges", "context"), default="full")
    args = p.parse_args()
    jobs = [
        (args.archive, k, i, args.exercise)
        for i, k in enumerate(members(args.archive).values())
        if args.exercise != "context" or Path(k).stem in ("obstacles2_subject5", "obstacles5_subject2")
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(check, jobs):
            for record in group:
                print(json.dumps(record, allow_nan=False), flush=True)
