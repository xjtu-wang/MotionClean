"""Locality check for the quality detectors. One change per copy of a recording."""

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
from motionclean.run_gait_report import long_mask
from scripts.document_report import site_range
from scripts.document_stress import intervene, native_views, sites_for

MODES = ("rot_45", "tap_3", "jitter_3")


def evaluate(job):
    archive, member, index, modes = job
    m, _ = load(archive, member)
    baseline, _, _ = quality_pair(m)
    retained = {k: long_mask(baseline[k], baseline[k + "_cut"], m.dt) for k in ("doc", "now")}
    ids = landmark_ids(m)
    feet = [j for j in ids if "Toe" in m.names[j] or "Foot" in m.names[j]]
    rows = []
    for mode in modes:
        for at in sites_for(len(m.frames), index):
            i = int(at)
            x, _ = intervene(m, np.array([i]), mode)
            a, b = site_range(mode, i, "originals")
            change = np.linalg.norm(x.xyz - m.xyz, axis=-1)
            np.testing.assert_allclose(change[:a], 0, atol=1e-12)
            np.testing.assert_allclose(change[b:], 0, atol=1e-12)
            if mode == "rot_45":
                np.testing.assert_allclose(change[:, feet], 0, atol=1e-12)
            flags, events, old = quality_pair(x)
            out = dict(
                take=m.take,
                source=m.sha256,
                at=i,
                mode=mode,
                start=a,
                end=b,
                max_mm=round(float(change.max()) * 1000, 7),
            )
            if mode == "repeat":
                native_views(x, flags, old)
                out.update(pose_mm=round(float(change[:, ids].max()) * 1000, 6))
                for name, cut in (
                    ("doc_native", flags["doc_cut"]),
                    ("now_flat", flags["now_cut"] | flags["floor_change"]),
                ):
                    y = flags[name]
                    z = long_mask(y, cut, x.dt)
                    out[name] = [int(y[a:b].sum()), int(z[a:b].sum()), int(cut[a : b + 1].any())]
            for k in ("doc", "now"):
                c = flags[k + "_cut"]
                ok = baseline[k][a:b].all() and not baseline[k + "_cut"][a + 1 : b].any()
                long = long_mask(flags[k], c, m.dt)
                lost = baseline[k] & ~flags[k]
                gained = flags[k] & ~baseline[k]
                longlost = retained[k] & ~long
                causes = sorted(
                    q
                    for q, v in events.items()
                    if q.startswith(k + "/")
                    and "/hint/" not in q
                    and any(left < b and right > a for left, right in v)
                )
                off = sorted(
                    q
                    for q, v in events.items()
                    if q.startswith(k + "/")
                    and "/review/" in q
                    and any(
                        (left < a and lost[left : min(right, a)].any())
                        or (right > b and lost[max(b, left) : right].any())
                        for left, right in v
                    )
                )
                out[k] = dict(
                    eligible=int(ok),
                    blocked=int(not flags[k][a:b].all() or c[a + 1 : b].any()),
                    delta_out=int(lost.sum()),
                    delta_in=int(gained.sum()),
                    long_out=int(longlost.sum()),
                    long_in=int((long & ~retained[k]).sum()),
                    collateral=int(lost.sum() - lost[a:b].sum()),
                    long_collateral=int(longlost.sum() - longlost[a:b].sum()),
                    outside_reason=off,
                    reason=causes,
                    intervals=[[int(left), int(r)] for left, r in ranges(lost)],
                )
                if mode == "repeat":
                    out[k].update(
                        seam=int(c[a : b + 1].any()),
                        hint=int(
                            any(
                                q.startswith(k + "/hint/repeat/")
                                and any(left < b and right > a for left, right in v)
                                for q, v in events.items()
                            )
                        ),
                    )
            rows.append(out)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    p.add_argument(
        "--repeat", action="store_true", help="separate three-pose replacement and native scenes"
    )
    args = p.parse_args()
    modes = ("repeat",) if args.repeat else MODES
    jobs = [(args.archive, k, i, modes) for i, k in enumerate(members(args.archive).values())]
    with ProcessPoolExecutor(args.workers) as pool:
        for group in pool.map(evaluate, jobs):
            for record in group:
                print(json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
