"""Paired observations for the document comparison. Do not install any new masks.

Every intervention is made on an in-memory copy of the *whole* source. Random
sites are fixed before looking at detections. Replaying the four existing Run
schedules also permits a frame-level cross-check with the tolerance study.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from motionclean.benchmark_b import legacy_masks, segments
from motionclean.build_views import flat_mask
from motionclean.document_cross import change, local, pack, quality_pair, v4
from motionclean.hoi_v4 import legacy_features
from motionclean.ingest import basis, forward
from motionclean.lafan import load, members
from motionclean.run_gait_report import long_mask
from motionclean.tolerance_controls import cases, control
from scripts.run_tolerance_damage import source
from scripts.run_tolerance_tracker import SOURCE, variants

PANELS = (
    "clean",
    "missing",
    "explicit",
    "tap_3",
    "tap_30",
    "tap_120",
    "step_80",
    "rot_45",
    "repeat",
    "jitter_3",
    "jitter_10",
    "drift_30",
)
MATCHED = tuple(k for k in variants("human") if k != "duplicate") + ("tap_120", "tap_300", "missing")
DELETIONS = {"explicit", "missing"}


def sites_for(n, index):
    if n < 6 * 90:
        raise ValueError("short source")
    rng = np.random.default_rng(508171 + index)
    bounds = np.linspace(0, n, 7, dtype=int)
    return np.array([rng.integers(a + 40, b - 40) for a, b in zip(bounds[:-1], bounds[1:], strict=True)])


def intervene(m, sites, mode):
    n = len(m.frames)
    if mode == "clean":
        return m, sites
    if mode in DELETIONS:
        keep = np.ones(n, bool)
        keep[sites] = False
        x = m.select(keep)
        if mode == "missing":
            x = replace(x, frames=np.arange(n - len(sites)), time=np.arange(n - len(sites)) * x.dt)
        return x, sites - np.arange(len(sites))
    raw = m.raw.copy()
    channels = [(node.name, channel) for node in m.nodes for channel in node.channels]
    delta = np.zeros((n, 3))
    for i, a in enumerate(sites):
        if mode == "rot_45":
            raw[a, channels.index(("RightForeArm", "Xrotation"))] += 45
        elif mode == "repeat":
            raw[a : a + 3] = m.raw[a - 1]
        elif mode == "step_80":
            delta[a:, 0] += 0.08 * (-1) ** i
        elif mode.startswith("tap_"):
            delta[a, 2] = float(mode.split("_")[1]) / 1000
        elif mode.startswith("jitter_"):
            delta[a - 4 : a + 5, 2] = float(mode.split("_")[1]) / 1000 * (-1.0) ** np.arange(9)
        elif mode == "drift_30":
            delta[a - 29 : a + 30, 2] = 0.03 * np.cos(np.pi * np.arange(-29, 30) / 60) ** 2
        else:
            raise ValueError(mode)
    raw[:, :3] += delta @ basis(m.up) / m.scale
    xyz, local_q, world, ok = forward(m.nodes, raw, m.scale, m.up)
    if mode not in ("rot_45", "repeat"):
        np.testing.assert_allclose(xyz, m.xyz + delta[:, None, :], atol=1e-12, rtol=0)
    if not ok.all():
        raise ValueError("unintended invalid data")
    return replace(m, raw=raw, xyz=xyz, local=local_q, world=world, valid=ok), sites


def native_views(m, out, old):
    _, a = legacy_masks(m, old)
    f = local(m, out["now_review"].astype(np.int8) + 2 * out["now_invalid"], out["now_cut"])
    full = legacy_features(m, segments(m, out["doc"], out["doc_cut"], 0.0))[0]
    out.update(
        doc1=a["raw_kept"],
        doc_native=a["legacy_kept"],
        doc_nogate=v4(full, out["doc"]),
        now_flat=out["now"] & flat_mask(f),
        floor_change=change(f["plane"]),
    )


def stress(job):
    archive, member, index, mode, kind = job
    if kind == "aligned":
        m, sites = source(archive, member, mode)
        take = member
    else:
        x, _ = load(archive, member)
        take = x.take
        m, sites = intervene(x, sites_for(len(x.frames), index), mode)
    masks, reason, old = quality_pair(m)
    if kind == "aligned":
        native_views(m, masks, old)
    reason = {k: v for k, v in reason.items() if "/hint/" not in k}
    return dict(
        take=take,
        panel=kind,
        mode=mode,
        n=len(m.time),
        dt=m.dt,
        sites=sites.tolist(),
        flags={k: pack(v) for k, v in masks.items()},
        events=reason,
    )


def simulated(spec):
    m, idx, _ = control(spec)
    masks, _, old = quality_pair(m)
    native_views(m, masks, old)
    flags = {k: pack(v) for k, v in masks.items()}
    for k, edge in (("doc_native", "doc_cut"), ("doc_nogate", "doc_cut"), ("now_flat", "now_cut")):
        c = masks[edge].copy()
        if k == "now_flat":
            c |= masks["floor_change"]
        flags[k + "_long"] = pack(long_mask(masks[k], c, m.dt))
    return dict(spec=list(spec), n=len(idx), target=pack(idx), flags=flags)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("originals", "controls", "aligned"))
    p.add_argument("--archive", type=Path)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = p.parse_args()
    if args.panel == "controls":
        jobs = list(cases())
        task = simulated
    else:
        if not args.archive:
            p.error("an archive is required")
        entries = members(args.archive)
        names, modes = (entries.values(), PANELS) if args.panel == "originals" else (SOURCE, MATCHED)
        jobs = [
            (args.archive, name, i, mode, args.panel) for mode in modes for i, name in enumerate(names)
        ]
        task = stress
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(task, jobs):
            print(json.dumps(r, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
