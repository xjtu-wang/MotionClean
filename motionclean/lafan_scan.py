"""One immutable LAFAN1 pass. Predictions cannot read the independent reference intervals."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .benchmark_b import legacy_masks
from .build_views import build_views, flat_mask
from .core import digest, lines, read, rows, write
from .inventory import environment, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .local_terrain import FIELDS
from .rawclean import layers, raw_scan
from .scene_scan import SceneConfig, classify, scene_scan

ARMS = (
    "G",
    "G+D",
    "G+V",
    "G+v4",
    "G+D+V",
    "fusion-no-seat",
    "fusion-no-V",
    "fusion-no-D",
    "fusion-no-slide",
    "fusion",
)
EVIDENCE = (
    "quality",
    "cut_edges",
    "valid",
    "plane",
    "terrain",
    "edge",
    "proposal_guard",
    "derivative_ok",
    "dynamic",
    "impact",
    "flight",
    "slide_review",
    "prop_gap",
    "paired_reach",
    "conflict",
    "support",
    "policy_review",
    "asset_review",
    "interaction_bits",
    "v4_seat",
    "v4_step",
    "v4_jump",
    "v4_review",
    "terrain_proposal",
    "d_stride",
    "contact_gap",
    "d_status",
)


def analyze(m, cfg):
    old = raw_scan(m, "rawclean")[0]
    _, arrays = legacy_masks(m, old["events"])
    a = raw_scan(m, "fusion")[0]
    quality, cuts = layers(m.frames, a["events"])
    f, _ = scene_scan(m, quality, cfg, cut_edges=cuts)
    valid = m.valid & (quality == 0)
    arrays["a_pass"] = valid
    for arm in ARMS:
        out = classify(f, cfg, variant=arm)
        arrays[arm] = valid & flat_mask({**f, **out})
        if arm == "fusion":
            f.update(out)
    # B-only has its own cut and derivative masks. It must never inherit an A boundary.
    control = f
    if cuts.any() or (quality == 2).any():
        control, _ = scene_scan(m, np.zeros_like(quality), cfg)
        control.update(classify(control, cfg, variant="fusion"))
    arrays.update({k: f[k] for k in EVIDENCE + FIELDS if k in f})
    alt = classify(f, replace(cfg, posture_review=False), variant="fusion")
    arrays["no_posture_veto"] = valid & flat_mask({**f, **alt})
    arrays.update(
        b_only=m.valid & flat_mask(control), b_plane=control["plane"], b_cut=control["cut_edges"]
    )
    for key in ["foot", "knee", "palm"]:
        arrays["ground_" + key] = f["grounded"][:, f["kinds"] == key].any(1)
    return arrays, a, f, control


def _one(job):
    src, member, dest, cfg = job
    m, meta = load(src, member)
    arrays, a, f, control = analyze(m, cfg)
    clips = build_views(meta, f, b_only=control)
    lines(dest / "indexes" / (m.take + ".jsonl"), clips)
    write(
        dest / "boundaries" / (m.take + ".json"),
        dict(
            take=m.take,
            sha256=m.sha256,
            **{
                k: a[k] for k in ("invalid_frames", "cut_edges", "review_intervals", "quality_intervals")
            },
        ),
    )
    with (dest / "masks" / (m.take + ".npz")).open("xb") as fp:
        np.savez_compressed(fp, **arrays)
    return dict(
        take=m.take,
        actor=m.actor,
        family=meta["family"],
        dt=m.dt,
        frames=len(m.frames),
        sha256=m.sha256,
        member=member,
        counts={
            key: int(arrays[key].sum())
            for key in ("valid", "raw_pass", "raw_kept", "legacy_kept", "a_pass", "b_only", *ARMS)
        },
    )


def scan(src, dest, cfg, workers=1):
    t = perf_counter()
    if not 1 <= workers <= 4:
        raise ValueError("use one to four workers")
    inputs = members(src)
    dest.mkdir(parents=True, exist_ok=False)
    for folder in ("masks", "indexes", "boundaries"):
        (dest / folder).mkdir()
    write(
        dest / "params.json",
        dict(
            archive_sha256=ARCHIVE_SHA256,
            scene=asdict(cfg),
            environment=environment(),
            objects="missing_object_channels",
            index_version=2,
            split="external_audit",
            workers=workers,
        ),
    )
    jobs = [(src, v, dest, cfg) for v in inputs.values()]
    data = []
    for i, result in enumerate(parallel(_one, jobs, workers), 1):
        print(i, len(jobs), result["take"], result["counts"]["fusion"], flush=True)
        data.append(result)
    if sum(x["frames"] for x in data) != 496672 or not all(x["dt"] == 0.033333 for x in data):
        raise ValueError("incorrect source denominator")
    lines(dest / "takes.jsonl", data)
    lines(
        dest / "views.jsonl", (v for r in data for v in rows(dest / "indexes" / (r["take"] + ".jsonl")))
    )
    report = dict(
        takes=len(data),
        frames=sum(x["frames"] for x in data),
        seconds=sum(x["frames"] * x["dt"] for x in data),
        counts={k: sum(x["counts"][k] for x in data) for k in data[0]["counts"]},
        wall_s=perf_counter() - t,
    )
    write(dest / "summary.json", report)
    write(
        dest / "checksums.json",
        {str(p.relative_to(dest)): digest(p) for p in sorted(dest.rglob("*")) if p.is_file()},
    )
    verify(dest)
    print(report, flush=True)


def verify(folder):
    sums = read(folder / "checksums.json")
    if not {"summary.json", "params.json", "takes.jsonl"} <= sums.keys():
        raise ValueError("missing manifest entry")
    for name, h in sums.items():
        if digest(folder / name) != h:
            raise ValueError("changed LAFAN1 artifact " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--verify-empty", action="store_true", help="solve every eligible no-contact frame"
    )
    parser.add_argument(
        "--guard-empty",
        action="store_true",
        help="also retain original sparse conflicts during no-contact replay",
    )
    parser.add_argument("--dynamics-hz", type=float, default=SceneConfig.dynamics_hz)
    parser.add_argument("--terrain-mode", choices=("global", "local"), default="local")
    args = parser.parse_args()
    scan(
        args.archive,
        args.dest,
        SceneConfig(
            terrain_mode=args.terrain_mode,
            verify_empty=args.verify_empty or args.guard_empty,
            guard_empty=args.guard_empty,
            dynamics_hz=args.dynamics_hz,
        ),
        args.workers,
    )
