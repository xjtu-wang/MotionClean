"""Replay all frozen LAFAN1 decisions with counterfactual foot and moment hypotheses.

Only the held R2 scene is consumed. The experiment never writes the clean
index, never reads trajectory reference intervals, and never alters training.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, lines, read, rows, write
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_probes import _rescan
from .lafan_scan import verify
from .scene_scan import SceneConfig
from .segment_model import PRIOR_NAMES
from .virtual_foot import MODELS
from .wrench_ablation import BASE, Trial, run_arms

# All full-corpus arms are evaluated with two cadences. No blind label inputs.
PLAN = dict(
    eligibility="frozen local A, terrain, policy, transitions and prop review",
    models=MODELS,
    priors=PRIOR_NAMES,
    patch_width_m=0.08,
    pressure_cutoffs_m=[0.02, 0.05],
    minimum_normal_load_mg=0.1,
    source_clock="integer source modulo plus densification",
    reference="reference/toe/source/force",
    authority="counterfactual_diagnostics_only",
)


def pack(path, trial):
    keys = sorted(trial.masks)
    mask = np.asarray([trial.masks[k] for k in keys])
    if mask.ndim != 2 or mask.dtype.kind != "b" or any(len(k) != 4 for k in keys):
        raise ValueError("expected paired masks")
    if any(len(v) != mask.shape[1] for v in trial.signals.values()):
        raise ValueError("non-aligned signals")
    with path.open("xb") as fp:
        np.savez_compressed(
            fp,
            ids=np.array(keys),
            data=np.packbits(mask, axis=1),
            n=np.array(mask.shape[1]),
            **trial.signals,
        )


def unpack(path):
    x = load_arrays(path)
    n = int(x.pop("n"))
    keys = list(map(tuple, x.pop("ids").tolist()))
    if len(set(keys)) != len(keys) or BASE not in keys:
        raise ValueError("wrong trial layout")
    masks = np.unpackbits(x.pop("data"), axis=1, count=n).astype(bool)
    if len(keys) != len(masks) or any(len(v) != n for v in x.values()):
        raise ValueError("unpaired counterfactual")
    return Trial(dict(zip(keys, masks)), x, [])


def _record(job):
    begin = perf_counter()
    archive, dest, candidate, probes, meta, cfg = job
    name = meta["take"]
    m, _ = load(archive, meta["member"])
    if name != m.take or m.sha256 != meta["sha256"]:
        raise ValueError("unpaired view")
    path = Path("masks") / (name + ".npz")
    stored = load_arrays(candidate / path)
    control = load_arrays(probes / path)
    f, _ = _rescan(m, stored, cfg)
    trial = run_arms(m, f, cfg)
    np.testing.assert_array_equal(
        control["dense_keep"], trial.masks["reference", "toe", "dense", "force"]
    )
    h = trial.signals
    for key, actual in [
        ("heel", h["heel_on"].any(1)),
        ("heel_tight", (h["heel_on"] & (abs(h["heel_offset"]) <= 0.02)).any(1)),
        ("heel_calibrated", h["coverage"]),
    ]:
        np.testing.assert_array_equal(actual, control[key])
    np.testing.assert_array_equal(trial.masks[BASE], stored["fusion"])
    pack(dest / path, trial)
    replay = unpack(dest / path)
    if replay.masks.keys() != trial.masks.keys():
        raise ValueError("incomplete arm set")
    for key, value in trial.masks.items():
        np.testing.assert_array_equal(replay.masks[key], value)
        if np.any(
            value
            & (
                ~stored["a_pass"]
                | stored["edge"]
                | (stored["terrain"] != 1)
                | stored["policy_review"]
                | stored["asset_review"]
                | ~np.isfinite(stored["plane"])
            )
        ):
            raise ValueError("scene eligibility changed")
    lines(dest / "diagnostics" / (name + ".jsonl"), trial.diagnostics)
    return dict(
        take=name,
        actor=meta["actor"],
        family=meta["family"],
        frames=len(m.frames),
        sha256=meta["sha256"],
        arms=len(trial.masks),
        reference=int(stored["fusion"].sum()),
        nominal=int(trial.masks["reference", "heel", "source", "force"].sum()),
        wall_s=perf_counter() - begin,
    )


def run(archive, candidate, probes, dest, workers=1):
    begin = perf_counter()
    if not 1 <= workers <= 4:
        raise ValueError("1–4 workers")
    listing = members(archive)
    for folder in (candidate, probes):
        verify(folder)
        manifest = read(folder / "checksums.json")
        if not all("masks/" + k + ".npz" in manifest for k in listing):
            raise ValueError("unsigned source")
    params = read(candidate / "params.json")
    cfg = SceneConfig.from_snapshot(params["scene"])
    if (
        params["archive_sha256"] != ARCHIVE_SHA256
        or cfg != SceneConfig(terrain_mode="local")
        or read(probes / "params.json")["candidate"] != digest(candidate / "checksums.json")
    ):
        raise ValueError("unexpected candidate or stale primary probes")
    data = list(rows(candidate / "takes.jsonl"))
    if (
        len(data) != len(listing)
        or {v["take"]: v["member"] for v in data} != listing
        or sum(v["frames"] for v in data) != 496672
    ):
        raise ValueError("incomplete LAFAN1")
    dest.mkdir(parents=True, exist_ok=False)
    for key in ("masks", "diagnostics"):
        (dest / key).mkdir()
    write(
        dest / "params.json",
        dict(
            archive_sha256=ARCHIVE_SHA256,
            environment=environment(),
            scene=asdict(cfg),
            candidate=digest(candidate / "checksums.json"),
            probes=digest(probes / "checksums.json"),
            workers=workers,
            **PLAN,
        ),
    )
    jobs = [(archive, dest, candidate, probes, r, cfg) for r in data]
    checked = []
    for i, row in enumerate(parallel(_record, jobs, workers), 1):
        print(
            i,
            len(data),
            row["take"],
            row["arms"],
            row["nominal"] - row["reference"],
            round(row["wall_s"], 2),
            flush=True,
        )
        checked.append(row)
    if len({d["arms"] for d in checked}) != 1:
        raise ValueError("counterfactual arms")
    lines(dest / "takes.jsonl", checked)
    summary = dict(
        verified=len(checked),
        frames=sum(v["frames"] for v in checked),
        arms=checked[0]["arms"],
        reference=sum(v["reference"] for v in checked),
        nominal=sum(v["nominal"] for v in checked),
        wall_s=perf_counter() - begin,
    )
    write(dest / "summary.json", summary)
    write(
        dest / "checksums.json",
        {str(p.relative_to(dest)): digest(p) for p in sorted(dest.rglob("*")) if p.is_file()},
    )
    verify(dest)
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "candidate", "probes", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    run(**vars(p.parse_args()))
