"""Retain the original raw review media and add pre-sampled development contrasts.

A new prediction receipt is tied to the same anonymous blind index. No blind
images, predictions, take-level diagnostics or labels inform the new sample.
"""

from __future__ import annotations

import argparse
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from .core import digest, lines, read, rows, write
from .inventory import environment, frozen, load_arrays
from .pipeline import verify_snapshot
from .sample_review import batch_render
from .score_a import verify


def _copy(src, dst):
    # Existing indexes, mappings and media are immutable. Never edit a hard link.
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _extend_key(case, folder, meta):
    if (
        case["split"] != "development"
        or meta["split"] != "development"
        or case["sha256"] != meta["sha256"]
    ):
        raise ValueError("development sources only")
    f = load_arrays(folder / "takes" / meta["id"] / "selection.npz")
    j = np.searchsorted(f["frame"], case["peak"])
    if f["frame"][j] != case["peak"]:
        raise ValueError("missing candidate frame")
    selection = (case["start"] <= f["frame"]) & (f["frame"] < case["end"])
    compare = {}
    arm_keys = (
        "raw_pass",
        "raw_kept",
        "legacy_kept",
        "legacy_centers",
        "quality",
        "fusion_quality",
        "HOI_sem",
        "HOI_kin",
        "HOI_v4",
        "S",
        "G",
        "G+D",
        "G+V",
        "G+D+V",
        "fusion",
        "joint",
        "joint_centers",
        "hoi",
        "terrain",
    )
    for key in arm_keys:
        compare[key] = dict(peak=bool(f[key][j]), seconds=float((selection & f[key]).sum() * meta["dt"]))
    return dict(
        **{k: v for k, v in case.items() if k != "flat_excluded_at_peak"},
        first_sampling_flat_excluded=case.get("flat_excluded_at_peak"),
        flat_excluded_at_peak=not bool(f["joint"][j]),
        paired=compare,
    )


def extend(run, root, prior, old_tag, tag, comparison, out, workers=1, n_each=2):
    if n_each not in range(1, 6):
        raise ValueError("choose 1-5 draws per populated comparison cell")
    verify(comparison)
    old = run / "scans" / old_tag
    new = run / "scans" / tag
    verify_snapshot(old)
    verify_snapshot(new)
    meta = frozen(run)
    lookup = {m["id"]: m for m in meta if m["split"] == "development"}
    private = prior / "evaluation_only"
    original = read(private / "protocol.json")
    report = read(private / "render_status.json")
    study = read(comparison / "protocol.json")
    if (
        original["snapshot"] != digest(old / "checksums.json")
        or study["candidate"] != digest(new / "checksums.json")
        or study["source_freeze"] != digest(run / "freeze.json")
    ):
        raise ValueError("original or comparison snapshot mismatch")
    for group, public in (("development", "development"), ("test", "blind")):
        if original["keys"][group] != digest(private / (group + "_key.jsonl")) or report[public][
            "index_sha256"
        ] != digest(prior / public / "index.jsonl"):
            raise ValueError("changed original draw")
    original_key = list(rows(private / "development_key.jsonl"))
    added = [r for r in rows(comparison / "draws.jsonl") if r["seq"] < n_each]
    for r in added:
        r["inclusion_probability"] = 1 - (1 - r["draw_probability"]) ** n_each
        r["sampling_group"] = "paired_" + r["sampling_group"]
    draws = original_key + added
    if len(set(c["case_id"] for c in draws)) != len(draws) or any(c["id"] not in lookup for c in draws):
        raise ValueError("duplicate case or non-development take")
    combined = [_extend_key(c, comparison, lookup[c["id"]]) for c in draws]
    out.mkdir(parents=True, exist_ok=False)
    secure = out / "evaluation_only"
    secure.mkdir(mode=0o700)
    for key in ("test_key.jsonl", "blind_timing.jsonl"):
        shutil.copy2(private / key, secure / key)
    shutil.copytree(prior / "blind", out / "blind", copy_function=_copy)
    lines(secure / "development_key.jsonl", combined)
    add_counts = Counter(c["sampling_group"] for c in added)
    protocol = dict(original)
    protocol.update(
        snapshot=study["candidate"],
        comparison=digest(comparison / "checksums.json"),
        original_snapshot=original["snapshot"],
        parent_protocol=digest(private / "protocol.json"),
        extension=dict(
            **environment(),
            counts=add_counts,
            n_each=n_each,
            note="First draws with replacement in each available original-time cell, dev only",
        ),
        keys=dict(development=digest(secure / "development_key.jsonl"), test=original["keys"]["test"]),
    )
    write(secure / "protocol.json", protocol)
    destination = out / "development"
    destination.mkdir()
    prior_rows = list(rows(prior / "development/index.jsonl"))
    for row in prior_rows:
        if row["render_status"] == "passed":
            shutil.copytree(
                prior / "development" / row["case_id"], destination / row["case_id"], copy_function=_copy
            )
    # Public folder contains no sampler fields. The two batches can be checked independently.
    additions = batch_render(
        sorted(added, key=lambda c: c["case_id"]), meta, root, out / "additional", workers
    )
    for row in additions:
        if row["render_status"] == "passed":
            shutil.copytree(
                out / "additional" / row["case_id"], destination / row["case_id"], copy_function=_copy
            )
    added_media = [{k: v for k, v in r.items() if k != "elapsed_s"} for r in additions]
    lines(out / "additional" / "index.jsonl", added_media)
    media = sorted(prior_rows + added_media, key=lambda c: c["case_id"])
    lines(destination / "index.jsonl", media)
    times = list(rows(private / "development_timing.jsonl"))
    times.extend(
        {k: r[k] for k in ("case_id", "render_status", "elapsed_s") if k in r} for r in additions
    )
    lines(secure / "development_timing.jsonl", times)
    report["development"] = dict(
        counts=Counter(r["render_status"] for r in media),
        seconds=sum(r.get("elapsed_s", 0.0) for r in times),
        index_sha256=digest(destination / "index.jsonl"),
    )
    write(secure / "render_status.json", report)
    print(
        len(prior_rows),
        "prior",
        len(added_media),
        "added",
        report["development"]["counts"],
        "original blind denominator and index preserved",
        flush=True,
    )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "root", "prior", "old_tag", "tag", "comparison", "out"):
        cli.add_argument(arg, type=str if arg in ("old_tag", "tag") else Path)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--n-each", type=int, default=2)
    extend(**vars(cli.parse_args()))
