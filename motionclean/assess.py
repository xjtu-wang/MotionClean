"""Evaluation-only process. Compare sealed predictions to new independent ballots."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .ablate import _decision
from .core import digest, lines, read, rows, write
from .evaluate import routing_metrics
from .inventory import frozen, load_arrays
from .pipeline import verify_snapshot
from .review import QUALITY, decisions
from .scene_scan import B_VARIANTS, SceneConfig, classify, interaction_names


def independent_support(references, keys):
    """A skeleton opinion or a measured contact cannot label counterfactual necessity."""
    out = {}
    lookup = {x["case_id"]: x for x in keys}
    for r in references:
        k = r["case_id"]
        if k in out or k not in lookup:
            raise ValueError("unknown or duplicate reference")
        c = lookup[k]
        if (
            r["evidence"] not in {"matched_counterfactual", "validated_physical_reference"}
            or r["flat_support"] not in {"compatible", "dependent"}
            or not r.get("evidence_id")
            or not r.get("protocol")
            or r["source_sha256"] != c["sha256"]
            or r["source_frame"] != c["peak"]
        ):
            raise ValueError("independent matched counterfactual evidence required")
        out[k] = "flat" if r["flat_support"] == "compatible" else "dependent"
    return out


def compare_human(data):
    """Point labels only. This is neither event recall nor unweighted video duration."""
    compared = [x for x in data if x["ballot"]]
    quality = [r for r in compared if r["ballot"]["quality"] != "uncertain"]
    ints = [
        r
        for r in compared
        if "unknown" not in r["ballot"]["interaction"] and "unknown" not in r["interaction"]
    ]
    return dict(
        draws=len(data),
        independent_takes=len({r["id"] for r in data}),
        ballots=len(compared),
        unsubmitted=len(data) - len(compared),
        quality_labeled=len(quality),
        quality_disputed=len(compared) - len(quality),
        quality_matrix=dict(Counter(r["ballot"]["quality"] + "/" + r["pred_quality"] for r in quality)),
        interaction_paired=len(ints),
        interaction_agreements=sum(
            set(r["interaction"]) == set(r["ballot"]["interaction"]) for r in ints
        ),
        flat_opinions=dict(Counter(r["ballot"]["flat_support"] for r in compared)),
        unit="one independent draw of a source-time point with replacement",
        limitations="Opinion agreement is descriptive. Repeated takes and missing labels limit inference.",
    )


def assess(run, tag, review, ballot, out, references=None):
    scan = run / "scans" / tag
    verify_snapshot(scan)
    config = SceneConfig.from_snapshot(read(scan / "params.json")["scene"])
    private = review / "evaluation_only"
    protocol = read(private / "protocol.json")
    spec = read(review / "blind/batch.json")
    if (
        not spec["blind"]
        or protocol["snapshot"] != digest(scan / "checksums.json")
        or protocol["keys"]["test"] != digest(private / "test_key.jsonl")
        or spec["index_hash"] != read(private / "render_status.json")["blind"]["index_sha256"]
    ):
        raise ValueError("blind batch mismatch")
    votes = decisions(review / "blind", read(ballot))
    public = {r["case_id"]: r for r in rows(review / "blind/index.jsonl")}
    keys = list(rows(private / "test_key.jsonl"))
    if {r["case_id"] for r in keys} != set(public) or len(keys) != len(public) or not keys:
        raise ValueError("invalid blind denominator")
    truth = independent_support(rows(references) if references else [], keys)
    original = {m["id"]: m for m in frozen(run)}
    variants = B_VARIANTS
    data = []
    for c in keys:
        uid = c["id"]
        k = c["case_id"]
        if (
            original[uid]["split"] != "test"
            or original[uid]["sha256"] != c["sha256"]
            or c["sampling_group"] != "uniform_time"
        ):
            raise ValueError("not an independent test-time draw")
        vote = votes.get(k) if public[k]["render_status"] == "passed" else None
        r = dict(
            case_id=k,
            id=uid,
            source_frame=c["peak"],
            ballot=vote,
            reference=truth.get(k),
            pred_quality="unassessed",
            interaction=["unknown"],
            routes={v: "unassessed" for v in variants},
        )
        if read(scan / "records" / (uid + ".json"))["status"] == "passed":
            f = load_arrays(scan / "cache" / (uid + ".b.npz"))
            j = int(np.searchsorted(f["frame"], c["peak"]))
            if j == len(f["frame"]) or f["frame"][j] != c["peak"]:
                raise ValueError("missing original frame")
            r["pred_quality"] = QUALITY[int(f["quality"][j])]
            if f["support"][j] != 0:
                r["interaction"] = interaction_names(
                    int(f["interaction_bits"][j]), bool(f["interaction_observed"][j])
                )
            for v in variants:
                r["routes"][v] = str(_decision({**f, **classify(f, config, v)}, f["quality"])[j])
        data.append(r)
    metrics = {}
    for v in variants:
        res = routing_metrics([r["reference"] for r in data], [r["routes"][v] for r in data], 1)
        # One row is a uniform-time draw. Counts are not measured seconds.
        metrics[v] = {
            k.removesuffix("_s") + "_draws" if k.endswith("_s") else k: x for k, x in res.items()
        }
    report = dict(
        approved=False,
        authority="evaluation_only",
        snapshot=protocol["snapshot"],
        ballot_sha256=digest(ballot),
        support_reference_sha256=digest(references) if references else None,
        status="passed" if len(truth) == len(keys) == len(votes) else "insufficient_labels",
        opinion=compare_human(data),
        counterfactual_draws=len(truth),
        variants=metrics,
    )
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    lines(out / "matched.jsonl", data)
    write(out / "assessment.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("tag")
    for arg in ("review", "ballot", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--references", type=Path)
    assess(**vars(p.parse_args()))
