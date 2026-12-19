"""Check this release against archived run manifests without running any experiments.

In the default mode only manifests, small reports and ZIP sizes are compared.
Pass --verify-zips to stream and hash the two archives without extracting media.
This is a check of the published run, not a validator for a new data collection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

if __package__:
    from .evidence_tables import EVIDENCE, verified_tables
else:
    from evidence_tables import EVIDENCE, verified_tables


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare_hash(path, expected):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    require(h.hexdigest() == expected, "different digest: " + str(path))


def manifest(folder, expected):
    path = folder / "checksums.json"
    compare_hash(path, expected)
    index = read(path)
    for name in ("params.json", "summary.json", "protocol.json", "calibration.json"):
        if name in index:
            compare_hash(folder / name, index[name])
    return index


def release(folder, expected, verify_zips):
    receipt = read(folder / "receipt.json")
    require(
        receipt["partitions_disjoint"]
        and set(expected) == {"development", "blind"}
        and receipt["batches"] == expected,
        "different delivery or overlapping cohorts",
    )
    for name, record in expected.items():
        path = folder / ("MotionClean-" + name + ".zip")
        require(path.stat().st_size == record["bytes"], "different ZIP size: " + name)
        if verify_zips:
            compare_hash(path, record["sha256"])


def check(run, comparison, verify_zips=False):
    tables = verified_tables(())
    p = read(tables / "provenance.json")
    require(
        p["authority"] == "review" and not p["training_launched"] and not p["independent_labels"],
        "unexpected authority",
    )
    freeze = p["freeze_sha256"]
    compare_hash(run / "freeze.json", freeze)
    tags = p["scans"]
    for name, info in tags.items():
        folder = run / "scans" / name
        index = manifest(folder, info["sha256"])
        params = read(folder / "params.json")
        require(
            params["source_freeze"] == freeze and params["code"] == info["code"],
            "different scan: " + name,
        )
        if name in {"fusion", "fusion_cold"}:
            require(
                all(index[k] == v for k, v in p["replayed_files"].items()), "different reconstruction"
            )
    for name, info in p["studies"].items():
        manifest(comparison / name, info["sha256"])
    for name in ("a-v3", "b-v1"):
        r = read(comparison / (name + "-report") / "report.json")
        require(
            r["input_sha256"] == p["studies"][name]["sha256"] and not r["skipped"],
            "different pairing: " + name,
        )
    manifest(run / "report-fusion-costed", p["cost_report"])
    summary = read(run / "report-fusion-costed" / "summary.json")
    require(
        summary["inventory_hash"] == freeze
        and summary["prediction_hash"] == tags["fusion"]["sha256"]
        and not summary["training_launched"],
        "different cost report",
    )
    replay = read(comparison / "source-replay" / "summary.json")
    require(
        replay == read(EVIDENCE / "source_replay.json")
        and replay["status"] == "passed"
        and not replay["labels_opened"]
        and replay["source_freeze"] == freeze,
        "different source replay",
    )
    t = read(comparison / "thresholds-v1" / "summary.json")
    require(
        t == read(EVIDENCE / "thresholds" / "summary.json")
        and t["freeze_sha256"] == freeze
        and t["input_sha256"] == p["studies"]["a-v3"]["sha256"]
        and not t["test_inputs_opened"],
        "different threshold cohort",
    )
    for f in ("normal_controls.csv", "thresholds.csv"):
        for root in (comparison / "thresholds-v1", EVIDENCE / "thresholds"):
            compare_hash(root / f, t["output_sha256"][f])
    for name, expected in read(tables / "checksums.json").items():
        compare_hash(comparison / "export-v3" / name, expected)
    release(run / "release", p["packages"], verify_zips)
    return dict(
        scope="published manifests and aggregate reports",
        source_files_reread=False,
        cached_payloads_rehashed=False,
        zip_hashes_checked=verify_zips,
        scans=len(tags),
        studies=len(p["studies"]) + 1,
        tables=len(p["tables"]),
        partitions=p["partitions"],
        cases={k: v["cases"] for k, v in p["packages"].items()},
        authority=p["authority"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("comparison", type=Path)
    cli.add_argument("--verify-zips", action="store_true")
    args = cli.parse_args()
    print(json.dumps(check(args.run, args.comparison, args.verify_zips), sort_keys=True))
