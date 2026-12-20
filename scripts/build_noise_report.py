"""Rebuild the same-amplitude noise comparison from numeric records.

Run with --check to verify the public tables without BVHs, GMR, a GPU or a policy.
The source decision pipeline never reads policy measurements.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import noise_tables as nt
from scripts.build_tolerance_report import emit, publish
from scripts.noise_bridge_tables import bridges, joint_evidence
from scripts.noise_load_tables import loads, sensitivity
from scripts.noise_peak_tables import summarize as peak_tables
from scripts.tolerance_inputs import DEST, load, packed, reports, require

FOLDER = DEST.parent / "run-noise"
COUNTS = {
    "source": 112,
    "cross": 48,
    "contacts": 94,
    "additive": 70,
    "superposed": 876,
    "drift": 937,
    "bridges": 436,
    "loads": 432,
    "repair": 432,
    "boundary": 544,
    "heldout": 240,
    "peaks": 696,
    "meta": 1,
    "track": 46,
    "probe": 23,
}


POLICY_INPUTS = ("meta", "track", "probe")


def expected(source_only=False):
    return {k: n for k, n in COUNTS.items() if not source_only or k not in POLICY_INPUTS}


def measurements(work, *, source_only=False):
    for k, n in expected(source_only).items():
        if k in POLICY_INPUTS:
            rows = list(reports(work / "paired.log", k.upper()))
        else:
            with (work / (k + ".jsonl")).open() as stream:
                rows = [json.loads(x) for x in stream]
        require(len(rows) == n, f"incomplete {k}")
        yield k, rows


def assemble(data, *, source_only=False):
    require({k: len(rows) for k, rows in data.items()} == expected(source_only), "incomplete audit")
    tables = nt.source_tables(data["source"])
    tables.update(nt.crossed(data["source"], data["cross"]))
    tables.update(nt.contacts(data["contacts"]))
    tables.update(bridges(data["bridges"]))
    tables["group_checks"] = joint_evidence(tables["group_checks"], tables["bridge_trials"])
    tables["boundary"] = sensitivity(data["source"], [r for r in data["boundary"] if "take" in r])
    tables.update(loads(data["loads"], data["repair"], [r for r in data["boundary"] if "group" in r]))
    tables.update(
        loads(*([r[k] for r in data["heldout"]] for k in ("record", "bounds", "audit")), followup=True)
    )
    tables.update(nt.superposed(data["superposed"]))
    tables.update(nt.drift_review(data["drift"], data["source"], data["superposed"]))
    tables.update(nt.counterexamples(data["contacts"]))
    tables.update(nt.counterexamples(data["additive"], continuous=True))
    tables["challenge_summary"] = nt.phase_summary(tables)
    tables.update(peak_tables(data))
    if not source_only:
        tables.update(nt.tracking(data, tables["windows"]))
    for r in tables["crossed"]:
        name = r["metric"]
        for cond, key in (("clean", "clean"), (r["condition"], "both")):
            other = next(
                z for z in tables["source"] if z["condition"] == cond and z["gate"] == r["gate"]
            )
            require(r[key] == other[name], "cross-over endpoints disagree with normal pipeline")
    return tables


def files(data, *, source_only=False):
    from scripts.build_noise_review import render

    tables = assemble(data, source_only=source_only)
    assets = {k + ".csv": emit(rows) for k, rows in tables.items()}
    assets["index.html"] = render(tables, source_only=source_only)
    return assets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-run", type=Path, help="Pack numerical outputs once into an empty folder")
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--check", action="store_true")
    p.add_argument("--source-only", action="store_true", help="Skip the policy log and the policy page")
    args = p.parse_args()
    counts = expected(args.source_only)
    folder = args.folder
    archive = folder / "measures"
    if args.from_run:
        if args.check or (folder.exists() and any(folder.iterdir())):
            p.error("use an empty directory to save new records without --check")
        data = dict(measurements(args.from_run, source_only=args.source_only))
        assets = files(data, source_only=args.source_only)
        archive.mkdir(parents=True)
        for key, rows in data.items():
            (archive / (key + ".jsonl.xz")).write_bytes(packed(rows))
    else:
        require(
            {p.name for p in archive.glob("*.jsonl.xz")} == {k + ".jsonl.xz" for k in counts},
            "missing or unexpected input",
        )
        assets = files({k: load(folder, k) for k in counts}, source_only=args.source_only)
    publish(folder, assets, args.check)


if __name__ == "__main__":
    main()
