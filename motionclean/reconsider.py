"""Attach post-evidence observations as a second version without changing any predictions."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

from .core import digest, lines, read, rows, write
from .inventory import environment
from .review import write_app


def add_checks(first, corrections, out):
    batch = read(first / "batch.json")
    lock = read(first / "agent_lock.json")
    if (
        batch["blind"]
        or batch["index_hash"] != digest(first / "index.jsonl")
        or lock["sha256"] != digest(first / "agent_lock.jsonl")
    ):
        raise ValueError("require an unchanged development desk and visual lock")
    report = read(first / "report.json")
    audit = list(rows(first / "agent_review.jsonl"))
    public = list(rows(first / "index.jsonl"))
    locked = {r["case_id"]: r for r in rows(first / "agent_lock.jsonl")}
    evidence = {}
    with corrections.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["case_id"]
            if (
                key in evidence
                or key not in locked
                or not row["checked"].strip()
                or not row["after"].strip()
            ):
                raise ValueError("missing or duplicate post-check " + key)
            evidence[key] = dict(
                checked=row["checked"], after=row["after"], regression=row.get("regression", "")
            )
    if set(evidence) != set(locked) or len(audit) != len(public) or len(audit) != batch["count"]:
        raise ValueError("incomplete post-check queue")
    for result, entry in zip(audit, public):
        key = result["case_id"]
        if entry["case_id"] != key or result["agent"] != locked.get(key) or result["human"] is not None:
            raise ValueError("inconsistent first pass")
        if key not in evidence:
            continue
        second = evidence[key]
        result["second_pass"] = second
        result["regression_triggered"] |= bool(second["regression"])
        fields = entry["evidence"]["fields"]
        fields["二次检查"] = second["checked"]
        fields["复核结论"] = second["after"]
        if second["regression"]:
            fields["回归依据"] = second["regression"]
    out.mkdir(parents=True, exist_ok=False)
    for name in ("raw", "overlays"):
        if (first / name).exists():
            shutil.copytree(
                first / name,
                out / name,
                copy_function=os.link if first.stat().st_dev == out.stat().st_dev else shutil.copy2,
            )
    for name in ("cases.csv", "agent_lock.jsonl", "agent_lock.json"):
        shutil.copy2(first / name, out / name)
    lines(out / "index.jsonl", public)
    lines(out / "agent_review.jsonl", audit)
    report["second_pass"] = dict(
        environment=environment(),
        initial_package=batch["package_id"],
        initial_review_sha256=digest(first / "agent_review.jsonl"),
        source_sha256=digest(corrections),
        checks=len(evidence),
        truth=False,
        authority="review",
    )
    write(out / "report.json", report)
    body = (first / "index.html").read_text(encoding="utf-8")
    info = json.loads(
        body.split('<script id="dataset" type="application/json">')[1].split("</script>")[0]
    )["info"]
    info.append("自审观察在查看算法证据前单独锁定。二次检查只补充反证，保留先前判断和原始预测。")
    write_app(
        out, public, blind=False, prefix="raw/", source=report["protocol"]["source"].upper(), info=info
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("first", "corrections", "out"):
        p.add_argument(k, type=Path)
    add_checks(**vars(p.parse_args()))
