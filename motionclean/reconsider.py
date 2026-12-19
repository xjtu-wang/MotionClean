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


def verified_checks(first, directory):
    receipt = read(directory / "protocol.json")
    if (
        receipt["first_pass"] != digest(first / "agent_review.jsonl")
        or receipt["checks_sha256"] != digest(directory / "checks.jsonl")
        or receipt["truth"] is not False
    ):
        raise ValueError("numerical observations belong to a different first pass")
    records = {r["case_id"]: r for r in rows(directory / "checks.jsonl")}
    if len(records) != receipt["checked"]:
        raise ValueError("duplicated observations")
    return records, receipt


def _fmt(number, digits=2):
    return "未知" if number is None else f"{number:.{digits}f}"


def describe(check):
    if check["status"] != "passed":
        return {"局部复算": "临近失效边界，证据不足。"}
    a, b = check["checked"]
    sides = []
    for side in check["sides"]:
        label = "左足" if side["side"] == "Left" else "右足"
        speeds = "/".join(_fmt(x) for x in side["horizontal_m_s"])
        sides.append(f"{label} {speeds} m/s，低位接触候选 {_fmt(side['support_s'])} 秒")
    raw = "、".join(_fmt(100 * x) for x in check["root_step_m"]) or "无"
    brief = {
        "局部复算": f"只看 [{a}, {b})。疑点相邻步长（厘米）为 {raw}。全身同姿且根点不动 {check['unchanged_steps']} 步。",
        "足部复算": "峰帧足点水平速度，按原始帧差分。"
        + "。".join(sides)
        + "。接触为推测，不能代替受力。",
        "静态投影": f"计入全部足点时，质心投影到足点凸包的有符号距离为 {_fmt(check['com_margin_all_feet_m'], 3)} m。正值表示在外，动态动作可短暂越界。",
    }
    boxes = []
    for i, box in enumerate(check["props"], 1):
        if box["geometry"] == "missing":
            boxes.append(f"道具 {i} 形状不可用")
            continue
        for h, p in enumerate(box["palms"], 1):
            boxes.append(
                f"道具 {i} 掌点 {h} 与估计表面相距 {_fmt(p['gap_m'], 3)} m，物体系相对速率 {_fmt(p['relative_m_s'])} m/s，窗内近距共动 {_fmt(p['moving_together_near_s'])} 秒"
            )
    if boxes:
        brief["刚体复算"] = "。".join(boxes) + "。距离为负表示在估计框内。"
    return brief


def add_checks(first, corrections, out, measurements=None):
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
    numerical = {}
    receipt = None
    if measurements is not None:
        numerical, receipt = verified_checks(first, measurements)
        if numerical.keys() != locked.keys():
            raise ValueError("incomplete numerical checks")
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
        if numerical:
            obs = numerical[key]
            if obs["peak"] != result["peak"] or obs["sha256"] != result["sha256"]:
                raise ValueError("recheck peak or sample does not match")
            result["numerical_checks"] = obs
            fields.update(describe(obs))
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
        numerical_receipt=receipt,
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
    p.add_argument("--measurements", type=Path)
    add_checks(**vars(p.parse_args()))
