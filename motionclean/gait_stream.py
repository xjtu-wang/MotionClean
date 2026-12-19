"""Stream only scalar score tables, never motion, from a read-only source.

An interrupted evaluation can be resumed from the last complete record.
Consume the stream on the analysis host to produce a sealed CSV package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from .core import digest, encode
from .gait_bank import inputs, replay
from .gait_consistency import assess
from .gait_replay import sensor, verified
from .gait_sequence_study import metrics, reduce_rows
from .gait_study import records
from .gait_target import TARGET, jobs
from .inventory import environment, parallel
from .lafan import ARCHIVE_SHA256
from .run_gait_report import long_mask, save


def paired(job, *, rim=False):
    archive, root, rec, mode, locations = job
    from .gait_air import ARMS, evaluate

    measurements, labels, rows = replay(job, True)
    data = inputs(measurements)
    d = assess(*data, sensor(archive, rec["take"]))
    t, s, w, _, v = data
    np.testing.assert_array_equal(d.masks["phase"], measurements["masks"]["phase"])
    if rim:
        from .gait_replay import orientation
        from .gait_rim import ARMS
        from .gait_rim import evaluate as check_rim

        check_rim(t, s, w, d, v["tracks"], orientation(archive, rec["take"]))
    else:
        evaluate(t, s, w, d, v["tracks"])
    # Nothing from labels, intervention, or edited interval is sent to evaluate.
    n = len(t.keep)
    for r in rows:
        core = np.zeros(n, bool)
        core[r["start"] : r["end"]] = True
        stance = np.zeros_like(core)
        if mode.startswith("shift"):
            stance[r["landing"] : r["release"]] = True
        wrong = stance & labels["test"].get("wrong", False)
        if (core.sum(), stance.sum(), wrong.sum()) != (r["frames"], r["stance"], r["wrong"]):
            raise ValueError("target changed")
        outcome = metrics(t, d.masks, core, stance, wrong, methods=ARMS)
        for key in r.keys() & outcome.keys():
            if outcome[key] != r[key]:
                raise ValueError("inconsistent validation")
        r.update(outcome)
        r["eval_peak"] = int((core & (np.linalg.norm(d.scores["q"], axis=1) > 0.45)).sum())
        for key in ARMS:
            mask = d.masks[key]
            r[key + "_peak"] = int((core & mask & (np.linalg.norm(d.scores["q"], axis=1) > 0.45)).sum())
            r[key + "_stance_long"] = int((long_mask(mask, t.cuts, t.f["dt"]) & stance).sum())
    return rows


def emit(value):
    print(encode(value), flush=True)


def score(archive, root, panel, workers, start, stop):
    """One line for each completed task. Limit to numerical reports."""
    from .gait_air import ARMS

    if not 1 <= workers <= 6:
        raise ValueError("1–6 workers")
    if panel in (
        "speed",
        "register",
        "stance-raw",
        "clock-raw",
        "moments-raw",
        "sensitivity-raw",
        "grade-raw",
        "ballistic-raw",
    ):
        if panel == "ballistic-raw":
            from .gait_ballistics import ARMS, run
        elif panel == "grade-raw":
            from .gait_grade import ARMS, run
        elif panel == "sensitivity-raw":
            from .gait_sensitivity import ARMS, run
        elif panel == "moments-raw":
            from .gait_feasibility import ARMS, run
        elif panel == "clock-raw":
            from .gait_clock import SCHEDULES as ARMS
            from .gait_clock import run
        elif panel == "stance-raw":
            from .gait_stance import ARMS, run
        elif panel == "register":
            from .gait_register import ARMS, run
        else:
            from .gait_speed import ARMS, run

        folder, _, rows = verified(archive, root, "raw")
        evidence = digest(folder / "checksums.json")
        todo = [
            (archive, root, folder, row)
            for row in rows
            if panel in ("stance-raw", "grade-raw") or row["info"][0]["family"] == "run"
        ]
        func = run
        expected = 21 if panel in ("stance-raw", "grade-raw") else 4
    elif panel in ("target", "rim-target"):
        from functools import partial

        if panel == "rim-target":
            from .gait_rim import ARMS
        items = records(archive, root)
        todo = list(jobs(archive, root, items))
        evidence = digest(root / TARGET / "checksums.json")
        func = partial(paired, rim=panel == "rim-target")
        expected = sum(len(x[4]) for x in todo)
    elif panel in (
        "sole",
        "rim-sole",
        "pivot",
        "clearance",
        "joint",
        "model",
        "rigid",
        "stance",
        "reach",
        "change",
        "anchor",
        "end",
        "visibility",
        "grade",
        "clock",
    ):
        if panel == "grade":
            from .gait_grade import ARMS, measure, trials
        elif panel == "visibility":
            from .gait_visibility import ARMS, measure, trials
        elif panel == "end":
            from .gait_truncation import ARMS, measure, trials
        elif panel == "anchor":
            from .gait_incline import ARMS, measure, trials
        elif panel == "clock":
            from .gait_clock import ARMS, measure, trials
        elif panel == "change":
            from .gait_change import ARMS, measure, trials
        elif panel == "reach":
            from .gait_reach import ARMS, measure, trials
        elif panel == "stance":
            from .gait_stance import ARMS, measure, trials
        elif panel == "rigid":
            from .gait_rigid import ARMS, measure, trials
        elif panel == "model":
            from .gait_mass_controls import ARMS, measure, trials
        elif panel == "joint":
            from functools import partial

            from .gait_clearance import JOINT as ARMS
            from .gait_clearance import measure, trials

            measure = partial(measure, joint=True)
        elif panel == "clearance":
            from .gait_clearance import ARMS, measure, trials
        elif panel == "pivot":
            from .gait_pivot import ARMS, measure, trials
        elif panel == "rim-sole":
            from .gait_tilt import ARMS, measure, trials
        else:
            from .gait_sole import ARMS, measure, trials

        todo = list(trials())
        evidence = hashlib.sha256(encode(todo).encode()).hexdigest()
        func = measure
        expected = len(todo) * len(ARMS)
    elif panel in ("contrast", "edge-contrast", "rim-contrast"):
        from functools import partial

        from .gait_confirm import evaluate_control, methods, trials

        edge = "rim" if panel == "rim-contrast" else panel.startswith("edge")
        ARMS = methods(edge)

        todo = list(trials())
        evidence = hashlib.sha256(encode(todo).encode()).hexdigest()
        func = partial(evaluate_control, edge=edge)
        expected = len(todo) * len(ARMS)
    elif panel == "single" or panel.startswith(
        (
            "air-",
            "level-",
            "edge-",
            "rim-",
            "tilt-",
            "pivot-",
            "clearance-",
            "joint-",
            "model-",
            "end-",
            "anchor-",
            "change-",
            "reach-",
            "rigid-",
        )
    ):
        from .gait_replay import evaluate, suite

        kind, _, frozen = panel.partition("-")
        if not frozen:
            kind, frozen = True, "single"
        ARMS = suite(kind)[0]
        folder, receipt, rows = verified(archive, root, frozen)
        evidence = digest(folder / "checksums.json")
        todo = [(archive, folder, frozen, row, kind) for row in rows]
        func = evaluate
        expected = receipt["cases"]
    else:
        raise ValueError("unsupported stream")
    if start < 0 or start >= len(todo):
        raise ValueError("start index")
    end = min(stop, len(todo)) if stop is not None else len(todo)
    if end <= start:
        raise ValueError("empty block")
    emit(
        dict(
            panel=panel,
            archive_sha256=ARCHIVE_SHA256,
            parent=evidence,
            jobs=len(todo),
            cases=expected,
            arms=list(ARMS),
            environment=environment(),
            workers=workers,
            authority="review_only",
        )
    )
    for i, result in enumerate(parallel(func, todo[start:end], workers), start):
        if panel.endswith("-raw") or panel in ("speed", "register"):
            cases = [dict(__table=k, **x) for k, v in result.items() for x in v]
        else:
            cases = result if panel in ("target", "rim-target") else result["cases"]
        if not cases or any(
            not all(isinstance(x, (int, float, str, np.number, type(None))) for x in row.values())
            for row in cases
        ):
            raise ValueError("only scalar measurements may be streamed")
        emit(dict(index=i, rows=cases, sha256=hashlib.sha256(encode(cases).encode()).hexdigest()))
        if i % 100 == 0 or i == end - 1:
            print(panel, i + 1, end, file=sys.stderr, flush=True)


def read_stream(lines):
    initial = None
    count = 0
    for line in lines:
        item = json.loads(line)
        if "panel" in item:
            if initial is None:
                initial = item
                if (
                    item.get("authority") != "review_only"
                    or item.get("archive_sha256") != ARCHIVE_SHA256
                ):
                    raise ValueError("unknown scope")
            elif item != initial:
                raise ValueError("inconsistent replay version or source")
            continue
        if initial is None or item["index"] != count:
            raise ValueError("disordered result")
        if hashlib.sha256(encode(item["rows"]).encode()).hexdigest() != item["sha256"]:
            raise ValueError("modified score")
        count += 1
        yield initial, item["rows"]
    if initial is None or count != initial["jobs"]:
        raise ValueError("incomplete stream")


def publish(dest, lines):
    cases = []
    receipt = None
    for receipt, piece in read_stream(lines):
        cases.extend(piece)
    if receipt is not None and (
        receipt["panel"].endswith("-raw") or receipt["panel"] in ("speed", "register")
    ):
        from collections import defaultdict

        from .gait_replay import aggregate

        pack = defaultdict(list)
        for row in cases:
            pack[row.pop("__table")].append(row)
        if receipt["panel"] == "ballistic-raw":
            from .gait_ballistics import raw_summary

            save(dest, raw_summary(pack), receipt)
            return
        if receipt["panel"] == "grade-raw":
            from .gait_grade import raw_summary

            save(dest, raw_summary(pack), receipt)
            return
        if receipt["panel"] == "sensitivity-raw":
            from .gait_sensitivity import raw_summary

            save(dest, raw_summary(pack), receipt)
            return
        if receipt["panel"] == "moments-raw":
            from .gait_feasibility import raw_summary

            save(dest, raw_summary(pack), receipt)
            return
        if receipt["panel"] == "clock-raw":
            from .gait_clock import raw_summary

            save(dest, raw_summary(pack), receipt)
            return
        if receipt["panel"] == "stance-raw":
            from .gait_stance import raw_summary

            save(dest, raw_summary(pack), receipt)
            return
        if receipt["panel"] == "register":
            from .gait_register import summarize

            save(dest, summarize(pack), receipt)
            return
        if receipt["panel"] == "speed":
            from .gait_speed import summarize

            save(dest, summarize(pack), receipt)
            return
        if len(pack["by_take"]) != receipt["cases"] * len(receipt["arms"]):
            raise ValueError("missing raw table")
        save(dest, aggregate([pack], "raw", extended=receipt["panel"].split("-")[0]), receipt)
        return
    if receipt is None or len(cases) != receipt["cases"]:
        raise ValueError("incomplete case list")
    if receipt["panel"] in (
        "sole",
        "rim-sole",
        "pivot",
        "clearance",
        "joint",
        "model",
        "rigid",
        "stance",
        "reach",
        "change",
        "anchor",
        "end",
        "visibility",
        "grade",
        "clock",
    ):
        if receipt["panel"] == "grade":
            from .gait_grade import summarize
        elif receipt["panel"] == "visibility":
            from .gait_visibility import summarize
        elif receipt["panel"] == "end":
            from .gait_truncation import summarize
        elif receipt["panel"] == "anchor":
            from .gait_incline import summarize
        elif receipt["panel"] == "clock":
            from .gait_clock import summarize
        elif receipt["panel"] == "change":
            from .gait_change import summarize
        elif receipt["panel"] == "reach":
            from .gait_reach import summarize
        elif receipt["panel"] == "stance":
            from .gait_stance import summarize
        elif receipt["panel"] == "rigid":
            from .gait_rigid import summarize
        elif receipt["panel"] == "model":
            from .gait_mass_controls import summarize
        elif receipt["panel"] == "joint":
            from .gait_clearance import JOINT, summarize

            save(dest, summarize(cases, JOINT), receipt)
            return
        elif receipt["panel"] == "clearance":
            from .gait_clearance import summarize
        elif receipt["panel"] == "pivot":
            from .gait_pivot import summarize
        elif receipt["panel"] == "rim-sole":
            from .gait_tilt import summarize
        else:
            from .gait_sole import summarize

        save(dest, summarize(cases), receipt)
        return
    if receipt["panel"] in ("contrast", "edge-contrast", "rim-contrast"):
        from .gait_confirm import summarize

        save(
            dest,
            summarize(
                cases,
                edge="rim"
                if receipt["panel"] == "rim-contrast"
                else receipt["panel"].startswith("edge"),
            ),
            receipt,
        )
        return
    if receipt["panel"].endswith("-ik"):
        from .gait_replay import aggregate

        save(
            dest, aggregate([dict(cases=cases)], "ik", extended=receipt["panel"].split("-")[0]), receipt
        )
        return
    data = dict(cases=cases)
    for key, cols in (("summary", ("mode",)), ("strata", ("group", "mode"))):
        data[key] = reduce_rows(cases, cols, methods=tuple(receipt["arms"]))
    save(dest, data, receipt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="operation", required=True)
    host = sub.add_parser("score")
    host.add_argument("archive", type=Path)
    host.add_argument("root", type=Path)
    host.add_argument(
        "--panel",
        required=True,
        choices=(
            "target",
            "sole",
            "rim-sole",
            "pivot",
            "pivot-raw",
            "clearance",
            "clearance-raw",
            "clearance-ik",
            "clearance-batch",
            "clearance-single",
            "joint",
            "joint-raw",
            "joint-ik",
            "joint-batch",
            "joint-single",
            "model",
            "model-raw",
            "model-batch",
            "model-ik",
            "model-single",
            "rigid",
            "rigid-raw",
            "rigid-ik",
            "rigid-batch",
            "rigid-single",
            "register",
            "speed",
            "stance",
            "stance-raw",
            "reach",
            "reach-raw",
            "change",
            "change-raw",
            "anchor",
            "end",
            "visibility",
            "grade",
            "clock",
            "end-raw",
            "end-ik",
            "end-batch",
            "end-single",
            "anchor-raw",
            "anchor-batch",
            "anchor-single",
            "anchor-ik",
            "clock-raw",
            "moments-raw",
            "sensitivity-raw",
            "grade-raw",
            "ballistic-raw",
            "change-batch",
            "change-single",
            "change-ik",
            "reach-batch",
            "reach-single",
            "reach-ik",
            "pivot-ik",
            "pivot-batch",
            "pivot-single",
            "tilt-raw",
            "tilt-ik",
            "tilt-batch",
            "tilt-single",
            "single",
            "air-raw",
            "air-batch",
            "air-ik",
            "air-single",
            "edge-raw",
            "edge-ik",
            "edge-batch",
            "edge-single",
            "rim-raw",
            "rim-ik",
            "rim-batch",
            "rim-single",
            "rim-target",
            "rim-contrast",
            "edge-contrast",
            "level-raw",
            "level-ik",
            "level-batch",
            "level-single",
            "contrast",
        ),
    )
    host.add_argument("--workers", type=int, default=2)
    host.add_argument("--start", type=int, default=0)
    host.add_argument("--stop", type=int)
    local = sub.add_parser("collect")
    local.add_argument("dest", type=Path)
    args = vars(p.parse_args())
    if args.pop("operation") == "score":
        score(**args)
    else:
        publish(args["dest"], sys.stdin)
