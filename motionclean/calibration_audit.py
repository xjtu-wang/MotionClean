"""Separate threshold effects from adaptive grouping on the frozen A challenges.

The original test split is never loaded. A2_locked uses the clean *control clip*
to freeze the lookup for paired sensitivity only. That arm cannot be deployed.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .benchmark_a import CHALLENGES, _challenge, intervention_window
from .compare import event_score, events_cost, paired_ci
from .core import digest, encode, lines, read, rows, stable_seed, write
from .inventory import environment, frozen, load_source, parallel
from .quality_controls import CASES, EXTRA, _template, continuous
from .quality_scan import Thresholds, features, quality_scan
from .score_a import verify

# These are the two existing lower bounds in quality_scan.fit_calibration.
FIXED = {"residual": 0.025, "angle": 0.45}
STATIC = {
    "A1": Thresholds(),
    "position_only": Thresholds(prediction_m=FIXED["residual"]),
    "angle_only": Thresholds(local_step_rad=FIXED["angle"]),
    "both": Thresholds(prediction_m=FIXED["residual"], local_step_rad=FIXED["angle"]),
}
ARMS = (*STATIC, "fixed_where_fitted", "A2_locked", "A2")
BASELINES = ("A1", "A2")
SPLITS = ("development", "calibration")


def scans(m, calibration, control_group=None):
    f = features(m)
    observed = str(f["group"])
    locked = observed if control_group is None else control_group
    events = {k: quality_scan(f, "A1", t)["events"] for k, t in STATIC.items()}
    for k, params in (
        ("fixed_where_fitted", FIXED if observed in calibration else None),
        ("A2_locked", calibration.get(locked)),
        ("A2", calibration.get(observed)),
    ):
        events[k] = quality_scan(f, "A2", calibration={observed: params} if params else {})["events"]
    return dict(group=observed, fitted=observed in calibration, events=events)


def compare_events(actual, records, fault):
    for arm in BASELINES:
        if encode(actual[arm]) != encode(records[fault, arm]):
            raise ValueError("A replay does not match the archive: " + fault + " " + arm)


def cost(m, result):
    stats = {}
    for arm, events in result["events"].items():
        r = events_cost(m, events)
        stats[arm] = dict(
            source_s=r["source_s"],
            loss_s=r["base_center_s"] - r["center_s"],
            review_s=r["review_s"],
            affected=int(r["base_center_s"] > r["center_s"]),
            same_as_A2=int(events == result["events"]["A2"]),
        )
    return stats


def trial(job):
    meta, record, root, folder, calibration, seed = job
    if meta["split"] not in SPLITS or record["status"] != "passed":
        raise ValueError("unavailable control or blind split")
    uid = meta["id"]
    if any(meta[k] != record[k] for k in ("id", "sha256", "split", "source", "parent_take")):
        raise ValueError("different parent")
    m = load_source(root, meta)
    path = folder / "takes" / uid
    baseline = {
        ("original", r["method"]): r["events"]
        for r in rows(path / "original.jsonl")
        if r["method"] in BASELINES
    }
    baseline.update(
        {
            (r["fault"], r["method"]): r["events"]
            for r in rows(path / "predictions.jsonl")
            if r["method"] in BASELINES
        }
    )
    original = scans(m, calibration)
    compare_events(original["events"], baseline, "original")
    clip, j = intervention_window(m, uid, seed)
    control = scans(clip, calibration)
    compare_events(control["events"], baseline, "unchanged")
    if (
        [int(clip.frames[0]), int(clip.frames[-1]) + 1] != record["clip"]
        or control["group"] != record["control"]["group"]
        or original["group"] != record["original"]["group"]
    ):
        raise ValueError("control mismatch")
    saved = {r["fault"]: r for r in rows(path / "interventions.jsonl")}
    samples = []
    for fault in CHALLENGES:
        where = min(j, round(1 / clip.dt)) if fault == "drift" else j
        sample, key = _challenge(clip, fault, stable_seed((uid, fault), seed), where)
        pred = scans(sample, calibration, control["group"])
        expected = dict(
            **key,
            fault=fault,
            observed_n=len(sample.frames),
            observation_group=pred["group"],
            start_offset=where,
        )
        if encode(expected) != encode(saved[fault]):
            raise ValueError("challenge changed " + fault)
        compare_events(pred["events"], baseline, fault)
        scores = {}
        for name, events in pred["events"].items():
            r = event_score(sample, key, events, control["events"][name])
            scores[name] = dict(
                new_hit=r["new_hit"],
                strict=r["strict"],
                direct_matches=r["direct_matches"],
                unsafe_s=r["unsafe_centers"] * m.dt,
                excess_s=r["excess_lost_centers"] * m.dt,
                same_as_A2=int(events == pred["events"]["A2"]),
            )
        samples.append(
            dict(
                fault=fault,
                group=pred["group"],
                unfitted=int(not pred["fitted"]),
                changed=int(pred["group"] != control["group"]),
                switched=int(pred["fitted"] != control["fitted"]),
                scores=scores,
            )
        )
    return dict(
        id=uid,
        split=meta["split"],
        rate=round(1 / m.dt),
        original_group=original["group"],
        control_group=control["group"],
        original=cost(m, original),
        samples=samples,
    )


def challenge_rows(records):
    """Cluster by parent. Never count several perturbations as independent parents."""
    for split in SPLITS:
        cohort = [r for r in records if r["split"] == split]
        if not cohort:
            continue
        for r in cohort:
            if tuple(s["fault"] for s in r["samples"]) != CHALLENGES:
                raise ValueError("unpaired interventions")
        for axis, groups in (
            ("all", ["all"]),
            ("rate", sorted({r["rate"] for r in cohort})),
            ("fault", CHALLENGES),
        ):
            for g in groups:
                parents = [r for r in cohort if axis != "rate" or r["rate"] == g]
                units = [
                    [s for s in r["samples"] if axis != "fault" or s["fault"] == g] for r in parents
                ]
                samples = [s for batch in units for s in batch]
                header = dict(
                    split=split,
                    stratum=axis,
                    group=g,
                    takes=len(parents),
                    injections=len(samples),
                    changed_group=sum(s["changed"] for s in samples),
                    changed_support=sum(s["switched"] for s in samples),
                    unfitted=sum(s["unfitted"] for s in samples),
                )
                fields = ("new_hit", "strict", "unsafe_s", "excess_s")
                for name in ARMS:
                    values = [s["scores"][name] for s in samples]
                    result = dict(
                        **header, method=name, **{k: sum(r[k] for r in values) for k in values[0]}
                    )
                    if axis != "fault":
                        for k in ("loss_s", "review_s", "affected", "same_as_A2"):
                            result["original_" + k] = sum(r["original"][name][k] for r in parents)
                    else:
                        for k in ("loss_s", "review_s", "affected", "same_as_A2"):
                            result["original_" + k] = None
                    delta = [
                        [
                            np.mean([s["scores"][name][k] - s["scores"]["A2"][k] for s in batch])
                            for k in fields
                        ]
                        for batch in units
                    ]
                    ci = paired_ci(delta, stable_seed((split, axis, g), 20261219))
                    for i, k in enumerate(fields):
                        for stat in ("delta", "lo", "hi"):
                            result[k + "_vs_A2_" + stat] = None if ci[stat] is None else ci[stat][i]
                    yield result


def negatives():
    for case, fps in [(c, rate) for c in CASES + EXTRA for rate in (30, 60, 120)] + [
        ("demo_clean", 120)
    ]:
        m = (
            intervention_window(_template(), "fixture", 2026)[0]
            if case == "demo_clean"
            else continuous(case, fps)
        )
        # Never present a synthetic case as a calibrated HOLD observation.
        for arm, r in cost(m, scans(m, {})).items():
            if arm in STATIC:
                yield dict(case=case, fps=fps, method=arm, **r)


def export(path, entries):
    with path.open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=entries[0], lineterminator="\n")
        w.writeheader()
        for row in entries:
            w.writerow(
                {
                    k: round(float(v), 9) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def run_study(run, root, folder, out, workers=1):
    start = perf_counter()
    verify(folder)
    config = read(folder / "protocol.json")
    sources = [r for r in frozen(run) if r["split"] in SPLITS]
    reference = list(rows(folder / "results.jsonl"))
    index = {r["id"]: r for r in reference}
    if (
        not sources
        or len(sources) != len(reference)
        or len(sources) != len(index)
        or len({(m["source"], m["parent_take"]) for m in sources}) != len(sources)
        or set(index) != {r["id"] for r in sources}
        or len(sources) != config["source_n"]
        or tuple(config["challenges"]) != CHALLENGES
    ):
        raise ValueError("incomplete or repeated parent")
    params = run / "scans" / config["tag"] / "calibration.json"
    if digest(run / "freeze.json") != config["source_freeze"] or digest(params) != config["calibration"]:
        raise ValueError("stale input")
    calibration = read(params)
    allowed = {m["parent_take"] for m in sources if m["split"] == "calibration"}
    if any(not set(row["takes"]) <= allowed for row in calibration.values()):
        raise ValueError("non-calibration fit")
    out.mkdir(parents=True, exist_ok=False)
    tasks = [(m, index[m["id"]], root, folder, calibration, config["seed"]) for m in sources]
    results = []
    for r in parallel(trial, tasks, workers):
        results.append(r)
        if len(results) % 20 == 0:
            print(len(results), len(tasks), round(perf_counter() - start, 1), flush=True)
    lines(out / "parents.jsonl", results)
    reports = list(challenge_rows(results))
    export(out / "thresholds.csv", reports)
    tests = list(negatives())
    export(out / "normal_controls.csv", tests)
    summary = dict(
        environment=environment(),
        input_sha256=digest(folder / "checksums.json"),
        freeze_sha256=config["source_freeze"],
        calibration_sha256=config["calibration"],
        methods=ARMS,
        splits=Counter(r["split"] for r in results),
        interventions=sum(len(r["samples"]) for r in results),
        replayed_event_lists=len(results) * (2 + len(CHALLENGES)) * len(BASELINES),
        seed=config["seed"],
        controls=len(tests) // len(STATIC),
        fixed_bounds=FIXED,
        calibrated={
            k: dict(takes=len(r["takes"]), angle=r["angle"], residual=r["residual"])
            for k, r in calibration.items()
        },
        time_s=perf_counter() - start,
        workers=workers,
        independent_labels=0,
        authority="diagnostic",
        test_inputs_opened=False,
        caveats="Controls are synthetic. A2_locked uses the unmodified window for attribution only. Calibration results are in-sample.",
        output_sha256={p.name: digest(p) for p in (out / "thresholds.csv", out / "normal_controls.csv")},
    )
    write(out / "summary.json", summary)
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(encode(summary), flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "root", "folder", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    a = p.parse_args()
    run_study(a.run, a.root, a.folder, a.out, a.workers)
