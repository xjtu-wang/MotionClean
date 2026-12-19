"""Freeze paired cohorts and generate commands; this module never starts shared training."""

from __future__ import annotations

import argparse
import shlex
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .core import digest, lines, read, rows, stable_seed, write
from .inventory import environment, frozen
from .pipeline import verify_snapshot
from .robot_eval import missing

ARMS = {"minimum": "minimum", "A": "quality_pool", "B": "b_only", "AB": "flat_candidate"}
METRICS = (
    "retarget_success",
    "abnormal_seconds",
    "contact_offset_s",
    "SR",
    "MPKPE_m",
    "early_stop_rate",
    "wall_seconds",
    "accelerator_hours",
)


def duration(r):
    return (r["center_end"] - r["center_start"]) * r["dt"]


def _draw(records, budget, seed):
    """Select whole source centers in seeded chunks, never changing the parent window."""
    rng = np.random.default_rng(seed)
    chunks = []
    for r in records:
        stride = max(1, round(3 / r["dt"]))
        for start in range(r["center_start"], r["center_end"], stride):
            chunks.append(dict(r, center_start=start, center_end=min(start + stride, r["center_end"])))
    rng.shuffle(chunks)
    out = []
    for r in chunks:
        take = min(r["center_end"] - r["center_start"], int(np.floor((budget + 1e-9) / r["dt"])))
        if take <= 0:
            continue
        j = int(rng.integers(r["center_start"], r["center_end"] - take + 1))
        chosen = dict(r, center_start=j, center_end=j + take)
        out.append(chosen)
        budget -= duration(chosen)
    return out


def cohorts(views, seed):
    full = {
        name: [
            r
            for r in views
            if r["view"] == v and r["split"] == "development" and r["center_start"] is not None
        ]
        for name, v in ARMS.items()
    }
    seconds = {name: sum(map(duration, items)) for name, items in full.items()}
    budget = min(seconds.values())
    equal = {k: _draw(v, budget, stable_seed("uniform/" + k, seed)) for k, v in full.items()}
    groups = defaultdict(lambda: defaultdict(list))
    for arm, items in full.items():
        for r in items:
            groups[(r["family"], r["difficulty"])][arm].append(r)
    matched = {arm: [] for arm in full}
    matching = []
    for (fam, diff), table in sorted(groups.items()):
        available = {k: sum(map(duration, table[k])) for k in full}
        target = min(available.values())
        matching.append(
            dict(
                family=fam, difficulty=diff, available_s=available, target_s=target, excluded=target == 0
            )
        )
        for arm in full:
            matched[arm].extend(_draw(table[arm], target, stable_seed((fam, diff, arm), seed)))
    return dict(full=full, equal_random=equal, matched=matched), matching


def validate_preflight(config):
    required = (
        "retargeter",
        "trainer",
        "evaluator",
        "robot",
        "architecture",
        "train_steps",
        "policy_params",
        "confirmed_flat_tests",
        "independent_labels",
    )
    issues = [f"missing {k}" for k in required if not config.get(k)]
    for k in (
        "retargeter",
        "trainer",
        "evaluator",
        "robot",
        "policy_params",
        "confirmed_flat_tests",
        "independent_labels",
    ):
        if config.get(k) and not Path(config[k]).is_file():
            issues.append(f"not a file {k}")
    if config.get("train_steps") and (
        type(config["train_steps"]) is not int or config["train_steps"] <= 0
    ):
        issues.append("invalid train_steps")
    return issues


def commands(config, cohort, seed, job):
    """Adapter contract for a future trainer. Generated argv is data, never shell-executed."""

    def arg(k):
        return str(config.get(k) or f"<{k}>")

    target = job / "retargeted.jsonl"
    base = ["--robot", arg("robot"), "--seed", str(seed)]
    return [
        shlex.join(x)
        for x in (
            [arg("retargeter"), "--manifest", str(cohort), "--out", str(target), *base],
            [
                arg("trainer"),
                "--manifest",
                str(target),
                "--steps",
                arg("train_steps"),
                "--architecture",
                arg("architecture"),
                "--params",
                arg("policy_params"),
                "--output",
                str(job / "policy"),
                *base,
            ],
            [
                arg("evaluator"),
                "--test-manifest",
                arg("confirmed_flat_tests"),
                "--policy",
                str(job / "policy"),
                "--out",
                str(job / "metrics.jsonl"),
                *base,
            ],
        )
    ]


def paired_cluster(rows_in, baseline, candidate, metric, seed=32, n_boot=2000):
    """Cluster bootstrap over the same takes and independent variation over paired seeds."""
    by = {}
    for r in rows_in:
        if r["arm"] not in (baseline, candidate) or r.get(metric) is None:
            continue
        key = (r["arm"], r["seed"], r["cluster"])
        if key in by:
            raise ValueError("aggregate repeated trials per seed and cluster before inference")
        v = float(r[metric])
        if not np.isfinite(v):
            raise ValueError("nonfinite outcome")
        by[key] = v
    seeds = sorted({x[1] for x in by})
    clusters = sorted({x[2] for x in by})
    if not seeds or not clusters:
        return dict(status="insufficient_labels", paired_seeds=0, delta=None)
    if len(by) != 2 * len(seeds) * len(clusters):
        return dict(status="insufficient_labels", reason="incomplete paired matrix", delta=None)
    d = np.array([[by[candidate, s, c] - by[baseline, s, c] for c in clusters] for s in seeds])
    rng = np.random.default_rng(seed)

    def interval(x):
        if len(x) < 2:
            return None
        return np.quantile(
            rng.choice(x, (n_boot, len(x)), replace=True).mean(1), [0.025, 0.975]
        ).tolist()

    return dict(
        status="passed" if len(seeds) >= 3 and len(clusters) > 1 else "insufficient_labels",
        paired_seeds=len(seeds),
        independent_clusters=len(clusters),
        delta=float(d.mean()),
        per_seed=d.mean(1),
        cluster_ci95=interval(d.mean(0)),
        seed_ci95=interval(d.mean(1)),
    )


def plan(run, tag, out, config, seeds=(11, 29, 47)):
    inventory = frozen(run)
    scan = run / "scans" / tag
    verify_snapshot(scan)
    views = list(rows(scan / "views.jsonl"))
    out.mkdir(exist_ok=False, parents=True)
    checks = validate_preflight(config)
    seed = read(run / "protocol.json")["seed"]
    tables, match = cohorts(views, seed)
    lines(out / "matching.jsonl", match)
    lines(out / "robot_eval.jsonl", (missing(m) for m in inventory))
    tests = [
        r
        for r in views
        if r["split"] == "test" and r["view"] in ("minimum", "hoi_candidate", "terrain_candidate")
    ]
    lines(out / "test_candidates.jsonl", tests)
    train_keys = {(r["source"], r["parent_take"]) for r in views if r["split"] == "development"}
    if any((r["source"], r["parent_take"]) in train_keys for r in tests):
        raise ValueError("training and test take overlap")
    if not tests:
        checks.append("no held-out candidates")
    for m in inventory:
        if m["status"] != "ready":
            checks.append(f"unreadable take {m['id']}")
    errors = list(rows(scan / "errors.jsonl"))
    lines(out / "b_only_failures.jsonl", errors)
    result = []
    for condition, table in tables.items():
        for arm, items in table.items():
            name = f"{condition}-{arm}"
            file = out / (name + ".jsonl")
            lines(file, items)
            for s in seeds:
                job = out / f"{name}-{s}"
                result.append(
                    dict(
                        name=name,
                        arm=arm,
                        budget=condition,
                        seed=s,
                        manifest=file.name,
                        manifest_sha256=digest(file),
                        sample_center_s=sum(map(duration, items)),
                        clips=len(items),
                        takes=len({x["parent_take"] for x in items}),
                        families=Counter(r["family"] for r in items),
                        status="missing_data" if checks or not items else "ready",
                        commands=commands(config, file, s, job),
                        metrics={k: None for k in METRICS},
                    )
                )
    lines(out / "matrix.jsonl", result)
    write(
        out / "preflight.json",
        dict(
            environment=environment(),
            config=config,
            source_takes=len(inventory),
            source_seconds=sum(m["duration_s"] or 0 for m in inventory),
            view_hash=digest(scan / "views.jsonl"),
            failed_inputs=len(errors),
            b_only_failures=len(errors),
            training_launched=False,
            robot_increment="missing_data",
            reasons=checks,
            authority="plan_only",
            paired_seeds=list(seeds),
            controls="source-center duration to within one frame per stratum, 3 s random chunks",
            evaluation="confirmed flat hard cases only after independent review; interaction routing separately",
            comparisons="SR, MPKPE, early stops, retarget and resources. Never compare training rewards.",
        ),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("tag")
    p.add_argument("out", type=Path)
    p.add_argument("--config", type=Path, default=Path("configs/downstream.json"))
    a = p.parse_args()
    print(len(plan(a.run, a.tag, a.out, read(a.config))), "paired plans, no jobs submitted")
