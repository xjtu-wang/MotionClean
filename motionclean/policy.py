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
from .training import Windows, adapt, starts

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
    chunks = []
    for r in records:
        stride = max(1, round(3 / r["dt"]))
        for start in range(r["center_start"], r["center_end"], stride):
            chunks.append(dict(r, center_start=start, center_end=min(start + stride, r["center_end"])))

    def priority(r):
        return stable_seed(
            (r.get("source"), r.get("parent_take", r.get("take")), r["center_start"], r["center_end"]),
            seed,
        )

    chunks.sort(key=priority)
    out = []
    for r in chunks:
        take = min(r["center_end"] - r["center_start"], int(np.floor((budget + 1e-9) / r["dt"])))
        if take <= 0:
            continue
        j = r["center_start"]
        if take < r["center_end"] - r["center_start"]:
            rng = np.random.default_rng(priority(r))
            j = int(rng.integers(j, r["center_end"] - take + 1))
        chosen = dict(r, center_start=j, center_end=j + take)
        out.append(chosen)
        budget -= duration(chosen)
    return out


def robot_increment(views, records, robot_sha256):
    """Recompute valid centers after externally adjudicated robot cuts. Never edit the parent pool."""
    eligible = [
        r if "windows" in r else next(adapt([r]))
        for r in views
        if r["view"] == "flat_candidate" and r["split"] == "development"
    ]
    index = defaultdict(list)
    keys = {(v["take"], v["sha256"]) for v in eligible}
    contract = None
    for r in records:
        key = (r["take"], r["sha256"])
        if (
            r["robot_sha256"] != robot_sha256
            or key not in keys
            or r["end"] <= r["start"]
            or r["decision"] not in ("viable", "failed", "unknown")
        ):
            raise ValueError("unpaired robot selection")
        config = (r["parameters_sha256"], r["initialization"], r["target_convention"], r["scale"])
        if not all(config) or contract and contract != config:
            raise ValueError("robot configuration drift")
        contract = config
        index[key].append(r)
    for group in index.values():
        group.sort(key=lambda x: x["start"])
        if any(a["end"] > b["start"] for a, b in zip(group, group[1:])):
            raise ValueError("overlapping robot decisions")
    result = []
    for v in eligible:
        w = Windows(**v["windows"])
        for r in index[v["take"], v["sha256"]]:
            if r["decision"] != "viable":
                continue
            a, b = max(r["start"], v["start"]), min(r["end"], v["end"])
            if a >= b:
                continue
            center = starts(a, b, w, v.get("sampling_mode", "strict"))
            if center:
                result.append(
                    dict(
                        v,
                        view="robot_increment",
                        start=a,
                        end=b,
                        t_start_s=v["t_start_s"] + (a - v["start"]) * v["dt"],
                        t_end_s=v["t_start_s"] + (b - v["start"]) * v["dt"],
                        shorter_than_three=b - a < 3,
                        center_start=center[0],
                        center_end=center[1],
                        robot_sha256=robot_sha256,
                        parameters_sha256=r["parameters_sha256"],
                    )
                )
    return result


def cohorts(views, seed, robot_views=None):
    views = [r if "center_start" in r else next(adapt([r])) for r in views]
    full = {
        name: [
            r
            for r in views
            if r["view"] == v and r["split"] == "development" and r["center_start"] is not None
        ]
        for name, v in ARMS.items()
    }
    if robot_views is not None:
        full["AB_robot"] = robot_views
    seconds = {name: sum(map(duration, items)) for name, items in full.items()}
    budget = min(seconds.values())
    equal = {k: _draw(v, budget, stable_seed("uniform", seed)) for k, v in full.items()}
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
            matched[arm].extend(_draw(table[arm], target, stable_seed((fam, diff), seed)))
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


def paired_cluster(rows_in, baseline, candidate, metric, seed=32, n_boot=2000, *, planned=None):
    """Cluster bootstrap over the same takes and independent variation over paired seeds."""
    by = {}
    seen = set()
    for r in rows_in:
        if r["arm"] not in (baseline, candidate):
            continue
        key = (r["arm"], r["seed"], r["cluster"])
        if key in seen:
            raise ValueError("aggregate repeated trials per seed and cluster before inference")
        seen.add(key)
        if r.get(metric) is None:
            continue
        v = float(r[metric])
        if not np.isfinite(v):
            raise ValueError("nonfinite outcome")
        by[key] = v
    grid = (
        seen
        if planned is None
        else {(r["arm"], r["seed"], r["cluster"]) for r in planned if r["arm"] in (baseline, candidate)}
    )
    if not seen <= grid:
        raise ValueError("unplanned paired scores")
    seeds = sorted({x[1] for x in grid})
    clusters = sorted({x[2] for x in grid})
    if not seeds or not clusters:
        return dict(status="insufficient_labels", paired_seeds=0, delta=None)
    if len(by) != 2 * len(seeds) * len(clusters):
        return dict(
            status="insufficient_labels",
            reason="incomplete paired matrix",
            delta=None,
            expected=2 * len(seeds) * len(clusters),
            observed=len(by),
            missing=2 * len(seeds) * len(clusters) - len(by),
        )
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
    views = list(adapt(rows(scan / "views.jsonl")))
    out.mkdir(exist_ok=False, parents=True)
    checks = validate_preflight(config)
    seed = read(run / "protocol.json")["seed"]
    fingerprints = {
        k: digest(Path(v))
        for k, v in config.items()
        if k
        in {
            "retargeter",
            "trainer",
            "evaluator",
            "robot",
            "policy_params",
            "confirmed_flat_tests",
            "independent_labels",
            "robot_decisions",
        }
        and v
        and Path(v).is_file()
    }
    robot = None
    if config.get("robot_decisions"):
        if "robot" not in fingerprints or "robot_decisions" not in fingerprints:
            checks.append("missing robot selection evidence")
        else:
            robot = robot_increment(views, rows(config["robot_decisions"]), fingerprints["robot"])
            lines(out / "robot_increment.jsonl", robot)
    tables, match = cohorts(views, seed, robot)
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
    failures = [r for r in errors if r["module"] in ("B_only", "ingest_or_quality", "scene_or_export")]
    lines(out / "b_only_failures.jsonl", failures)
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
                        source_failure_count=len(failures) if arm == "B" else None,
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
            b_only_failures=len(failures),
            training_launched=False,
            robot_increment="missing_data"
            if robot is None
            else ("ready" if robot else "insufficient_labels"),
            input_hashes=fingerprints,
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
