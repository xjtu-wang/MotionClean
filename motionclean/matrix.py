"""Run or print the offline HOLD comparison from a single project directory."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .inventory import ROOT


# Each step owns a new target. There is no automatic resume over a partial file.
def steps(run, comparison, root, workers):
    a = comparison / "a-v3"
    b = comparison / "b-v1"
    jobs = ("--workers", workers)
    paired = ("--run", run, "--tag", "pairedA1")
    yield "prepare", ("study", "hold", root, run, *jobs)
    for name, mode, arm, extra in (
        ("pairedA1", "A1", "G+D+V", ()),
        ("fusion", "fusion", "fusion", ("--previous", "pairedA1")),
        ("fusion035", "fusion", "fusion", ("--previous", "fusion", "--mu", "0.35")),
        ("fusion_cold", "fusion", "fusion", ()),
    ):
        yield (
            name,
            (
                "",
                "scan",
                run,
                "--root",
                root,
                "--tag",
                name,
                "--mode",
                mode,
                "--variant",
                arm,
                *extra,
                *jobs,
            ),
        )
        yield "verify-" + name, ("", "verify", run, "--tag", name)
    yield "plans", ("policy", run, "fusion", run / "plans-fusion")
    exp = run / "experiments-fusion-costed"
    yield "diagnostics", ("ablate", run, "--tag", "fusion", "--root", root, "--out", exp, *jobs)
    yield (
        "report",
        (
            "report",
            run,
            "fusion",
            exp,
            run / "plans-fusion",
            run / "report-fusion-costed",
            "--previous",
            "v3",
        ),
    )
    yield "quality", ("benchmark_a", run, root, a, "--tag", "v3", *jobs)
    yield "quality-score", ("score_a", a, comparison / "a-v3-report")
    yield "matching", ("matching_audit", a, comparison / "matching-v1")
    yield "thresholds", ("calibration_audit", run, root, a, comparison / "thresholds-v1", *jobs)
    yield (
        "quality-controls",
        ("quality_controls", comparison / "a-controls", "--run", run, "--root", root, *jobs),
    )
    yield "tempo", ("tempo_study", run, root, comparison / "tempo-v1", *jobs)
    yield "interpolation", ("interpolation_study", run, root, comparison / "interp-v4", *jobs)
    yield "scene", ("benchmark_b", run, root, "pairedA1", "fusion", a, b, *jobs)
    yield "scene-score", ("score_b", b, comparison / "b-v1-report")
    yield "counterfactual", ("counterfactual", run, root, comparison / "after.json")
    yield (
        "coverage",
        (
            "coverage_study",
            run,
            root,
            "pairedA1",
            b,
            comparison / "coverage-v1",
            *jobs,
            "--iterations",
            240,
            "--budgets",
            120,
            300,
        ),
    )
    yield "risk", ("risk_audit", run, "pairedA1", "fusion", a, b, comparison / "risk-v1", *jobs)
    yield "contact", ("contact_ablation", comparison / "contact-v1")
    yield "contact-review", ("contact_review", comparison / "contact-review-v1", *paired, *jobs)
    yield "wrench", ("wrench_review", comparison / "wrench-v1")
    yield "assets", ("asset_study", run, root, "pairedA1", comparison / "assets-v1", *jobs)
    yield "gaps", ("asset_gaps", comparison / "gaps-v1", *paired, "--root", root, *jobs)
    yield "fast", ("fast_audit", comparison / "fast-v1", *paired, *jobs)
    yield "replay", ("replay_check", run, root, comparison / "source-replay", *jobs)
    yield (
        "draw",
        ("extend_review", run, root, run / "review", "v3", "fusion", b, run / "review-paired", *jobs),
    )


def commands(run, comparison, root, workers=6, start="prepare", stop="draw"):
    tasks = dict(steps(run, comparison, root, workers))
    keys = list(tasks)
    if (
        not 1 <= workers <= 8
        or start not in keys
        or stop not in keys
        or keys.index(start) > keys.index(stop)
    ):
        raise ValueError("expected 1-8 workers and ordered steps: " + ", ".join(keys))
    if run.resolve() == comparison.resolve():
        raise ValueError("choose separate run and comparison outputs")
    for name in keys[keys.index(start) : keys.index(stop) + 1]:
        mod, *args = tasks[name]
        yield name, [sys.executable, "-um", "motionclean" + ("." + mod if mod else ""), *map(str, args)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("run", "comparison"):
        parser.add_argument(item, type=Path)
    parser.add_argument("--root", type=Path, default=Path("/data1/wang_hu/dataset/hold"))
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--start", default="prepare")
    parser.add_argument("--stop", default="draw")
    parser.add_argument(
        "--show", action="store_true", help="print commands without executing or writing"
    )
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("start at the project root")
    for path in [args.run, args.comparison]:
        if not path.resolve().is_relative_to((ROOT / "runs").resolve()):
            parser.error("place results in runs/ inside the current project")
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        TMPDIR=str(ROOT / ".work/tmp"),
    )
    if not args.show:
        (ROOT / ".work/tmp").mkdir(exist_ok=True, parents=True)
        if args.start == "prepare" and (args.run.exists() or args.comparison.exists()):
            parser.error("fresh comparison requires two unused output paths")
    for key, argv in commands(args.run, args.comparison, args.root, args.workers, args.start, args.stop):
        print(f"# {key}\n{shlex.join(argv)}", flush=True)
        if not args.show:
            subprocess.run(argv, env=env, check=True)


if __name__ == "__main__":
    main()
