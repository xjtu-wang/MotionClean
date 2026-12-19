"""Reproducible run from source inventory to offline review. Does not download or train."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from .ablate import experiment
from .core import read, write
from .delivery import package
from .inventory import ROOT, environment, inventory
from .pipeline import scan, verify_snapshot
from .policy import plan
from .report import make_report
from .review import build
from .sample_review import prepare
from .scene_scan import SceneConfig


def study(source, root, run, workers=1, notes=None):
    """Each stage is independently callable. Never overwrite an existing experiment."""
    start = perf_counter()
    clocks = {}

    def stage(name, fn, *args, **kwargs):
        print(f"[{name}]", flush=True)
        then = perf_counter()
        result = fn(*args, **kwargs)
        clocks[name] = perf_counter() - then
        return result

    stage("inventory", inventory, source, root, run, workers=workers)
    stage("baseline", scan, root, run, "baseline", workers, config=SceneConfig(min_sole_up=-1.0))
    stage("v3", scan, root, run, "v3", workers, previous="baseline")
    for name in ("baseline", "v3"):
        stage("verify_" + name, verify_snapshot, run / "scans" / name)
    stage("plans", plan, run, "v3", run / "plans", read(ROOT / "configs/downstream.json"))
    stage("experiments", experiment, run, root, "v3", run / "experiments", workers)
    stage(
        "report", make_report, run, "v3", run / "experiments", run / "plans", run / "report", "baseline"
    )
    stage("review", prepare, run, "v3", root, run / "review", min(workers, 8))
    if source == "synthetic" and notes is None:
        notes = ROOT / "evidence/development/fixture_observation.csv"
    if notes:
        stage(
            "desk",
            build,
            run,
            "v3",
            root,
            run / "review",
            notes,
            run / "desk",
            min(workers, 8),
            "baseline",
        )
        stage("delivery", package, run, run / "review", run / "desk", run / "release", min(workers, 8))
    write(
        run / "timings.json",
        dict(
            environment=environment(),
            workers=workers,
            wall_s=perf_counter() - start,
            stage_seconds=clocks,
        ),
    )
    print("completed", run, clocks, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", choices=("synthetic", "hold"))
    p.add_argument("root", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    p.add_argument("--notes", type=Path, help="existing observations for the exact anonymous batch")
    study(**vars(p.parse_args()))
