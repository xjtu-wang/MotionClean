import csv

import pytest

from motionclean.ablate import experiment
from motionclean.core import read
from motionclean.inventory import inventory
from motionclean.pipeline import scan
from motionclean.policy import plan
from motionclean.report import bootstrap, make_report, routing


def test_report_partition_and_downstream_contract(tmp_path, fixture_path):
    run = tmp_path / "report"
    root = fixture_path.parent
    inventory("synthetic", root, run)
    scan(root, run, "base")
    scan(root, run, "new", previous="base")
    experiment(run, root, "new", run / "exp")
    plan(run, "new", run / "plans", {})
    report = make_report(run, "new", run / "exp", run / "plans", run / "out", "base")
    assert report["checked_takes"] == 1 and report["changes"]["changed_takes"] == 0
    assert report["diagnostics"]["injections"] == 11 and report["plan_count"] == 36
    assert read(run / "out/authority.json")["promoted"] is False
    with (run / "out/B_variants.csv").open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 15 and all(r["R"] == r["F"] == r["pollution"] == "" for r in data)
    with pytest.raises(ValueError):
        list(routing([dict(durations_s={"flat": 1}, R=0)], ()))


def test_paired_take_interval_keeps_methods_matched():
    rows = [
        dict(
            fault="pulse",
            split="development",
            action="alert",
            method="A3",
            id=str(i),
            corrected_event=True,
            new_miss=False,
            delta_guarded_normal_loss_proxy_s=0.1,
            delta_leak_s=-0.1,
        )
        for i in range(5)
    ]
    (result,) = bootstrap(rows, 42, 200)
    assert result["take_ci_low"] == result["take_ci_high"] == result["paired_recall_delta_vs_A1"] == 1
