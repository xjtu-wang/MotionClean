"""Separate learned parameters, coverage of calibration groups and action assignment."""

import csv

import pytest

from motionclean import calibration_audit as audit
from motionclean.benchmark_a import benchmark
from motionclean.core import read
from motionclean.evaluate import inject
from motionclean.inventory import inventory
from motionclean.pipeline import scan
from motionclean.quality_controls import continuous
from motionclean.score_a import verify


def pulse(amp):
    m = continuous("rest", 120)
    return inject(m, "pulse", 0, 180, amp / 0.27)[0]


def test_single_threshold_isolated_and_locked_lookup():
    x = pulse(0.030)
    group = audit.scans(x, {})["group"]
    out = audit.scans(x, {group: audit.FIXED}, "unseen")
    assert out["fitted"]
    e = out["events"]
    assert e["A1"] == e["angle_only"] == e["A2_locked"] == []
    assert e["both"] == e["position_only"] == e["fixed_where_fitted"] == e["A2"]
    assert [r["reason"] for r in e["position_only"]] == ["prediction_residual"]
    # A different fitted value must not get silently overwritten by the lower bound.
    varying = audit.scans(x, {group: dict(angle=0.60, residual=0.08)})["events"]
    assert varying["A2"] == [] and varying["fixed_where_fitted"]


def test_unseen_groups_still_get_the_conservative_policy():
    e = audit.scans(pulse(0.27), {})["events"]
    assert e["A2"] == e["A2_locked"] == e["fixed_where_fitted"]
    assert e["A2"][0]["action"] == "review"
    assert e["both"][0]["action"] == "invalidate"


def test_no_blind_source_read_and_no_silent_mismatch():
    with pytest.raises(ValueError, match="blind"):
        audit.trial(({"split": "test"}, None, None, None, None, None))
    with pytest.raises(ValueError, match="replay"):
        audit.compare_events({"A1": []}, {("step", "A1"): [{}]}, "step")
    with pytest.raises(ValueError, match="unpaired"):
        list(audit.challenge_rows([dict(split="calibration", samples=[])]))


def test_replay_same_single_take_and_deny_archive_change(tmp_path, fixture_path, monkeypatch):
    run = tmp_path / "fixture"
    root = fixture_path.parent
    inventory("synthetic", root, run)
    scan(root, run, "v3")
    folder = tmp_path / "matrix"
    benchmark(run, root, folder)
    monkeypatch.setattr(audit, "CASES", ())
    monkeypatch.setattr(audit, "EXTRA", ("rest",))
    target = tmp_path / "result"
    audit.run_study(run, root, folder, target)
    verify(target)
    info = read(target / "summary.json")
    assert info["interventions"] == 28 and info["replayed_event_lists"] == 60
    assert info["controls"] == 4
    with (target / "thresholds.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert all(not r["new_hit_vs_A2_hi"] and not r["new_hit_vs_A2_lo"] for r in table)
    assert len(table) == (1 + 1 + 28) * len(audit.ARMS)
    assert all(r["same_as_A2"] == r["injections"] for r in table if r["method"] == "fixed_where_fitted")
    (folder / "protocol.json").write_text("{}")
    with pytest.raises(ValueError, match="changed evaluation"):
        audit.run_study(run, root, folder, tmp_path / "rejected")
