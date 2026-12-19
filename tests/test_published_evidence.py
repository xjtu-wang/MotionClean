"""Validate denominators and the allowed scope of the released aggregate tables."""

import csv
from pathlib import Path

import pytest

from motionclean.core import read
from motionclean.score_a import verify

ROOT = Path(__file__).resolve().parents[1] / "evidence" / "validation" / "tables"


def data(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def test_provenance_and_expected_aggregate_denominators():
    verify(ROOT)
    info = read(ROOT / "provenance.json")
    assert info["recordings"] == sum(info["partitions"].values()) == 276
    assert sum(info["seconds_by_partition"].values()) == pytest.approx(info["seconds"])
    assert len(info["replayed_files"]) == 6
    assert not info["training_launched"] and info["independent_labels"] == 0
    assert info["R"] is info["F"] is info["pollution"] is None
    for name, n in info["tables"].items():
        rows = data(name)
        assert len(rows) == n
        assert not {"id", "source_file", "parent_take", "sha256", "actor", "take"}.intersection(rows[0])
        assert all(r.get("split", "") in ("", "development", "calibration") for r in rows)


@pytest.mark.parametrize("split,n", [("development", 168), ("calibration", 54)])
def test_denominators_and_contexts(split, n):
    sums = [r for r in data("faults") if r["fault"] == "all_injected" and r["split"] == split]
    assert len(sums) == len({r["method"] for r in sums}) == 47
    for r in sums:
        assert float(r["new_hit"]) <= float(r["matches"]) <= float(r["event_count"]) == n * 28
        assert 0 <= float(r["unsafe_centers_s"]) <= float(r["required_blocked_s"]) + 1e-6
    for r in data("quality"):
        if r["split"] != split:
            continue
        assert int(r["takes"]) == n
        assert sum(
            float(r[k]) for k in ("direct_s", "review_s", "short_s", "after_1s_s")
        ) == pytest.approx(float(r["source_s"]), abs=1e-5)
    arms = [r for r in data("scene") if r["split"] == split]
    assert len(arms) == len({r["variant"] for r in arms}) == 18
    for r in arms:
        assert r["F"] == r["R"] == r["pollution"] == ""
        assert float(r["missing_labels_s"]) == float(r["source_s"])
        assert sum(
            float(r[k]) for k in ("kept_s", "review_s", "reject_s", "unassessed_s")
        ) == pytest.approx(float(r["source_s"]), abs=1e-5)
    for r in data("context"):
        assert int(r["total"]) == int(r["insufficient_context"]) + int(r["available"])
        assert int(r["context"]) <= min(int(r["whole"]), int(r["available"]))
    for r in data("review_budget"):
        assert float(r["review_s"]) <= float(r["eligible_s"])
        assert float(r["protected_s"]) <= float(r["reference_s"])


def test_replay_receipt_and_experiment_index():
    replay = read(ROOT.parent / "source_replay.json")
    info = read(ROOT / "provenance.json")
    assert replay["status"] == "passed" and not replay["labels_opened"]
    assert replay["source_freeze"] == info["freeze_sha256"] and replay["frames"] == info["frames"]
    for tag, digest in replay["scans"].items():
        assert info["scans"][tag]["sha256"] == digest
        assert replay["results"][tag]["differences"] == {}
    assert (
        sum(v["intervals"] for v in info["views"].values())
        == replay["results"]["fusion"]["indexed_ranges"]
    )
    with (ROOT.parent / "experiments.csv").open() as stream:
        entries = list(csv.DictReader(stream))
    assert len(entries) == len({r["experiment"] for r in entries})
    for e in entries:
        assert None not in e
        assert (ROOT.parent / e["evidence"]).is_file()
        assert e["status"] in {"passed", "failed", "missing_data", "insufficient_labels", "ready"}


def test_loss_conservation_and_gate_costs():
    seen = set()
    for r in data("fast"):
        assert sum(
            float(r[k]) for k in ("source_edge_s", "direct_s", "window_only_s", "fast_center_s")
        ) == pytest.approx(float(r["fast_s"]), abs=1e-6)
        seen.add((r["split"], r["arm"]))
    assert len(seen) == 16
    for r in data("fast_paired"):
        assert float(r["lost_s"]) == pytest.approx(
            float(r["direct_s"]) + float(r["neighbor_only_s"]), abs=1e-6
        )
        for unit in ["phases_s", "contacts_s"]:
            components = [
                float(v["seconds"])
                for v in data("fast_reasons")
                if v["arm"] == r["arm"] and v["unit"] == unit and v["split"] == r["split"]
            ]
            assert sum(components) == pytest.approx(float(r["lost_s"]), abs=1e-6)
    for split in ["development", "calibration"]:
        for arm in ("G+D", "G+V", "G+D+V"):
            costs = {
                r["schedule"]: float(r["projected_extra_s"])
                for r in data("B_variants")
                if r["split"] == split and r["variant"] == arm
            }
            assert costs["off"] == 0 < costs["disputed"] <= costs["all"]
    assert sum(int(r["placements"]) for r in data("gaps") if r["arm"] == "default") == 955


def test_matching_policies_and_every_scripted_ablation():
    scores = {(r["split"], r["method"]): r for r in data("faults") if r["fault"] == "all_injected"}
    assert len(data("scene_controls")) == 25 * 3 * 18
    total = 0
    for row in data("matching"):
        key = row["split"], row["method"]
        if row["policy"] == "include_review":
            assert float(row["unsafe_s"]) == pytest.approx(
                float(scores[key]["unsafe_centers_s"]), abs=1e-6
            )
            if row["peak_ms"] == "50":
                assert int(row["added"]) == float(scores[key]["new_hit"])
                total += int(row["events"])
    assert total == 55944
    assert len({r["method"] for r in data("faults") if r["fault"] == "hidden1"}) == 47
    for name in ["quality_subgroups", "scene_subgroups"]:
        for r in data(name):
            if int(r["takes"]) < 2:
                assert all(not v for k, v in r.items() if k.endswith(("_lo", "_hi")))
