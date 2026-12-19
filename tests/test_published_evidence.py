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
