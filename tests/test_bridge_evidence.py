"""Independent checks on linked breaks, exact durations and the frozen cohort."""

import pytest

from scripts import check_bridge as audit


def test_duration_counts_shared_flank_once_and_never_links_on_a_cut():
    # [0,20) -> [21,31) -> [32,63). The following two short clips
    # touch this chain at frame 63, but belong to a new support plane.
    links = {
        ("one", 20, 21): dict(left=20, right=10),
        ("one", 31, 32): dict(left=10, right=31),
        ("one", 93, 94): dict(left=30, right=29),
        ("other", 30, 31): dict(left=30, right=30),
    }
    assert audit.joined_durations(links) == {
        "under_one_clips": 4,
        "under_one_frames": 90,
        "one_to_two_clips": 1,
        "one_to_two_frames": 31,
        "added_frames": 3,
    }


def test_flanks_do_not_branch():
    with pytest.raises(ValueError, match="branch"):
        audit.joined_durations(
            {
                ("one", 20, 21): dict(left=20, right=10),
                ("one", 20, 22): dict(left=20, right=10),
            }
        )


def test_published_interventions_and_component_lengths():
    counts = audit.evidence()
    assert (counts["takes"], counts["frames"], counts["controls"]) == (77, 496672, 609)
    assert counts["bridge"] == 600 and counts["stress_rows"] == 2545
    assert counts["joined"]["under_one_clips"] == 282
    assert counts["joined"]["one_to_two_clips"] == 116


def test_reject_credited_inherited_frame(monkeypatch):
    original = audit.table

    def drift(name):
        rows = original(name)
        if name == "bridge-stress/by_gap":
            row = next(r for r in rows if r["panel"] == "extra" and r["target_mm"] == "-1")
            row["screened"] = "1"
        return rows

    monkeypatch.setattr(audit, "table", drift)
    with pytest.raises(ValueError, match="counterfactual source"):
        audit.evidence()
