"""Check whole-cycle attribution separately from local force flags."""

import numpy as np
import pytest

from scripts.gait_witnesses import audit, inventory, remove_unanchored


def data(a=0, z=3, b=6, votes=6, unknown=0):
    return (
        dict(start=a, lift=a + 1, other=z, other_lift=z + 1, end=b, votes=votes),
        [
            dict(start=a + 1, end=z, votes=6, unknown=unknown),
            dict(start=z + 1, end=b, votes=6, unknown=0),
        ],
    )


def replay(cycles, flights, left=2, r=5):
    keep = np.ones(9, bool)
    ref = keep.copy()
    ref[left:r] = False
    flags = dict(contact=ref, assigned=keep, disputed=~keep, rejected=~keep)
    return audit(
        "example",
        flags,
        ref,
        keep,
        dict(no_dispute=keep, consensus=keep),
        set(),
        cycles,
        flights,
        0.3,
        keep,
    )


def test_overlap_cannot_combine_two_partial_cycles():
    c1, f1 = data()
    c2, f2 = data(3, 6, 9)
    ys, rows = replay([c1, c2], f1 + [f2[1]], left=2, r=7)
    assert not ys["cycle6"][2:7].any()
    assert rows[0]["covering_cycles"] == 0
    assert rows[0]["max_votes"] == ""
    assert rows[0]["flight_votes"] == "6|6"


def test_opposite_phase_not_in_gap_can_disqualify_a_cycle():
    c, fs = data(unknown=1)
    ys, rows = replay([c], fs, left=4, r=6)
    assert ys["cycle6_assigned"].all()
    assert not ys["cycle_all"][4:6].any()
    assert rows[0]["unassigned"] == 0
    fs[0]["unknown"] = 0
    fs[0]["votes"] = 4
    assert not replay([c], fs, left=4, r=6)[0]["cycle_all"][4:6].any()
    fs[0]["votes"] = 6
    assert replay([c], fs, left=4, r=6)[0]["cycle_all"].all()


def test_local_clear_does_not_count_for_global_fit():
    c, fs = data(votes=0)
    ys, rows = replay([c], fs)
    assert rows[0]["max_votes"] == 0 and rows[0]["assigned_clear"] == 3
    assert not ys["cycle6_assigned"][2:5].any()


def test_empty_flights_cannot_count_as_a_witness():
    c = dict(start=1, lift=4, other=4, other_lift=7, end=7, votes=6)
    ys, rows = replay([c], [])
    assert rows[0]["flight_count"] == 0 and not rows[0]["complete_evidence"]
    assert ys["cycle6"].all() and not ys["cycle_all"][2:5].any()


def test_no_anchor_across_cut_and_no_partial_evidence():
    c, fs = data()
    for flights, cuts in ((fs[:1], set()), (fs + fs, set()), (fs, {5})):
        with pytest.raises(ValueError):
            inventory([c], flights, cuts, 9)
    y = np.ones(5, bool)
    kept = remove_unanchored(y, np.arange(5) < 2, {2})
    assert y.all() and kept.tolist() == [True, True, False, False, False]


def test_equal_cost_checks_preexisting_frames_before_recount():
    from scripts.gait_witnesses import equal_cost

    m = np.ones(9, bool)
    d = np.zeros_like(m)
    d[4] = True
    old = m.copy()
    old[0] = False
    ms = dict(contact=m, rejected=d, assigned=m, disputed=~m)
    arms, rows = equal_cost("example", ms, old, m, m, set(), 0.25)
    assert len(arms) == 4 and all(x["remaining"] == 0 for x in rows)
    assert all(x["old_flagged"] == 1 and x["gained_flagged"] == 0 for x in rows)
    assert rows[1]["indirect"] == 8


def test_review_budget_requires_joint_value_and_observed_support():
    from scripts.gait_priority import component, maximize

    opts = component(9, [(2, 3), (5, 6)], [0, 1], np.ones(9, bool), 0.25)
    assert opts[1][0] == 0 and opts[2][0] == 9
    combined = maximize([opts, {0: (0, ()), 1: (8, (2,))}])
    assert [combined[i][0] for i in range(4)] == [0, 8, 9, 17]
    empty = component(9, [(2, 3), (5, 6)], [0, 1], np.zeros(9, bool), 0.25)
    assert all(score == 0 for score, _ in empty.values())
