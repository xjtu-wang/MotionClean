from dataclasses import replace

import numpy as np
import pytest

from motionclean.core import ranges
from motionclean.run_flight import near_ends, trace
from motionclean.run_sensitivity import complete_only, joins, one, threshold_masks
from motionclean.scene_controls import control_motion


def test_fragment_conservation_including_zero_width_cuts_and_outskirts():
    base = np.zeros(24, bool)
    base[[3, 4, 9, 10, 11, 17, 18, 22]] = True
    cuts = np.zeros_like(base)
    cuts[[11, 20]] = True
    y = base.copy()
    y[[0, 1, 6, 12, 13, 14, 15, 16, 19, 20, 21, 23]] = True
    d = joins(base, y, cuts)
    assert (d["joined"], d["partial"], d["outskirts"], d["islands"]) == (1, 2, 3, 2)
    assert d["partial_frames"] == 4 and d["join_frames"] == 5 and d["island_frames"] == 3
    only = complete_only(base, y, cuts)
    np.testing.assert_array_equal(np.flatnonzero(only & ~base), range(12, 17))
    with pytest.raises(ValueError):
        joins(y, base, cuts)


def test_whole_gap_never_manufactures_a_new_retained_component():
    rng = np.random.default_rng(687)
    for _ in range(150):
        base = rng.random(120) < rng.uniform()
        y = base | (rng.random(120) < rng.uniform())
        cuts = rng.random(120) < 0.1
        whole = complete_only(base, y, cuts)
        assert not (base & ~whole).any() and not (whole & ~y).any()
        stats = joins(base, y, cuts)
        assert stats["gain"] == stats["outskirts"] + stats["join_frames"] + stats["partial_frames"]
        assert sum(not base[a:b].any() for a, b in ranges(y, cut_edges=cuts)) == stats["islands"]
        cleaned = joins(base, whole, cuts)
        assert cleaned["joined"] == stats["joined"]
        assert not (cleaned["partial"] or cleaned["outskirts"] or cleaned["islands"])


def test_active_support_point_is_stricter_than_same_side_landmark():
    t = trace(control_motion("static", 30))
    a, b = 50, 56
    u, v = a + 1, b - 1
    z = np.zeros_like(t.z)
    z[a, 2] = 0.03
    z[b - 1, 1] = 0.03
    fixed = replace(t, z=z)
    assert near_ends(fixed, a, b, u, v, 1, 2)
    points = np.zeros_like(z, bool)
    points[a - 1, 0] = True
    points[b, 1] = True
    assert not near_ends(fixed, a, b, u, v, 1, 2, boundary_points=points)
    points[b, 3] = True
    assert near_ends(fixed, a, b, u, v, 1, 2, boundary_points=points)


@pytest.mark.parametrize(
    "case", ["ballistic", "hover", "stairs", "jump_up", "alternating_lift", "rear_seat"]
)
def test_thresholds_change_only_force_and_keep_the_comparison_nested(case):
    m = control_motion(case, 30)
    t = trace(m)
    start = t.keep.copy()
    prev = start
    for key, y in threshold_masks(t):
        if key.startswith("threshold"):
            assert not (prev & ~y).any()
            prev = y
        assert not (y & ~start & ~t.schedule.gate).any()
    rows, _ = one(m, t)
    assert all(
        row["clips"]
        == rows[0]["clips"] - rows[0]["islands"] + rows[0]["joined"] + row["islands"] - row["joined"]
        for row in rows
    )
    np.testing.assert_array_equal(start, t.keep)
