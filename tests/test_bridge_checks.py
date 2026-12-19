import numpy as np
import pytest

from motionclean.bridge_checks import controls, height_options, simulation
from motionclean.heel_bridge import propose


def test_bounds_are_separate_and_near_implies_an_upper_bound():
    k = 40
    rng = np.random.default_rng(20261219)
    for i in range(32):
        x = dict(
            toe=rng.random(k) < 0.2,
            screened=rng.random(k) < 0.6,
            heel=np.ones(k, bool),
            heel_dense=rng.random(k) < 0.95,
            anchor=rng.random((k, 2)) < 0.8,
            on=rng.random((k, 2)) < 0.9,
            offset=rng.uniform(-0.025, 0.026, (k, 2)),
            toe_offset=rng.uniform(-0.023, 0.14, (k, 2)),
            cuts=rng.random(k) < 0.03,
            hover=rng.random(k) < 0.1,
        )
        x.update(propose(x)[0])
        z = height_options(x)
        np.testing.assert_array_equal(z["drop_low_top"], x["bridge"])
        assert not (z["bridge"] & ~z["drop_heel_top"]).any()
        assert not (z["drop_heel_top"] & ~z["drop_both_tops"]).any()
        assert not (z["hover_instead"] & ~z["drop_both_tops"]).any()


def test_control_grid_is_unique():
    v = list(controls())
    assert len(v) == len(set(v)) and len(v) > 500


@pytest.mark.parametrize("height", [0, 24, 40, 60, 80])
def test_fixed_plane_rise_can_bypass_every_heel_hypothesis(height):
    r = simulation(("vertical", 30, 0.60, height))
    assert r["actual_mm"] == height
    assert r["demand_mg"] == pytest.approx(1)
    assert r["shift_indicator"] == int(height > 0)
    if height <= 40:
        assert not r["core_hover"] and r["plane_mm"] == pytest.approx(0)
        assert r["broad_toe"] == r["broad_bridge"] == r["broad_frames"]
    if height == 60:
        assert r["core_hover"] == r["core_toe"] == r["core_frames"] and r["plane_mm"] > 50
    if height == 80:
        assert not r["center_bridge"]


@pytest.mark.parametrize("h", [40, 80, 170])
def test_shallow_and_normal_stairs_remain_different(h):
    r = simulation(("stairs", 30, 1, True, h, 0.52))
    assert r["core_frames"] > 0 and not r["core_extra_bridge"]
    assert r["core_bridge"] == (r["core_frames"] if h == 40 else 0)


def test_dwell_is_an_inherited_conflict_not_a_recovery():
    r = simulation(("rock", 60, 0.12, 8, 24, "neutral", 0.35))
    assert r["core_toe"] == r["core_bridge"] == r["core_frames"] == 21
    assert r["plane_mm"] == pytest.approx(51.83462, abs=0.001)
    assert r["actual_mm"] == 24 and not r["core_extra_bridge"]


@pytest.mark.parametrize("case", ["squat", "ballistic", "jump_up", "rear_seat", "alternating_lift"])
def test_common_rise_is_not_every_motion_with_vertical_displacement(case):
    z = simulation(("case", 60, case))
    assert not z["core_rigid"]
