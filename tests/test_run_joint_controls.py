import numpy as np
import pytest

from motionclean.kinematics import com_prior
from motionclean.run_exchange import runner
from motionclean.run_joint_controls import flight, level, simulation


def test_accelerating_swing_is_not_evidence_of_a_late_footstrike():
    rows = {r["profile"]: r for r in flight(("smooth", 30, 2, 1.2, 0.013, 0.12))}
    uniform = rows["uniform"]
    assert 10 < uniform["true_min_mm"] < 11
    assert uniform["true_peak_mg"] == pytest.approx(1, abs=1e-5)
    assert uniform["time_shift_new"] == 1
    assert uniform["time_grid_kept"] == uniform["CJH_kept"] == 0
    assert rows["gravity"]["CJH_full"] == 1


def test_noise_allowance_can_hide_equal_opposite_lateral_forces():
    rows = {r["profile"]: r for r in flight(("initial", 30, 2, 0.9, 0.045, 0.0))}
    softer = rows["cancel275"]
    assert softer["true_peak_mg"] == pytest.approx(0.275, abs=1e-5)
    assert softer["base_full"] == softer["J_full"] == 0
    assert softer["C_new"] == softer["CJH_new"] == 1
    assert softer["CJH_exposure"] == softer["special"] == 2
    assert rows["cancel29"]["CJH_full"] == 0


def test_matched_controls_change_only_the_declared_source_of_failure():
    m, a, b, *_ = runner(3, 1.5, 0.028)
    braked = runner(3, 1.5, 0.028, brake=4.5)[0]
    np.testing.assert_allclose(m.xyz[a - 1 : b + 1], braked.xyz[a - 1 : b + 1], atol=1e-11, rtol=0)
    assert np.max(np.abs(m.xyz - braked.xyz)) > 1e-3
    m, a, b, *_ = runner(5, 1.2, 0.013)
    swing = runner(5, 1.2, 0.013, interval=0.2)[0]
    np.testing.assert_allclose(
        com_prior(m)[a - 1 : b + 1], com_prior(swing)[a - 1 : b + 1], atol=1e-9, rtol=0
    )


def test_monte_carlo_is_paired_and_true_force_denominator_has_no_duplicate_draws():
    rows = list(simulation(draws=3))
    assert rows == list(simulation(draws=3))
    for r in rows:
        if r["sigma_mm"] == 0:
            assert r["raw"] == r["known_sigma"] and r["draws"] == 1
        else:
            assert r["draws"] == 3
        assert r["calibrated_and_net"] <= r["calibrated"] <= r["draws"]


def test_step_is_separate_from_contact_assignment():
    r = level(("step", 30, 1, "up", 40, 0.64))
    assert r["base_special"] > 0 and r["CJH_special"] == 0
    assert r["CJH_lost"] > 0 and not r["CJH_add"]
