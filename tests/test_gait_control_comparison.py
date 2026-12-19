import numpy as np
import pytest

from motionclean.dynamics import G
from scripts.check_gait_ambiguity import inspect_control, jobs, segment, whole_motion


def test_affine_fit_is_translation_invariant_and_matches_three_point_lower_bound():
    time = np.arange(3) / 60
    observed = np.array([0.3, -0.5, 1.7]) + time[:, None] * np.array([0.6, 1.2, 0.1])
    observed[:, 2] -= 0.5 * G * time**2
    observed[1, 0] += 0.004
    assert segment(observed, 1 / 60) == pytest.approx(0.002)
    assert segment(observed + [3.1, -1, 0], 1 / 60) == pytest.approx(0.002)
    with pytest.raises(ValueError):
        segment(observed, 0)


def test_independent_full_translation_estimate_retains_light_load_within_budget():
    _, job, _ = next(
        r
        for r in jobs()
        if r[2] == "perturbed" and int(r[0]["incomplete_full"]) and not int(r[0]["original_full"])
    )
    record = whole_motion(job)
    assert record["gravity"]["upper_mm"] < 1e-6
    assert 1 < record["modified"]["lower_mm"] <= record["modified"]["upper_mm"] < 3
    assert record["stall"]["lower_mm"] > 20


def test_low_flight_is_lost_when_unknown_is_treated_as_a_veto():
    row = next(r for r in jobs() if r[2] == "low" and r[1][-1]["low_gap"] == 0.003)
    _, data, _ = inspect_control(row)
    for example in data.values():
        assert example["complete"] <= example["exposed"] <= example["cases"]
        assert example["complete_long"] <= example["exposed_long"] <= example["exposed"]
    assert data["cycle_all"]["complete_long"] == 1
    assert data["symmetric_cycle_all"]["complete_long"] == 0


def test_event_already_kept_can_become_new_long_exposure():
    from scripts.check_gait_obstacles import compare

    base = np.array([1, 0, 1, 0], bool)
    final = np.array([1, 1, 0, 1], bool)
    region = np.array([1, 1, 1, 0], bool)
    old_long = np.array([0, 0, 1, 0], bool)
    counts = compare(region, final, final, base, old_long)
    assert counts == dict(frames=3, base=2, kept=2, gain=1, loss=1, long=2, new_long=2, fresh=1)
