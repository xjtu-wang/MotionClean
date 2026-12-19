import numpy as np
import pytest

from motionclean.bridge_calibration import local_fit, nearby
from motionclean.bridge_stress import evaluate, measure, minimum, waveform
from motionclean.foot_controls import heel_rock


def test_centered_shift_is_local_and_preserves_zero_boundaries():
    clearance = np.linspace(-0.01, 0.01, 31)
    y = waveform(31, clearance, [5, 25], 12)
    assert np.allclose((y + clearance)[[5, 25]], 0.012)
    assert not y[10:21].any() and y[0] == y[30] == 0
    with pytest.raises(ValueError):
        waveform(31, clearance, [5, 15], 12)
    with pytest.raises(ValueError):
        waveform(31, clearance, [4], 12)
    with pytest.raises(ValueError):
        waveform(31, clearance, [8], 10)


def test_nearby_needs_observed_same_side_support_without_touching_strict_parent():
    m, _, _ = heel_rock(30, 0.12, 8, 0.018, tilted=True)
    f, x, h = evaluate(m)
    assert x["bridge"][90] and not x["local400"][90]
    assert not (x["screened"] & ~x["local400"]).any()
    local, details = nearby(m, f, x)
    row = next(v for v in details if v["horizon_ms"] == 400 and v["start"] == 90)
    assert row["samples"] == 20 and row["min_mm"] == pytest.approx(18)
    np.testing.assert_array_equal(local[0.4], x["local400"])
    val = measure(f, x, h, x, 90, 90, 91, -1, 0.0)
    assert val["extra_bridge"] and not val["extra_local400"] and val["quality_pass"]


def test_close_calibration_bias_still_defeats_second_fit():
    m, _, truth = heel_rock(30, 0.12, 8, 0.015, tilted=True, tilt_start=0.10, tilt_width=0.28)
    f, x, _ = evaluate(m)
    assert x["local400"][90] and x["limit4"][90]
    assert not x["screened"][90] and truth[90] == pytest.approx(0.015)
    _, details = nearby(m, f, x)
    row = next(v for v in details if v["horizon_ms"] == 400 and v["start"] == 90)
    assert row["min_mm"] == pytest.approx(9.6812, abs=0.001)
    assert minimum(x)[90] < 0.010


def test_local_fit_no_observation_or_collinear_toe_is_not_support():
    r = np.broadcast_to(np.eye(3), (6, 3, 3))
    p = np.tile([0.0, 0.0, 0.08], (6, 1))
    z = np.zeros(6)
    assert local_fit(p, p, r, z, [0, 1, 2], 3, 5) is None
    assert local_fit(p, p + [0, 0.16, -0.08], r, z, [1, 2], 3, 5) is None
    d = local_fit(p, p + [0, 0.16, -0.08], r, z, [0, 1, 2], 3, 5)
    np.testing.assert_allclose(d, 0, atol=1e-12)


def test_same_pose_and_absent_support_survives_all_nine_moment_models():
    from motionclean.heel_bridge import CONFIG
    from motionclean.segment_model import PRIOR_NAMES
    from motionclean.wrench_ablation import run_arms

    m, _, height = heel_rock(30, 0.12, 8, 0.015, tilted=True, tilt_start=0.10, tilt_width=0.28)
    ref, _, _ = heel_rock(30, 0.12, 8, 0.015)
    np.testing.assert_array_equal(m.xyz[87:94], ref.xyz[87:94])
    f, x, h = evaluate(m)
    trial = run_arms(m, f, CONFIG, sweep=False)
    j = 90
    assert height[j] > 0.01 and not (h[j] or x["screened"][j]) and x["local400"][j]
    assert len(PRIOR_NAMES) == 9 and all(
        trial.masks[name, "heel", "dense", "wrench"][j] for name in PRIOR_NAMES
    )
    assert trial.masks["reference", "heel", "dense", "wrench_cop20"][j]
    assert trial.signals["heel_cop_m"][j] == pytest.approx(0.001878, abs=1e-6)
    assert not trial.signals["heel_cop_consensus"][j]
