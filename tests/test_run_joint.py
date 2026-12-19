import numpy as np
import pytest

from motionclean.dynamics import G
from motionclean.run_confidence import SIGMA, precision, score, trajectory
from motionclean.run_exchange import runner
from motionclean.run_flight import trace
from motionclean.run_ik import exchange
from motionclean.run_joint import ARMS, plan
from motionclean.run_joint_report import details, structural
from motionclean.scene_controls import control_motion


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_full_noise_covariance_with_missing_and_nonadjacent_indices(fps):
    n = 8
    dt = 1 / fps
    subset = (0, 1, 2, 4, 6, 7)
    d = np.diff(np.eye(n + 2), n=2, axis=0)[list(subset)] / (dt * dt * G)
    cov = 0.14**2 * np.eye(len(subset)) + 3 * SIGMA**2 * d @ d.T
    inv = precision(subset, dt, SIGMA)
    np.testing.assert_allclose(cov @ inv, np.eye(len(subset)), atol=2e-12)
    x = np.random.default_rng(fps).normal(size=(9, len(subset), 3))
    np.testing.assert_allclose(
        score(x, dt, 0.0, subset), np.sqrt(np.sum(x**2, axis=(1, 2)) / len(subset)) / 0.14
    )
    with pytest.raises(ValueError):
        score(x[:, :0], dt, SIGMA)
    with pytest.raises(ValueError):
        score(x, dt, np.nan)


@pytest.mark.parametrize("kind", ["fast", "smooth"])
def test_accelerating_unloaded_foot_cannot_justify_support(kind):
    cfg = {"fast_rise": 0.015} if kind == "fast" else {"smooth_width": 0.12}
    for gravity in (0, 1):
        m, a, b, force, z = runner(2, 1.2, 0.013, arc=gravity, **cfg)
        assert z[a:b].min() > 0.010
        assert np.allclose(np.linalg.norm(force, axis=1), 1 - gravity, atol=2e-6)
        result = plan(m, trace(m), sweep=True)
        assert result.sweep["time_shift"][a:b].all()
        assert result.sweep["time_grid"][a:b].all() == bool(gravity)
        assert result.masks["CJH"][a:b].all() == bool(gravity)
        if not gravity:
            assert not result.masks["CJH"][a:b].any()


def test_frozen_parent_is_not_changed_by_the_joint_arm():
    m, air, _ = exchange(30, empty=2, height=0.015, sweep=0)
    t = trace(m)
    before = t.keep.copy()
    result = plan(m, t, sweep=True)
    np.testing.assert_array_equal(before, t.keep)
    assert not result.masks["base"][air].any()
    assert result.masks["J"][air].all()
    assert result.events[0]["first"] == "impulse"
    assert result.events[0]["fitted_rms_mm"] == pytest.approx(0, abs=1e-6)
    assert "CJH" in result.masks and set(result.masks) == set(ARMS)
    for key in ("C", "J", "CJ"):
        np.testing.assert_array_equal(result.masks[key + "H"], result.masks[key] & ~result.flags["all"])
    for key in ("base", "CJH"):
        gaps = list(details(t, result, key))
        assert (
            len(gaps) + 1 == structural(result.masks["base"], result.masks[key], t.cuts, m.dt)["clips"]
        )


@pytest.mark.parametrize(
    "n,speed,swing,brake,failure",
    [
        (2, 1.2, 0.17, 0, None),
        (2, 1.5, 0.17, 0, "flank"),
        (2, 1.5, 0.17, 4.5, None),
        (5, 1.2, 0.17, 0, "terrain"),
        (5, 1.2, 0.20, 0, None),
    ],
)
def test_short_flight_does_not_bypass_invalid_flanks_or_terrain(n, speed, swing, brake, failure):
    m, a, b, force, _ = runner(n, speed, 0.013, interval=swing, brake=brake)
    assert np.linalg.norm(force, axis=1).max() < 1e-6
    t = trace(m)
    result = plan(m, t)
    assert result.masks["base"][a:b].all() == (failure is None)
    if failure == "terrain":
        assert (t.f["terrain"][a:b] != 1).any()
    if failure == "flank":
        assert not result.events[0]["flanked"]
    if failure:
        assert all(not v[a:b].all() for v in result.masks.values())


def test_zero_support_and_missing_observations_do_not_manufacture_a_positive():
    x = np.zeros((5, 3))
    assert not trajectory(x, 1 / 30, np.zeros(3), SIGMA)["passed"]
    with pytest.raises(ValueError):
        trajectory(x + np.nan, 1 / 30, np.zeros(3), SIGMA)
    with pytest.raises(ValueError):
        trajectory(x, 1 / 30, np.zeros(2), SIGMA)
    m = control_motion("static", 30)
    t = trace(m)
    result = plan(m, t)
    assert all(np.array_equal(t.keep, v) for v in result.masks.values())


def test_addition_and_loss_counts_allow_a_split_and_a_merge_together():
    original = np.isin(np.arange(19), [0, 1, 3, 4, 8, 10, 11, 12, 13, 14])
    new = np.isin(np.arange(19), [0, 1, 2, 3, 4, 10, 11, 13, 14, 17, 18])
    record = structural(original, new, np.zeros(19, bool), 1 / 30)
    assert record["gain"] == 3 and record["loss"] == 2
    assert (
        record["merges"]
        == record["joined"]
        == record["splits"]
        == record["vanished"]
        == record["islands"]
        == 1
    )
