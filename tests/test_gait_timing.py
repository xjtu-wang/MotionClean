"""Exact trigonometry-free checks on load timing, identifiability and interval moments."""

import numpy as np
import pytest

from motionclean.dynamics import G
from motionclean.gait_clock import clocks, motion, position
from motionclean.gait_timing import (
    brackets,
    double_integral,
    necessary,
    phase_windows,
    possible,
    witness,
)


def test_incompatible_consecutive_moments():
    w = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    assert possible([2.0, 2.0], w)
    assert not possible([2.0, 1.0], w)
    assert not possible([-0.1, 0], w)
    assert possible([1.5, 0.5], w)
    assert not possible([1.5, 0.49], w)
    assert possible([0.5, 1.5], w)
    assert not possible([0.49, 1.5], w)


def test_random_profiles_bounded_load():
    rng = np.random.default_rng(1319)
    x = np.sort(rng.random((40, 20, 2)), axis=-1)
    a, b = x.transpose(2, 0, 1)
    force = rng.uniform(0.0, 4.0, a.shape)
    right = 0.5 * force * (b**2 - a**2)
    left = force * (b - a) - right
    q = right[:, :-1] + left[:, 1:]
    assert possible(q, x).all()
    assert not necessary(q, x, 1 / 30).any()
    assert possible(q[:, ::-1], 1 - x[:, ::-1, ::-1]).all()


@pytest.mark.parametrize("bad", [[0.0, 1.01], [0.6, 0.2], [np.nan, 0.4]])
def test_missing_or_invalid_not_zero_force(bad):
    with pytest.raises(ValueError):
        possible([0], np.array([bad, bad]))


def test_exact_two_distinct_load_histories():
    dt = 1 / 30
    x = np.arange(8)
    p = 0.84
    y = position(x - p - 0.15, 8, 4, dt, False)
    v = witness(y, dt, 4, p)
    assert v.force.max() == pytest.approx(3.297039695)
    assert max(abs(v.error)) < 1e-10
    simulated = double_integral(v.knots, v.force, x, 8, dt)
    assert np.ptp(simulated - y) < 1e-10
    # In this particular pair the continuous delayed load is still
    # present for 5 ms beyond takeoff. No sampled height sees the delay.
    seq, phase, H, S, _, mis = motion((30, p, 0.15, "uniform"))
    assert not mis.any()
    np.testing.assert_allclose(seq.target[:8, 1] - 0.795, y, atol=1e-9)
    assert phase == p and (H, S) == (8, 4)


@pytest.mark.parametrize("offset", [0.0, 0.15, 0.25, 0.4])
def test_continuous_upper_and_relaxed_lower(offset):
    dt = 1 / 30
    p = 0.84
    z = position(np.arange(8) - p - offset, 8, 4, dt, False)
    q = 1 + np.diff(np.tile(z, 5), n=2) / (G * dt**2)
    w = phase_windows(len(q) + 1, 8, 4, p)
    assert bool(possible(q, w)) == (offset <= 0.15)
    lower = necessary(q, w, dt)
    upper = max(abs(witness(z, dt, 4, p, subdivisions=48).error))
    assert lower <= upper + 1e-9
    if offset >= 0.25:
        assert 0 < lower < 0.0005 and upper < 0.0005


def test_push_off_contributes_to_airborne_samples():
    p = 0.88
    t = np.arange(32)
    z = position(t - p, 8, 4, 1 / 30, True)
    q = np.diff(z, n=2) * 900 / G + 1
    assert q[4] == pytest.approx(1.422528, abs=0.0001)
    assert possible(q, phase_windows(31, 8, 4, p))


def test_grid_containment_and_force_cap():
    active = np.array([[True, True, False, False, True]], bool)
    assert np.array_equal(brackets(active, 0.5), [[[0, 1], [0, 0.5], [0, 0], [0.5, 1]]])
    q = np.ones((1, 6, 3))
    demand = clocks(active, np.zeros_like(active, float), q, 1 / 30)
    assert demand["point"].min() > 0 and demand["half"].min() > 0
    assert not demand["unrestricted"].any()
