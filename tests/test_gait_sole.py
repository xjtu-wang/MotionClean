"""Check support at the rim and the effect of a known width."""

import numpy as np
import pytest

from motionclean.gait_controls import sequence
from motionclean.gait_dynamics import required
from motionclean.gait_sole import corners, measure, run_roll
from motionclean.kinematics import com_prior


@pytest.mark.parametrize("width", (0.045, 0.055, 0.065))
@pytest.mark.parametrize("angle", (0, 16, 28))
def test_support_is_on_edge(width, angle):
    c = run_roll(half=width, degrees=angle)
    xyz = corners(c.motion, width)
    support = (c.step == 6) & (c.phase < 1e-6)
    p = xyz[support, 0, :, :]
    assert np.ptp(p, axis=0).max() < 1e-7
    np.testing.assert_allclose(p[:, :, 2].min(1), 0, atol=2e-9)
    np.testing.assert_allclose(c.toe[support, 0, 1], width * np.sin(np.deg2rad(angle)), atol=2e-9)
    m = com_prior(c.motion)
    q = required(m, c.motion.dt)
    assert np.abs(q[c.air[1:-1], 1:]).max() < 1e-7


def test_normal_and_rolled_are_paired():
    args = dict(fps=30, stride=12, airtime=4, clearance=0.087, speed=0.97, phase=0.36)
    base = sequence(**args)
    np.testing.assert_allclose(base.motion.xyz, run_roll(degrees=0, phase=0.36).motion.xyz, atol=2e-10)
    c = run_roll(degrees=16, phase=0.36)
    np.testing.assert_allclose(c.target, base.target)
    out = {r["arm"]: r for r in measure((30, 55, 16, 3, 0.36, 0))["cases"]}
    assert out["pair12"]["loss"] > 0
    assert out["pair16"]["loss"] == 0 and out["known"]["loss"] == 0


def test_width_is_a_separate_observation():
    c = run_roll(half=0.065, degrees=30)
    for half, height in ((0.065, 0.0), (0.035, 0.015)):
        p = corners(c.motion, half)
        support = (c.step == 6) & (c.phase < 1e-6)
        np.testing.assert_allclose(p[support, 0, :, 2].min(1), height, atol=2e-9)
    with pytest.raises(ValueError):
        corners(c.motion, np.nan)


@pytest.mark.parametrize("rise", (-0.04, 0.021))
def test_stepped_rim_is_at_the_recorded_support(rise):
    c = run_roll(first=5, rise=rise, degrees=20)
    raise_at = np.flatnonzero(c.support)
    points = corners(c.motion, 0.055)
    low = points[raise_at, c.step[raise_at] % 2, :, 2].min(axis=1)
    np.testing.assert_allclose(low, rise, atol=2e-9)
