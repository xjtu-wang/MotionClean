"""Stationary-foot derivatives are local to observed stops, never to source gaps."""

import numpy as np
import pytest

from motionclean.gait_stance import ARMS, create, measure, planted, summarize, trials, wall_minimum


def test_local_velocity_respects_duration_and_type():
    t = np.arange(9) / 30
    x = np.zeros((9, 2, 3))
    x[:, :, 0] = np.array([0.6, 0.4, 0.0, 0.001, 0.002, 0.003, 0.4, 0.4, 0.4])[:, None]
    v = np.full_like(x, 5.0)
    out = planted(x, t, ["foot", "hand"], v)
    np.testing.assert_allclose(out[2:6, 0, 0], 0.03)
    assert not out[2:6, 0, 1:].any()
    np.testing.assert_array_equal(out[:, 1], v[:, 1])
    assert (out[:2] == 5).all() and (out[6:] == 5).all() and (v == 5).all()
    x[2:6, 0, 2] = [0, 0.003, 0.006, 0.009]
    np.testing.assert_array_equal(planted(x, t, ["foot", "hand"], v), v)
    x[3, 0] = np.nan
    np.testing.assert_array_equal(planted(x, t, ["foot", "hand"], v), v)
    with pytest.raises(ValueError, match="monotone"):
        planted(x, t[::-1], ["foot", "hand"], v)


def test_cut_prevents_joining_stops():
    t = np.arange(4) / 30
    x = np.zeros((4, 1, 3))
    v = np.ones_like(x)
    assert not planted(x, t, ["foot"], v).any()
    for sl in [slice(0, 2), slice(2, 4)]:
        np.testing.assert_array_equal(planted(x[sl], t[sl], ["foot"], v[sl]), v[sl])


@pytest.mark.parametrize("phase,reference,after", [(0.0, 176, 176), (0.37, 0, 171), (0.72, 0, 0)])
def test_sampling_phase_control(phase, reference, after):
    rows = measure((30, 8, 4, 3.1, phase, True, "gravity", 0))["cases"]
    assert tuple(r["arm"] for r in rows) == ARMS
    base, fixed, refit, limited = rows
    assert (base["long"], refit["long"]) == (reference, after)
    assert fixed["unknown"] == base["unknown"]
    expected = refit if base["unknown"] == base["samples"] else base
    assert limited == dict(expected, arm="blind_only")


@pytest.mark.parametrize("kind,mm", [("box", -180), ("box", 120), ("stair", -120), ("stair", 180)])
def test_known_support_and_risers(kind, mm):
    spec = (30, 8, 4, 2.1, 0.37, True, kind, mm)
    c, free, target, lift = create(spec)
    assert target.any() and (free[target]).all()
    assert wall_minimum(8, 4, 2.1, lift, True, kind, mm / 1000) >= -1e-8
    assert not any(r["accepted"] for r in measure(spec)["cases"])


def test_unique_complete_design():
    assert len(set(trials())) == len(list(trials())) == 300
    with pytest.raises(ValueError, match="missing"):
        summarize([])
