"""Common speed denominator and no crossing of cuts, errors and height changes."""

import numpy as np
import pytest

from motionclean.gait_clearance import measure
from motionclean.gait_replay import suite
from motionclean.gait_speed import speed, statistics


@pytest.mark.parametrize("mode", [False, True])
def test_broken_track_does_not_transfer_across_gap(mode):
    length = 52
    dt = 0.033333
    xy = np.column_stack([np.arange(length) * dt * 2.1, np.zeros(length)])
    cut = np.zeros(length, bool)
    cut[5] = cut[6] = cut[27] = True
    valid = np.ones(length, bool)
    valid[21] = False
    xy[5:] += 10
    xy[6:] += 20
    xy[15] = np.nan
    xy[22:] -= 40
    xy[27:] += 50
    v = speed(xy, valid, cut, dt, path=mode)
    np.testing.assert_equal(np.flatnonzero(np.isnan(v)), [5, 15, 21])
    np.testing.assert_allclose(v[np.isfinite(v)], 2.1)
    with pytest.raises(ValueError):
        speed(xy, valid, cut, -0.1)


def test_only_continuous_high_speed_counts_in_sustained():
    n = 200
    keep = np.ones(n, bool)
    band = keep.copy()
    band[60:69] = False
    band[130:140] = False
    old = keep.copy()
    old[90] = False
    cut = np.zeros(n, bool)
    out = statistics(keep, band, cut, 0.033333, old)
    assert (out["segments"], out["in_long"], out["continuous"], out["continuous_clips"]) == (
        3,
        181,
        61,
        1,
    )
    assert out["added"] == 61 and out["from_short"] == 60 and out["new_samples"] == 1
    cut[110] = True
    assert not statistics(keep, band, cut, 0.033333, old)["continuous"]


def test_turning_motion_and_straight_displacement():
    x = np.abs(np.arange(31) - 15) * 0.1
    points = np.column_stack([x, np.zeros_like(x)])
    ok = np.ones(31, bool)
    v = speed(points, ok, ~ok, 0.05)
    path = speed(points, ok, ~ok, 0.05, path=True)
    assert v[15] == 0
    np.testing.assert_allclose(path, 2.0)
    assert np.all(v <= path + 1e-8)


@pytest.mark.parametrize("gap", [21.0, 25.0, 29.999, 30.001, 42.0])
def test_clearance_switch_has_both_positive_and_negative_controls(gap):
    for pattern in ("gravity", "small", "middle", "hover"):
        rows = measure((30, 0.0, 12, 1.0, gap, pattern))["cases"]
        arm = {row["arm"]: row for row in rows}
        assert arm["clearance"]["kept"] == (3 if pattern == "gravity" else 0)
        if pattern in ("small", "middle"):
            assert arm["moving"]["kept"] == (3 if gap < 30 else 0)
        assert arm["clearance"]["kept"] <= arm["moving"]["kept"]


def test_stream_suite_names_are_closed():
    for tag in (True, False, "level", "edge", "air", "rim", "tilt", "pivot", "clearance", "joint"):
        methods, detail, gaps, shown = suite(tag)
        assert set(gaps) <= set(methods) <= set(detail)
        assert shown in methods
    with pytest.raises(ValueError):
        suite("missing")


def test_joint_evidence_requires_both_heights_throughout_stencil():
    from types import SimpleNamespace

    from motionclean.gait_clearance import mark

    n = 7
    t = SimpleNamespace(
        keep=np.ones(n, bool),
        contact=np.zeros(n, bool),
        low=np.array([0.02, 0.02, 0.009, 0.03, 0.02, 0.02, 0.02]),
        low_min=np.full(n, 0.005),
        z=np.zeros((n, 4)),
        cuts=np.zeros(n, bool),
        f={"quality": np.zeros(n), "valid": np.ones(n, bool), "dt": 1 / 30},
    )
    tracks = np.zeros((6, n, 3))
    assert mark(t, tracks).all()
    np.testing.assert_array_equal(mark(t, tracks, nominal_floor=0.01), np.arange(n) >= 3)
    t.low_min[5] = 0.001
    assert not mark(t, tracks, nominal_floor=0.01).any()
    assert not t.contact.any()
    assert np.isfinite(t.low_min).all()


@pytest.mark.parametrize("h", [21.0, 25.0, 29.999, 30.001])
def test_plateau_or_ensemble(h):
    for pattern in ("gravity", "small", "middle", "hover"):
        decisions = {r["arm"]: r for r in measure((30, 0.0, 11, 1.0, h, pattern), joint=True)["cases"]}
        for k in ("joint", "joint_strict"):
            assert decisions[k]["kept"] == (3 if pattern == "gravity" else 0)
        if pattern == "middle":
            assert bool(decisions["both3"]["kept"]) == (h < 23.0)
