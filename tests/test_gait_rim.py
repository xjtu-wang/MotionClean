"""Counterfactuals for contact pose and force during supported running."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motionclean.dynamics import G
from motionclean.gait_confirm import evaluate_control, trials
from motionclean.gait_rim import axes, tilt, unloaded
from motionclean.gait_tilt import fixed, measure, pairs, roll_delta, stable


def sample(fps=30, n=19):
    return SimpleNamespace(
        keep=np.ones(n, bool),
        cuts=np.zeros(n, bool),
        f=dict(valid=np.ones(n, bool), quality=np.zeros(n, np.int8), dt=1 / fps, plane=np.zeros(n)),
        z=np.zeros((n, 4)),
        low_min=np.full(n, 0.025),
        contact=np.zeros(n, bool),
        speed=np.zeros((n, 2)),
    )


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_fixed_time_one_sided_envelope(hz):
    t = sample(hz)
    u = np.arange(len(t.keep)) / hz
    tracks = np.zeros((6, len(u), 3))
    tracks[:, :, 2] = 1 + u - 0.5 * G * u**2
    step = hz // 30
    q = unloaded(t, tracks)
    assert not np.isfinite(q[:step]).any() and not np.isfinite(q[-step:]).any()
    np.testing.assert_allclose(q[step:-step], 0, atol=1e-12)
    tracks[:, :, 0] = 0.5 * np.linspace(0.5, 0.25, 6)[:, None] * G * u**2
    np.testing.assert_allclose(unloaded(t, tracks)[step:-step], 0.25, atol=1e-12)
    tracks[4, :, 0] *= -1
    np.testing.assert_allclose(unloaded(t, tracks)[step:-step], 0, atol=1e-12)


def test_no_stencil_through_unknown_contact_cut_quality_or_missing_landmark():
    t = sample()
    tracks = np.zeros((6, 19, 3))
    t.cuts[3] = True
    t.contact[5] = True
    t.z[8, 2] = np.nan
    t.f["quality"][11] = 1
    tracks[1, 14, 0] = np.nan
    q = unloaded(t, tracks)
    assert list(np.flatnonzero(np.isfinite(q))) == [1, 16, 17]
    np.testing.assert_allclose(q[[1, 16, 17]], 1.0)
    with pytest.raises(ValueError):
        unloaded(t, tracks[:5])


def test_rigid_coordinate_invariance_of_relative_roll():
    a = np.radians(25)
    first = (np.array([0, 0, 1.0]), np.array([0, 0.16, -0.08]))
    second = (np.array([np.sin(a), 0, np.cos(a)]), first[1])
    # The downward tilt of the toe vector makes this a projected angle.
    assert 24.8 < abs(roll_delta(first, second)) < 25
    forward = np.array([0.0, 0.16, 0.0])
    assert abs(roll_delta((first[0], forward), (second[0], forward))) == pytest.approx(25)
    assert roll_delta(second, first) == pytest.approx(-roll_delta(first, second))
    m = Rotation.from_rotvec([1.0, -0.8, 2.0]).as_matrix()
    assert roll_delta(tuple(m @ x for x in first), tuple(m @ x for x in second)) == pytest.approx(
        roll_delta(first, second)
    )
    assert np.isnan(roll_delta(first, (-first[0], second[1])))


@pytest.mark.parametrize("out", [False, True])
@pytest.mark.parametrize("count", [1, 3])
def test_rolling_on_low_ground_can_hide_both_level_changes(out, count):
    spec = (30, 66, 23, count, 0.36, out, 4)
    results = {v["arm"]: v for v in measure(spec)["cases"]}
    assert results["original"]["moving_long"] == 8
    if out:
        assert results["rim16"]["moving_long"] == 8
    for key in ("roll10", "relative", "known_change"):
        assert results[key]["moving_kept"] == 0
    assert results["known"]["long"] <= results["known_change"]["long"]


def test_missing_pose_stays_unknown_and_stable_portions_respect_cuts():
    c, _ = fixed((30, 66, 23, 3, 0.36, True, 0))
    obs = axes(c.motion)
    t = sample(n=len(c.motion.frames))
    assert np.isfinite(tilt(t, obs)).all()
    t.cuts[2] = True
    t.cuts[7] = True
    t.f["quality"][6] = 1
    t.z[10:16, 1] = np.nan
    assert np.isnan(tilt(t, obs)[:2]).all()
    for visit in stable(t, obs):
        a, b = visit.a, visit.b
        assert not t.cuts[a + 1 : b].any()
        assert t.f["quality"][a:b].sum() == 0
        assert np.isfinite(t.z[a:b, visit.foot]).all()
    assert not pairs(t, obs, [])


def test_weak_load_and_matched_free_fall():
    rows = {}
    for mode in ("small", "ballistic"):
        spec = next(x for x in trials() if x[12] == mode)
        rows[mode] = {v["arm"]: v["core_kept"] for v in evaluate_control(spec, edge="rim")["cases"]}
    assert rows["small"]["air"] == 3 and rows["small"]["rim_guard"] == 0
    assert rows["ballistic"]["rim_guard"] == 3


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_no_corner_crosses_the_step_and_pivot_is_fixed(hz):
    from motionclean.gait_pivot import create

    for kind in ("up", "down", "flat_in", "flat_out", "flat"):
        c, n, rise = create((hz, 0, kind))
        assert n == 1
        assert (rise == 0) == kind.startswith("flat")
        assert c.motion.dt == pytest.approx(1 / hz)


def test_visits_split_by_swinging_toe():
    from motionclean.gait_pivot import measure

    rows = {r["arm"]: r for r in measure((30, 0, "up"))["cases"]}
    assert rows["uncalibrated"]["moving_kept"] == 7
    for key in ("collapsed", "wider28", "wider32", "moving", "moving_strict"):
        assert rows[key]["moving_kept"] == 0


def test_same_side_dedup_requires_intact_slow_interval():
    from motionclean.gait_levels import Landing
    from motionclean.gait_pivot import one_per_contact

    t = sample()
    x = Landing(2, 5, 0, 0, 0.08, 0, True)
    y = Landing(6, 10, 0, 0, 0.08, 0, True)
    assert one_per_contact(t, [x, y]) == [y]
    t.cuts[6] = True
    assert one_per_contact(t, [x, y]) == [x, y]
    t.cuts[6] = False
    t.f["quality"][5] = 1
    assert one_per_contact(t, [x, y]) == [x, y]
    t.f["quality"][5] = 0
    t.speed[5, 0] = 0.51
    assert one_per_contact(t, [x, y]) == [x, y]
