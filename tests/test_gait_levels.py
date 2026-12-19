"""Footprint, force and support checks separate estimates from known controls."""

from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.gait_boundary import audit
from motionclean.gait_confirm import create, evaluate_control, trials
from motionclean.gait_controls import sequence
from motionclean.gait_levels import differences, fresh, relative


def model(levels, toe_scale=1.0):
    n = 10 * len(levels)
    t = SimpleNamespace(
        keep=np.ones(n, bool),
        cuts=np.zeros(n, bool),
        f=dict(plane=np.zeros(n), valid=np.ones(n, bool), quality=np.zeros(n, int), dt=1 / 30),
        z=np.full((n, 4), np.nan),
        speed=np.full((n, 4), 2.0),
    )
    vec = np.ones((n, 2)) * 0.08
    for i, z in enumerate(levels):
        k = i % 2
        sl = slice(10 * i, 10 * i + 5)
        t.speed[sl, k] = 0
        t.z[sl, k] = z * toe_scale
        vec[sl, k] = 0.08 + z * (1 - toe_scale)
    return t, vec


@pytest.mark.parametrize("height", [0.03, -0.04])
@pytest.mark.parametrize("profile", ["curb", "box", "stair"])
def test_surface_uses_same_side_or_return(height, profile):
    levels = {"curb": [0, height, 0], "box": [0, 0, height, height], "stair": [0, height, 2 * height]}
    t, x = model(levels[profile], 0.6)
    result = differences(t, x)
    assert result["confirmed"].any()
    assert not result["heel"].any()
    expected = result["confirmed"]
    t.f["plane"] += 0.15
    t.z -= 0.15
    np.testing.assert_array_equal(expected, differences(t, x)["confirmed"])
    assert not expected[:3].any() and not expected[-5:].any()


@pytest.mark.parametrize("barrier", ["cut", "missing", "rejected", "lost", "invalid"])
def test_level_does_not_take_confirmation_from_another_segment(barrier):
    t, x = model([0, 0.03, 0])
    if barrier == "cut":
        t.cuts[17] = True
    if barrier == "missing":
        x[20:, 0] = np.nan
    if barrier == "rejected":
        t.f["quality"][17] = 1
    if barrier == "lost":
        t.speed[20:, 0] = 1
    if barrier == "invalid":
        t.f["valid"][17] = False
    flags = differences(t, x)
    assert flags["dual"].any() and not flags["confirmed"].any()


@pytest.mark.parametrize("why", ["pivot", "tiny", "overlap"])
def test_foot_pivot_and_unconfirmed_pairs(why):
    t, x = model([0, 0.03, 0])
    if why == "pivot":
        x[10:15, 1] -= 0.03
    if why == "tiny":
        t.z[10:15, 1] = 0.02
    if why == "overlap":
        t.speed[:, 0] = 0
        t.z[:, 0] = 0
    assert not differences(t, x)["confirmed"].any()


def test_ankle_vectors_are_root_independent():
    c = sequence()
    x = relative(c.motion)
    drift = np.arange(len(x))[:, None]
    c.motion.xyz[:, :, 2] += drift
    np.testing.assert_allclose(relative(c.motion), x, atol=1e-10)


@pytest.mark.parametrize("i", [0, 1])
def test_original_low_platform_regressions(i):
    record = list(trials())[i]
    case = create(record)
    t, s, d = fresh(case.motion)
    assert np.array_equal(d.masks["original"], s.masks["base"])
    by = {
        r["arm"]: r
        for r in audit(t, case, slice(None), dict(base=d.masks["air"], landing=d.masks["landing"]))
    }
    assert by["base"]["cross_long"] >= 3
    assert by["base"]["mixed_clips"] > 0
    assert by["landing"]["mixed_clips"] == by["landing"]["cross"] == 0
    assert not (d.masks["landing"] & ~d.masks["air"]).any()


def test_hidden_low_platform_no_toe_penetration():
    c = create(list(trials())[1])
    assert np.ptp(c.level) == pytest.approx(0.036)
    for a, b, k, level in [(49, 56, 0, 0.0), (61, 66, 1, 0.036)]:
        assert np.ptp(c.heel[a:b, k, 0]) < 1e-8
        np.testing.assert_allclose(c.heel[a:b, k, 1], level, atol=1e-8)
        assert (c.toe[a:b, k, 1] >= level - 1e-9).all()


@pytest.mark.parametrize("mode", ["ballistic", "oblique_a", "oblique_b", "middle"])
def test_free_flight_contrast(mode):
    r = ("load", "gravity", 30, 12, 4, 0.0, 1.0, 0.09, 0, 3, 0.0, 0.0, mode, 42, "start")
    out = {row["arm"]: row for row in evaluate_control(r)["cases"]}
    assert out["landing"]["motion_clear"] == 3
    assert out["bounded"]["full"] == 1
    if mode == "ballistic":
        assert out["landing"]["core_long"] == 3
    else:
        assert out["base"]["full"] == 0
        assert out["air"]["core_kept"] == out["landing"]["core_kept"] == 0


def test_a_cut_splits_flight_from_the_supported_component_regardless_of_length():
    from motionclean.gait_transition import without_anchors

    t, x = model([0, 0.03, 0])
    t.contact = np.zeros(len(x), bool)
    t.contact[[0, 19]] = True
    t.cuts[20] = True
    y = np.ones_like(t.contact)
    y[1:4] = False
    assert np.array_equal(np.flatnonzero(without_anchors(t, y)), np.arange(20, 30))


def test_unobserved_low_platform_boundary_after_trim():
    from motionclean.gait_transition import decide

    c = sequence(
        "box",
        0.04,
        fps=30,
        repeats=2,
        stride=10,
        airtime=4,
        count=4,
        phase=0.14200547854577256,
        speed=0.8275683255642511,
        clearance=0.087,
        align_toes=True,
        pitch_fraction=0.3688908583725927,
        pitch_wave=0.01662024050234932,
        prevent_dip=True,
    )
    m = c.motion.select(slice(116, 230))
    t, s, d = fresh(m)
    decide(t, s, d, relative(m))
    assert d.masks["air"][2:4].all() and not t.contact[2:4].any()
    assert not d.masks["anchored"][2:4].any()
    assert np.array_equal(m.frames[:4], np.arange(116, 120))


def test_threshold_changes_only_local_footprint_vote():
    t, x = model([0, 0.021, 0.021])
    t.z[:, 0] *= 0.25
    t.z[:, 1] *= 0.25
    x[10:15, 1] += 0.013
    x[20:25, 0] += 0.013
    assert not differences(t, x)["confirmed"].any()
    assert not differences(t, x, limit=0.016)["confirmed"].any()
    assert differences(t, x, limit=0.016, toe_limit=0.002)["confirmed"].any()
    with pytest.raises(ValueError):
        differences(t, x, limit=0.016, toe_limit=np.nan)
