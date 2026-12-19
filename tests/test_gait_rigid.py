"""Translation, tilt and missing evidence in a rigid-foot bound."""

from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.gait_replay import suite
from motionclean.gait_rigid import lower, measure


def trial():
    n = 10
    t = SimpleNamespace(
        f={"dt": 1 / 30, "plane": np.zeros(n), "valid": np.ones(n, bool), "quality": np.zeros(n, int)},
        z=np.zeros((n, 4)),
        cuts=np.zeros(n, bool),
        side=np.zeros(n, int),
    )
    t.side[0] = 3
    obs = SimpleNamespace(offset=np.zeros((n, 2)), up=np.tile([0.0, 0.0, 1.0], (n, 2, 1)))
    t.z[1:, :2] = 0.03
    return t, obs


def test_offset_unidentifiable_but_motion_is_visible():
    t, o = trial()
    want = lower(t, o)[0.28]
    np.testing.assert_allclose(want, t.z[:, 0])
    o.offset += np.array([0.02, -0.03])
    np.testing.assert_allclose(lower(t, o)[0.28], want)
    o.up[2, 0] = [0.4, 0.0, np.sqrt(0.84)]
    assert lower(t, o)[0.4][2] < lower(t, o)[0.28][2] < 0


@pytest.mark.parametrize("problem", ("cut", "quality", "plane", "foot", "disappear", "outside"))
def test_no_cross_gap_seating(problem):
    t, o = trial()
    if problem == "quality":
        t.f["quality"][5] = 1
    if problem == "plane":
        t.f["plane"][5:] = 0.1
    if problem == "cut":
        t.cuts[5] = True
    if problem == "foot":
        o.up[5, 1] = np.nan
    if problem == "outside":
        t.f["dt"] = 0.1
    if problem == "disappear":
        t.side[0] = 1
    assert not np.isfinite(lower(t, o)[0.28][-1])


@pytest.mark.parametrize("profile", ("crest", "slope", "valley"))
def test_modest_load_at_variable_heights(profile):
    for pattern in ("gravity", "middle", "small", "hover"):
        rows = measure((30, 0.0, 9, 0.8, profile, pattern))["cases"]
        arm = {r["arm"]: r for r in rows}
        if pattern in ("middle", "small"):
            assert arm["joint_strict"]["full_long"]
        assert arm["paired"]["kept"] == (3 if pattern == "gravity" else 0)
        assert arm["radius28"]["kept"] == (3 if pattern == "gravity" else 0)


def test_included_models():
    for tag in ("model", "rigid"):
        arms, details, gaps, shown = suite(tag)
        assert set(gaps) <= set(arms) <= set(details) and shown in arms


@pytest.mark.parametrize("profile", ("level5", "level9"))
def test_force_peak_without_assigned_central_support(profile):
    groups = [measure((30, 0.0, 9, 0.8, profile, k))["cases"] for k in ("small", "gravity")]
    for i, rows in enumerate(groups):
        arms = {r["arm"]: r for r in rows}
        assert arms["joint_strict"]["full"]
        assert arms["bounded_foot"]["kept"] == i * 3
