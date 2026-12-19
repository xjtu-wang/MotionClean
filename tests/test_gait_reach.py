from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.gait_reach import create, measure, spread, trials
from motionclean.gait_replay import suite
from motionclean.gait_rigid import axes, lower


def simple():
    m, zone, _ = create(("still", 30, 0, 0, 0.0, 0.0, 0, 5.0, 5.0, 0))
    z = m.xyz[:, [m.names.index(s + "Ankle_tip") for s in ("Left", "Right")], 2]
    t = SimpleNamespace(
        z=z,
        speed=np.zeros_like(z),
        low=z.min(1),
        side=np.full(len(z), 3),
        f=dict(
            valid=np.ones(len(z), bool), quality=np.zeros(len(z), int), dt=m.dt, plane=np.zeros(len(z))
        ),
        keep=np.ones(len(z), bool),
        cuts=np.zeros(len(z), bool),
    )
    obs = axes(m)
    direct = lower(t, obs, seconds=1.0)[0.4]
    return t, obs, direct, np.flatnonzero(zone)[len(np.flatnonzero(zone)) // 2]


def test_stationary_extension_needs_endpoints_and_bounds():
    t, obs, h, i = simple()
    assert h[i] == pytest.approx(0, abs=1e-10)
    assert spread(t, obs, h)[i] == pytest.approx(0.005)
    assert not np.shares_memory(h, spread(t, obs, h))
    obs.up[i] = [1, 0, 0]
    assert spread(t, obs, h)[i] == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize("key", ["quality", "cut", "hand", "plane", "missing", "speed"])
def test_no_propagation_across_contradiction(key):
    t, obs, h, i = simple()
    if key == "quality":
        t.f["quality"][i + 1] = 1
    if key == "cut":
        t.cuts[i + 1] = True
    if key == "hand":
        t.side[i + 1] = 4
    if key == "plane":
        t.f["plane"][i + 1 :] = 0.1
    if key == "missing":
        obs.up[i + 1] = np.nan
    if key == "speed":
        t.speed[i + 1] = 0.3
    assert spread(t, obs, h)[i] == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize("mm", [0, 2.95, 3, 5, 7, 8])
def test_same_foot_anchors_cross_two_steps(mm):
    spec = ("stance", 30, 8, 4, 3.1, 0.0, 1, mm, 0, 0)
    rows = {r["arm"]: r for r in measure(spec)["cases"]}
    assert tuple(rows) == suite("reach")[0]
    assert rows["bounded_foot"]["long"] == 5
    assert rows["propagate"]["long"] == (5 if mm <= 3 else 0)
    assert not rows["propagate"]["new"]


def test_static_positive_load_is_not_settled_by_slow_toes():
    rows = {r["arm"]: r for r in measure(("still", 30, 0, 0, 0.0, 0.0, 0, 5.0, 5.0, 0))["cases"]}
    assert 0 < rows["override40"]["long"] < rows["bounded_foot"]["long"]
    assert rows["propagate"]["above3_kept"] == 0
    assert len(list(trials())) == 300
