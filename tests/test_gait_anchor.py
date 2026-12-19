"""Matched sole hypotheses, complete flanks, partial observations and pose invariants."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motionclean.gait_anchor import brackets, pose, pressure_limit, static_check
from motionclean.gait_incline import ARMS, create, measure, score, still
from motionclean.gait_replay import suite
from motionclean.gait_rigid import axes
from motionclean.kinematics import com_prior


def block():
    n = 12
    t = SimpleNamespace(
        keep=np.ones(n, bool),
        f=dict(plane=np.zeros(n), dt=0.04, quality=np.zeros(n), valid=np.ones(n, bool)),
        z=np.zeros((n, 4)),
        speed=np.zeros((n, 4)),
        cuts=np.zeros(n, bool),
        side=np.zeros(n, int),
    )
    t.side[[1, 9]] = 3
    t.z[3:8] = 0.007
    return t, np.broadcast_to([0.0, 0.0, 1.0], (n, 2, 3)).copy()


@pytest.mark.parametrize(
    "reason", ["cut", "gap", "bad", "height", "hand", "fast", "outside", "nan", "rotation", "side"]
)
def test_every_ankle_needs_both_witnesses(reason):
    t, up = block()
    both, one = brackets(t, up)
    assert both[0.06][5] == pytest.approx(0.007)
    assert one[0.06][5] == pytest.approx(0.007)
    if reason == "cut":
        t.cuts[2] = True
    if reason == "gap":
        t.f["valid"][4] = False
    if reason == "bad":
        t.f["quality"][4] = 1
    if reason == "height":
        t.f["plane"][:4] = 1
    if reason == "hand":
        t.side[4] = 4
    if reason == "fast":
        t.speed[1, 1] = 0.24
    if reason == "outside":
        t.z[1, 3] = 0.0031
    if reason == "nan":
        t.z[4, 2] = np.nan
    if reason == "rotation":
        up[1, 1] = np.inf
    if reason == "side":
        t.side[1] = 2
    both, one = brackets(t, up)
    assert np.isnan(both[0.06][5])
    assert one[0.06][5] == pytest.approx(0.007)


def test_static_limit_contains_true_rigid_support():
    rng = np.random.default_rng(25)
    for _ in range(60):
        # Initially load two known horizontal points. Choose a new orientation
        # and put both of those same rigid points exactly on the next floor.
        rot = Rotation.random(4, random_state=rng).as_matrix().reshape(2, 2, 3, 3)
        contact = np.column_stack([rng.normal(0, 0.4, (2, 2)), np.zeros(2)])
        off = rng.normal(size=(2, 3))
        off *= rng.uniform(0.03, 0.4, (2, 1)) / np.linalg.norm(off, axis=1, keepdims=True)
        ankle = contact - np.einsum("ijlk,jk->ijl", rot, off)
        center = ((contact[0] + contact[1]) * 0.5)[:2]
        centers = np.tile(center, (2, 6, 1))
        assert pressure_limit(0, 1, ankle, rot, centers, margin=0.0) >= -1.0e-10


def test_both_static_postures_have_identical_feet_and_different_support():
    up, _ = still(30, 5, 20, 50)
    down, zone = still(30, 5, 20, 50, True)
    for side in ("Left", "Right"):
        for part in ("Ankle", "Ankle_tip"):
            k = up.names.index(side + part)
            np.testing.assert_allclose(up.xyz[:, k], down.xyz[:, k], atol=1e-9)
    for m, conflict in [(up, True), (down, False)]:
        t, d = score(m)
        assert d.masks["settled"][zone].all()
        assert not d.masks["quiet"][zone].any()
        assert d.masks["balance"][zone].all() != conflict
        assert d.masks["bracketed_low"][zone].all() != conflict
        assert not (d.masks["bracketed_low"] & ~d.masks["settled"]).any()
        k = np.flatnonzero(zone)[0]
        t.cuts[k] = True
        assert not static_check(t, d.scores["tracks"], pose(m))[:, zone].any()


@pytest.mark.parametrize("pitch", [-20, 20])
def test_suspension_is_not_the_same_as_stationary_support(pitch):
    m, zone = still(30, 5, pitch)
    t, d = score(m)
    assert d.masks["settled"][zone].all()
    assert not d.masks["balance"][zone].any()
    assert not d.masks["bracketed_low"][zone].any()
    bad = pose(m)
    bad.moving[:] = 0.05
    assert not static_check(t, d.scores["tracks"], bad)[1, zone].any()


@pytest.mark.parametrize("mm", [0, 3, 5, 7])
def test_missing_running_stance_while_inclined(mm):
    spec = ("run", 30, 8, 3.1, 0.0, mm, 4, 0)
    rows = {r["arm"]: r for r in measure(spec)["cases"]}
    assert rows["settled"]["target"] == 5
    if mm in (0, 3):
        assert rows["bracketed_low"]["hit"] == rows["settled"]["hit"]
    else:
        assert rows["bracketed_low"]["long_hit"] == 0
    assert rows["bracketed_low"]["hit"] <= rows["settled"]["hit"]
    assert suite("anchor")[0] == ARMS


def test_known_com_translation_cancels_in_posture():
    m, zone = create(("still", 30, 0, 0, 0, 3.0, 20, 0))
    p = pose(m)
    idx = m.names.index("LeftAnkle")
    np.testing.assert_allclose(p.ankle[zone, 0] + com_prior(m)[zone], m.xyz[zone, idx], atol=1e-10)
    with pytest.raises(ValueError):
        brackets(block()[0], axes(m).up)
