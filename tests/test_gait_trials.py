from dataclasses import replace

import numpy as np
import pytest

from motionclean.gait_controls import sequence
from motionclean.gait_dynamics import required
from motionclean.gait_guard import variants
from motionclean.gait_study import acquire
from motionclean.gait_trials import MODES, Trial, change, perturb
from motionclean.run_flight import trace
from motionclean.run_gait import coverage, plan
from motionclean.run_gait_report import paired
from motionclean.scene_controls import _motion


def test_only_intact_bridges():
    keep = np.ones(150, bool)
    keep[45:48] = False
    keep[95] = False
    all_ok = np.ones_like(keep)
    cut = np.zeros_like(keep)
    cut[48] = True
    y = coverage(keep, all_ok, cut)
    assert y[95] and not y[45:48].any()
    counts = paired(keep, y, cut, 1 / 30)
    assert counts["old_short_now_two"] == 101 and counts["new_now_two"] == 1
    assert counts["two_seconds"] == 102 and counts["joined"] == 1
    assert not coverage(keep, ~np.isin(np.arange(len(y)), [45, 95]), ~all_ok)[45:48].any()


def test_control_root_edits_preserve_two_moments():
    m = sequence().motion
    nodes = tuple(replace(j, parent=j.parent - 1) for j in m.nodes[1:])
    m = _motion(m, nodes, m.raw, 30)
    t = trace(m)
    i = Trial("known", 0, 48, 56, 60, 68, 72, 80)
    for op in MODES:
        delta = change(t, i, op)
        np.testing.assert_array_equal(delta[[0, -2, -1]], 0.0)
        new = perturb(m, t, [i], op)
        y = required(new.xyz[47:73, 0], m.dt) - required(m.xyz[47:73, 0], m.dt)
        np.testing.assert_allclose(np.arange(len(y)) @ y, 0, atol=1e-10)
        np.testing.assert_allclose(y.sum(0), 0, atol=1e-10)
    with pytest.raises(ValueError):
        perturb(m, t, [i, i], "gravity")


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_matched_cycles(hz):
    seq = sequence(fps=hz)
    bad = sequence("stall", fps=hz)
    for a, b in zip((seq.heel, seq.toe), (bad.heel, bad.toe), strict=True):
        np.testing.assert_array_equal(a, b)
    for c in [seq, bad]:
        t = trace(c.motion)
        s = plan(c.motion, t)
        y, _, _ = variants(t, s)
        assert len(s.periods) > 5
        if c is seq:
            assert y["protected"][c.air].all()
        else:
            assert not y["protected"][c.air].all()
        for k, v in s.masks.items():
            assert not np.any(v & s.review[k])
            assert not np.any(v & ~t.schedule.gate & ~s.masks["base"])


@pytest.mark.parametrize("rise", [-0.050, 0.021, 0.030, 0.040, 0.045, 0.050])
def test_alternating_low_step(rise):
    c = sequence("curb", rise, phase=0.24)
    t = trace(c.motion)
    s = plan(c.motion, t)
    y, _, _ = acquire(t, s)
    assert not (c.transition & y["protected"]).any()


def test_model_missing_abstains_and_counts():
    c = sequence()
    t = trace(c.motion)
    s = plan(c.motion, t)
    old = t.z[70].copy()
    t.z[70, 2] = np.nan
    with pytest.raises(ValueError):
        plan(c.motion, t, parent=s.parent)
    chk = plan(c.motion, t)
    assert not chk.flags["seen"][70]
    assert not np.any(chk.flags["seen"] & ~s.flags["seen"])
    t.z[70] = old
