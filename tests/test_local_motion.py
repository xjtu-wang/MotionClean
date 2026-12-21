"""Behaviour at local motion boundaries. No dependency on the source archive."""

import numpy as np
import pytest

from motionclean.gait_controls import sequence
from motionclean.local_motion import decide, evaluate, observations, quality
from motionclean.tolerance_controls import control


@pytest.mark.parametrize("kind", ["stair", "box", "curb"])
@pytest.mark.parametrize("rise", [-0.03, 0.03, 0.17])
def test_cross_level(kind, rise):
    c = sequence(
        kind,
        rise,
        30,
        phase=0.36,
        stride=12,
        airtime=4,
        speed=1.07,
        clearance=0.23,
        steep=True,
        com_height=0.795,
        running_slope=True,
        align_toes=abs(rise) < 0.04,
    )
    target = (c.phase > 1e-6) & np.isin(c.step, c.step[np.flatnonzero(np.abs(np.diff(c.level)) > 1e-8)])
    y, _, _ = evaluate(c.motion)
    assert target.any() and not y[target].any()


@pytest.mark.parametrize("gap", [0, 3, 30, 50, 150])
def test_stationary_lift_and_refitted_plane(gap):
    m, zone, _ = control(("hold", "still", 30, gap, 2.0))
    y, _, _ = evaluate(m)
    assert (y[zone] == (gap <= 3)).all()
    assert y[:15].any() and y[-15:].any()


@pytest.mark.parametrize("kind", ["ballistic", "jump_up", "hover", "slide", "wall", "carry"])
def test_slow_jump_apex_is_not_a_foothold(kind):
    m, zone, _ = control(("scene", kind, 60))
    y, _, _ = evaluate(m)
    assert (y[zone] == (kind == "ballistic")).all()


def test_local_review_and_source_timing():
    m, _, _ = control(("scene", "static", 30))
    obs, events = observations(m)
    baseline, _, _ = decide(obs, events)
    asset = np.ones(len(baseline), bool)
    alert = dict(obs, asset_review=asset, has_props=False)
    y, _, _ = decide(alert, events)
    np.testing.assert_array_equal(baseline, y)
    asset[:80] = False
    asset[100:] = False
    y, _, _ = decide(dict(alert, has_props=True), events)
    np.testing.assert_array_equal(y, baseline & ~asset)
    assert y[:80].any() and y[100:].any()
    frames = obs["frames"].copy()
    frames[94:] += 1
    _, cut = quality(dict(obs, frames=frames), [])
    assert np.flatnonzero(cut).tolist() == [94]
    clock = obs["time"].copy()
    clock[75:] += 1
    assert quality(dict(obs, time=clock), [])[1][75]


def test_short_discontinuity_does_not_disable_whole_take():
    m, _, _ = control(("scene", "static", 30))
    d, _ = observations(m)
    v = d["valid"].copy()
    v[60:64] = False
    y, _, flags = decide(dict(d, valid=v), [])
    assert flags["quality"][60:64].all()
    assert y[:60].all() and y[64:].all() and not y[60:64].any()


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_elevated_drift_vs_toe_rotation(hz):
    from motionclean.gait_controls import wave
    from motionclean.scene_controls import _motion, control_motion

    m = control_motion("static", hz)
    raw = m.raw.copy()
    u = wave((m.time - 1.3) / 0.51) - wave((m.time - 3.83) / 0.51)
    raw[:, 2] += 0.078 * u
    raw[:, 1] += 0.16 * u * np.sin(1.41 * m.time)
    mask, _, _ = evaluate(_motion(m, m.nodes, raw, hz))
    assert not mask[u > 0.99999].any()
    assert mask[:10].all() and mask[-10:].all()
    # A rise of both toes alone can leave the heels grounded.
    if hz <= 60:
        m, zone, _ = control(("pitch", "still", hz, 0, -20))
        mask, _, _ = evaluate(m)
        assert mask[zone].all()
