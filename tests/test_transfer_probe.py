import numpy as np
import pytest

from motionclean.dynamics import G
from motionclean.foot_controls import heel_rock
from motionclean.scene_scan import SceneConfig, scene_scan
from motionclean.transfer_probe import choose, impulse_rows, integral, synthetic


def test_fixed_point_impulse_matches_ground_moment_and_translation():
    t = np.linspace(0, 0.2, 11)[None]
    c = np.tile([0.25, 0.14, 0.8], (1, 11, 1))
    v, rate = np.zeros_like(c), np.zeros_like(c)
    origin = np.array([[0.1, 0.04, 0.0]])
    j, k, dt = integral(c, v, rate, t, origin)
    np.testing.assert_allclose(j, [[0, 0, 0.2 * G]])
    np.testing.assert_allclose(k, [[0.1 * 0.2 * G, -0.15 * 0.2 * G, 0.0]])
    shift = [-3.0, 5.0, 1.7]
    jp, kp, _ = integral(c + shift, v, rate, t, origin + shift)
    np.testing.assert_allclose(kp, k, atol=1e-12)
    np.testing.assert_allclose(jp, j)
    with pytest.raises(ValueError):
        integral(c, v, None, t, origin)


def test_momentum_budget_for_unloaded_flight():
    t = np.linspace(0, 0.2, 11)[None]
    c = np.zeros((1, 11, 3))
    v = c.copy()
    c[:, :, 0] = t
    c[:, :, 2] = 1 - G * t * t / 2
    v[:, :, 2] = -G * t
    v[:, :, 0] = 1
    j, k, dt = integral(c, v, np.zeros_like(c), t, np.zeros((1, 3)))
    np.testing.assert_allclose(j, 0, atol=1e-13)
    np.testing.assert_allclose(k, 0, atol=1e-13)


def test_impulse_refuses_incomplete_spans_and_discontinuities():
    m, _, _ = heel_rock(30)
    mid = 90
    cfg = SceneConfig()
    f, _ = scene_scan(m, np.zeros(len(m.frames)), cfg)
    target = m.frames == mid

    def measure():
        return impulse_rows(m, f, cfg, target, (2,))[1]

    assert measure()["covered"] == 1
    f["plane"][mid + 1] += 0.2
    assert measure()["covered"] == 0
    f, _ = scene_scan(m, np.zeros(len(m.frames)), cfg, cut_edges=[mid])
    assert measure()["covered"] == 0 and measure()["target"] == 1
    assert not choose(target, f)


def test_impulse_cannot_certify_contact_in_bounded_gap():
    r = [
        v
        for v in synthetic()
        if v["gap_mm"] == 3 and not v["tilt"] and v["half_frames"] == 3 and v["contact"] == "heel"
    ]
    assert len(r) == 1 and r[0]["target"] == r[0]["within20"] == 3
