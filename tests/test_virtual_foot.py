import numpy as np
import pytest

from motionclean.foot_controls import heel_rock
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig, scene_features
from motionclean.virtual_foot import NOMINAL, augment, heels, rolling_anchor, support_points


def test_anchor_window_never_borrows_across_break_or_interruption():
    rng = np.random.default_rng(613)
    for r in range(8):
        active = rng.random(1000) > 0.1
        toe = rng.random(1000) < 0.1
        cut = rng.random(1000) < 0.1
        both, past = rolling_anchor(active, toe, r, cut)
        for i in range(len(active)):
            match = [
                j
                for j in range(max(0, i - r), min(i + r + 1, len(active)))
                if toe[j]
                and active[min(i, j) : max(i, j) + 1].all()
                and not cut[min(i, j) + 1 : max(i, j) + 1].any()
            ]
            assert both[i] == bool(match)
            assert past[i] == any(j <= i for j in match)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_twelve_mm_false_support_is_geometrically_distinct(fps):
    for gap in [0.0, 0.012]:
        m, core, target = heel_rock(fps, 0.32, 18, gap)
        f, _ = scene_features(m, np.zeros(len(m.frames)))
        h = heels(m, f, SceneConfig())
        c = 3 * fps
        np.testing.assert_allclose(h.offset[:, 0], target, atol=1e-10)
        assert h.on[c, :, NOMINAL].all()
        assert h.on[c].all()
        if gap:
            assert not h.screened[core].any()
        else:
            assert h.screened[c].all()
        v = augment(f, h)
        on = v["active"] & (np.abs(v["sites"][:, :, 2] - f["plane"][:, None]) <= 0.045)
        p, extra = support_points(v, on, width=0.08)
        assert extra.shape == p.shape[:2]
        assert not extra[c, on.shape[1] :].any()
        assert extra[10, on.shape[1] :].all()
        assert len(v["names"]) == len(f["names"]) + 2


def test_uncalibrated_arm_abstains_and_preserves_sites():
    m = control_motion("static", 30)
    f, _ = scene_features(m, np.zeros(len(m.frames)))
    f["plane"][:] = 0.5
    h = heels(m, f, SceneConfig())
    assert not h.visible.any()
    assert not h.on.any() and not h.screened.any()
    with pytest.raises(ValueError):
        support_points(f, f["active"], width=0.08)
    assert np.array_equal(augment(f, h)["sites"][:, :-2], f["sites"])
