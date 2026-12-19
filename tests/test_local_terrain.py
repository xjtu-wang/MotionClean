import numpy as np
import pytest

from motionclean.build_views import flat_mask
from motionclean.core import ranges
from motionclean.local_terrain import FIELDS
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig, classify, scene_scan
from motionclean.terrain_controls import slope_path, staircase


def scan(m, cfg=SceneConfig(), *, cuts=None):
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8), cfg, cut_edges=cuts)
    return {**f, **classify(f, cfg, "fusion")}


@pytest.mark.parametrize("fps", [30, 60, 120])
@pytest.mark.parametrize("rise", [0.08, 0.17])
@pytest.mark.parametrize("down", [True, False])
@pytest.mark.parametrize("fast", [False, True])
def test_one_side_per_tread_keeps_entire_transfer_out_of_flat(fps, rise, down, fast):
    extra = dict(levels=4, step_s=0.59, swing_s=0.31, clearance=0.035) if fast else {}
    m, cross, mixed = staircase(fps, rise=rise, down=down, **extra)
    f = scan(m)
    if fps == 30 and not fast:
        assert list(ranges(mixed)) == [(75, 94), (109, 128)]
    for arm in ("G", "fusion-no-D", "fusion"):
        kept = flat_mask({**f, **classify(f, variant=arm)})
        assert kept[:fps].sum() > 0.8 * fps and kept[-fps:].sum() > 0.8 * fps
        assert not (kept & mixed).any()
        assert not (kept & cross).any()
    # A standstill between two steps at different levels still needs review
    # even if the rest of the stair flight was not recorded.
    a, b = next(ranges(mixed))
    hold = scan(m.select(slice(a, b)))
    assert hold["mixed_support"].all()
    assert not flat_mask(hold).any()


@pytest.mark.parametrize("fps", [30, 60, 120])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rise", [0.0, 0.02, 0.025])
def test_gradual_grade_and_identical_flat_route(fps, reverse, rise):
    m, inside = slope_path(fps, rise, reverse)
    f = scan(m)
    if rise:
        assert not (flat_mask(f) & inside).any()
        assert f["level_drift"][inside].all()
        assert f["local_slope"][inside].all() == reverse
        assert (f["terrain"][inside] == (3 if reverse else 0)).all()
    else:
        assert not f["level_drift"].any()
        assert flat_mask(f)[inside].mean() > 0.9


def test_localized_evidence_and_no_implicit_read_from_other_side():
    m = control_motion("stairs", 60)
    j = 258
    f = scan(m, cuts=[j])
    for a, b in ((0, j), (j, len(m.frames))):
        g = scan(m.select(slice(a, b)))
        for k in (*FIELDS, "plane", "edge", "dynamic", "grounded", "policy_review", "support"):
            np.testing.assert_equal(f[k][a:b], g[k])


def test_low_tail_does_not_invalidate_preceding_stable_plane():
    m = control_motion("static", 60)
    n = len(m.frames)
    usable = scan(m)
    for side in ("Left", "Right"):
        m.xyz[215:, m.names.index(side + "Ankle_tip"), 2] += 0.17
    m.xyz[210:, m.root, 2] = 0.12
    f = scan(m)
    assert f["low_pelvis"][220:].all()
    assert not flat_mask(f)[220:].any()
    np.testing.assert_equal(flat_mask(f)[: int(n * 0.45)], flat_mask(usable)[: int(n * 0.45)])
    assert not f["edge"][:160].any()


def test_global_snapshots_and_new_defaults_are_distinct():
    assert SceneConfig().terrain_mode == "local"
    assert SceneConfig.from_snapshot({"tolerance": 0.045}).terrain_mode == "global"
    with pytest.raises(ValueError):
        SceneConfig(terrain_mode="typo")
