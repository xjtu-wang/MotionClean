from dataclasses import replace

import numpy as np
import pytest

from motionclean.build_views import build_views, unique_seconds, validate_indexes
from motionclean.geometry import infer_terrain
from motionclean.quality_scan import features, quality_scan
from motionclean.scene_scan import SceneConfig, classify, replay_dynamics, scene_intervals, scene_scan
from motionclean.training import Windows, adapt


def run(m):
    a = quality_scan(features(m))
    copy = a["mask"].copy()
    f, e = scene_scan(m, a["mask"])
    np.testing.assert_equal(copy, a["mask"])
    f["valid"] = m.valid
    return f, e


def test_gap_and_corrupt_boundaries(original):
    f, e = run(original)
    assert f["span"][144] != f["span"][146] and f["support"][145] == 0
    assert np.isnan(f["acc"][145]).all()
    assert not np.isfinite(f["dynamic"][142:149]).any()
    assert all(not (r["start"] <= 145 < r["end"]) for r in e["contacts"])
    assert all(r["moment_residual"] is None for r in e["scene_intervals"])
    chopped = original.select(np.r_[0:145, 146:360])
    z, w = run(chopped)
    assert any(r["reason"] == "missing_frames" for r in w["scene_intervals"])
    np.testing.assert_allclose(z["acc"][:145], f["acc"][:145])


def test_height_offset_and_missing_assets(still):
    f, e = run(still)
    shifted = replace(still, xyz=still.xyz + [0, 0, 4.3])
    g, t = run(shifted)
    np.testing.assert_allclose(f["plane"] + 4.3, g["plane"])
    np.testing.assert_array_equal(f["terrain"], g["terrain"])
    np.testing.assert_array_equal(f["support"], g["support"])
    assert t["assets"]["load"] == "missing" and t["assets"]["inertia"] == "missing"
    assert e["fits"][0]["terrain"] == "single_plane"
    assert all(r["interaction"] == ["unknown"] for r in t["scene_intervals"])


def test_high_step_is_not_ground(still):
    k = still.names.index("RightAnkle_tip")
    still.xyz[50:250, k, 2] += 0.35
    f, _ = run(still)
    assert not (f["terrain"] == 2).any()
    assert not f["grounded"][130, f["names"] == "RightAnkle_tip"].any()


def event(i, z, side, x=0):
    return dict(
        position=[x, 0, z], start=100 * i, duration_s=0.35, part="foot", confidence=0.95, side=side
    )


def test_terrain_separates_return_slope_levels_drift():
    events = [
        event(i, z, "LR"[i % 2]) for i, z in enumerate([0.1, 0.1, 0.1, 0.1, 0.45, 0.45, 0.45, 0.45])
    ]
    assert infer_terrain(events)["terrain"] == "multiple_levels"
    one_way = [event(i, x * 0.1, "LR"[i % 2], x) for i, x in enumerate([0, 0.2, 1, 1.2, 2, 2.2, 3, 3.2])]
    assert infer_terrain(one_way)["terrain"] == "unknown"
    repeated = one_way + [event(i + 8, x * 0.1, "LR"[i % 2], x) for i, x in enumerate([3, 2, 1, 0])]
    assert infer_terrain(repeated)["terrain"] == "slope"


def test_rescore_friction_without_raw_fk(still):
    f, e = run(still)
    c = SceneConfig(friction=0.1)
    with pytest.raises(ValueError, match="replay"):
        classify(f, c)
    f.update(replay_dynamics(f, c))
    f.update(classify(f, c))
    assert scene_intervals(f, e["assets"])
    assert f["mu"] == 0.1


def test_reversible_views_and_family_closure(original):
    f, e = run(original)
    meta = dict(original.metadata(), family="test", split="development", difficulty="slow")
    f["interaction_bits"][140:160] = 1
    f["terrain"][127:180] = 2
    w = Windows(2, 5, 3)
    records = list(adapt(build_views(meta, f), w))
    assert validate_indexes(records, [meta])
    assert unique_seconds([r for r in records if r["view"] == "quality_pool"]) == pytest.approx(
        359 * original.dt
    )
    assert unique_seconds(records) == pytest.approx(360 * original.dt)
    assert {"terrain_candidate", "hoi_candidate"}.issubset({r["view"] for r in records})
    for r in records:
        if r["view"] not in ("minimum", "b_only"):
            assert not r["start"] <= 145 < r["end"]
        if r["center_start"] is not None:
            assert r["center_start"] == r["start"] + 5 and r["center_end"] == r["end"] - 8
    with pytest.raises(ValueError, match="leakage"):
        validate_indexes(records, [meta, dict(meta, take="mirror", split="test")])
    assert w.centers(0, 10) is None


def test_h1_prone_motion_parked_vertical_heels_are_not_stairs():
    # H1 development counterexample. No skin or measured floor assumptions.
    from types import SimpleNamespace

    from motionclean.geometry import mark_level_candidates

    names = ["LeftSoleHeel_Estimated", "RightSoleHeel_Estimated"]
    world = np.broadcast_to(np.eye(3), (12, 2, 3, 3)).copy()
    world[4:8, :, 2, 2] = [0.04, 0.13]
    m = SimpleNamespace(world=world, names=names, frames=np.arange(12), source="hold")
    events = [
        dict(event(i, height, side), site=names[side], start=i * 4, end=(i + 1) * 4)
        for i, height in enumerate([-0.014, 0.22, -0.013])
        for side in [0, 1]
    ]
    assert infer_terrain(events)["terrain"] == "multiple_levels"
    mark_level_candidates(m, events, SceneConfig().min_sole_up)
    assert infer_terrain(events)["terrain"] == "single_plane"
    assert all(e.get("level_warning") == "sole_tilt_ambiguous" for e in events[2:4])
    world[4:8, :, 2, 2] = 1.0
    mark_level_candidates(m, events, SceneConfig().min_sole_up)
    assert infer_terrain(events)["terrain"] == "multiple_levels"


def test_independent_sampling_after_a_corrupt_cut(still):
    mask = np.zeros(len(still.time), np.int8)
    mask[137:149] = 2
    f, _ = scene_scan(still, mask)
    later = still.select(slice(149, None))
    g, _ = scene_scan(later, mask[149:])
    for field in ("span_height", "dynamic", "d_status", "support", "terrain", "plane", "grounded"):
        np.testing.assert_equal(f[field][149:], g[field])


def test_unsolved_ground_does_not_hide_hand_contact(still, monkeypatch):
    from types import SimpleNamespace

    from motionclean.geometry import prop_signals

    n = 16
    m = SimpleNamespace(
        time=still.time[:n], props=[0], root=0, names=["crate"], xyz=np.zeros((n, 1, 3)), human=[]
    )

    def shape(*args):
        return np.zeros((n, 3)), np.tile(np.eye(3), (n, 1, 1)), np.zeros((n, 8, 3)), np.ones(3) * 0.2

    monkeypatch.setattr("motionclean.geometry.prop_geometry", shape)
    sites = np.zeros((n, 2, 3))
    sites[:, 0] = [1, 1, 0]
    sites[:, 1, 0] = 0.2  # palm on the surface, not in the centre of the box
    scores, dist, _, _ = prop_signals(
        m, slice(None), sites, np.array(["foot", "palm"]), np.full(n, np.nan)
    )
    assert (scores[:, 0] == 1).all() and (dist == 0).all()
    assert not scores[:, 1].any()
