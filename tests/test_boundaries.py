from dataclasses import replace

import numpy as np
import pytest

from motionclean.build_views import build_views, validate_indexes
from motionclean.ingest import forward, parse_channels, skeleton
from motionclean.quality_scan import features, intact_features, quality_scan
from motionclean.scene_scan import scene_scan
from motionclean.training import Windows, adapt


def meta(m):
    return dict(m.metadata(), family="fixture", split="development", difficulty="control")


def test_invalid_token_does_not_poison_sibling_subtrees():
    nodes = skeleton("""HIERARCHY ROOT Z_UP_WORLD_ORIGIN { OFFSET 0 0 0 CHANNELS 1 Zrotation
       JOINT Hips { OFFSET 0 0 0 CHANNELS 1 Xposition End Site { OFFSET 0 0 1 } }
       JOINT Crate { OFFSET 0 0 0 CHANNELS 1 Xposition End Site { OFFSET 0 0 1 } }
    }""")
    x = parse_channels("0 1 2\n0 1 err\n0 nan 2\nnan 1 2", 4, 3)
    p, q, r, valid = forward(nodes, x, 1, "Z")
    np.testing.assert_array_equal(valid, [True, True, False, False])
    for s in (p, q, r):
        assert np.isnan(s[1, 3:]).all() and np.isfinite(s[1, :3]).all()
        assert np.isnan(s[2, 1:3]).all() and np.isfinite(s[2, 3:]).all()
        assert np.isnan(s[3]).all()


@pytest.mark.parametrize("axis", [0, 2])
@pytest.mark.parametrize("mode", ["A1", "A3", "A4", "A4sim"])
def test_permanent_offset_cuts_without_dropping_frames(original, axis, mode):
    from motionclean.counterfactual import from_raw

    raw = original.raw.copy()
    raw[145, 1] = 0
    raw[180:, axis] += 0.27
    m = from_raw(original, raw)
    f = features(m)
    q = quality_scan(f, mode)
    assert not q["mask"].any() and not q["invalid_frames"] and not q["review_intervals"]
    assert q["cut_edges"] == [180]
    assert [x["action"] for x in q["events"]] == ["cut"]
    assert [(s["start"], s["end"]) for s in q["quality_intervals"]] == [(0, 180), (180, 360)]
    fixed = intact_features(f, q["mask"], q["cut_edges"])
    sf, _ = scene_scan(m, q["mask"], cut_edges=q["cut_edges"])
    for a, b in [(0, 180), (180, 360)]:
        y = m.select(slice(a, b))
        local = features(y)
        for k in ("angle", "residual", "jerk", "drift", "repeat", "repeat_lags", "vector"):
            np.testing.assert_allclose(fixed[k][a:b], local[k], equal_nan=True)
        bs, _ = scene_scan(y, q["mask"][a:b])
        for k in ("plane", "grounded", "dynamic", "acc", "support", "span_height"):
            np.testing.assert_allclose(sf[k][a:b], bs[k], equal_nan=True)
    views = build_views(meta(m), sf)
    assert [(v["start"], v["end"]) for v in views if v["view"] == "quality_pool"] == [
        (0, 180),
        (180, 360),
    ]
    assert [
        (v["center_start"], v["center_end"]) for v in adapt(views) if v["view"] == "quality_pool"
    ] == [
        (45, 105),
        (225, 285),
    ]
    assert not any(r["view"] != "minimum" and r["start"] < 180 < r["end"] for r in views)
    row = next(r for r in views if r["view"] == "quality_pool")
    invalid = dict(row, start=0, end=360, source_span=[0, 360])
    with pytest.raises(ValueError, match="crosses"):
        validate_indexes([invalid], [meta(m)], sf)


def test_separate_core_events_and_invalid_frame(original, still):
    a = quality_scan(features(original))
    assert a["invalid_frames"] == [145] and not a["cut_edges"]
    f, _ = scene_scan(original, a["mask"])
    v = next(r for r in build_views(meta(original), f) if r["view"] == "minimum")
    with pytest.raises(ValueError, match="crosses"):
        validate_indexes([dict(v, view="quality_pool")], [meta(original)], f)
    m = replace(still, time=np.arange(360) * still.dt)
    f, _ = scene_scan(m, np.zeros(360, dtype=np.int8))
    f["interaction_bits"][30:45] = 1
    f["interaction_bits"][240:260] = 2
    rr = [r for r in build_views(meta(m), f, context_s=2) if r["view"] == "hoi_candidate"]
    assert [r["core"] for r in rr] == [(30, 45), (240, 260)]
    assert rr[0]["end"] > rr[1]["start"]
    assert Windows.from_seconds(1 / 120).centers(0, 120) is None


def test_independent_control_and_plane_change(still):
    from motionclean.training import center_mask

    f, _ = scene_scan(still, np.zeros(360, np.int8))
    f.update(support=np.full(360, 2), terrain=np.ones(360), plane=np.zeros(360))
    control = dict(f, cut_edges=np.zeros(360, bool))
    f["cut_edges"][180] = True
    v = build_views(meta(still), f, b_only=control)
    assert [(r["start"], r["end"]) for r in v if r["view"] == "b_only"] == [(0, 360)]
    assert [(r["start"], r["end"]) for r in v if r["view"] == "flat_candidate"] == [(0, 180), (180, 360)]
    control["plane"][180:] = 0.2
    assert center_mask(control, still.valid, constant_plane=True).sum() == 120


def test_center_counterfactuals():
    from motionclean.evaluate import center_cost

    def frame(i):
        return dict(start=i, end=i + 1)

    def cost(t, p):
        return center_cost(t, [frame(p)], (0, 360), (75, 45))

    for i, unsafe, extra in [(110, 40, 30), (144, 6, 6), (150, 0, 0)]:
        c = cost([frame(150)], i)
        assert (c["unsafe_centers"], c["excess_lost_centers"]) == (unsafe, extra)
    for i in (0, 359):
        assert cost([], i)["excess_lost_centers"] == 1
    assert cost([dict(frame(150), action="cut")], 150)["excess_lost_centers"] == 1


@pytest.mark.parametrize("d", [1, 3, 6])
def test_no_clock_leak_and_valid_interpolated_fk(clean, d):
    from motionclean.evaluate import inject

    hidden, key = inject(clean, f"hidden{d}", 0, start=140)
    assert hidden.clock_valid.all() and hidden.frames[-1] == 359 - d
    assert key["action"] == "cut" and key["deleted_source_interval"] == [140, 140 + d]
    np.testing.assert_array_equal(hidden.xyz[140], clean.xyz[140 + d])
    fill, _ = inject(clean, f"fill{d}", 0, start=140)
    for i, node in enumerate(fill.nodes):
        if node.parent >= 0:
            dist = np.linalg.norm(fill.xyz[:, i] - fill.xyz[:, node.parent], axis=-1)
            np.testing.assert_allclose(dist, np.linalg.norm(node.offset), atol=1e-8)
    for m in (fill, hidden):
        assert not quality_scan(features(m), "A0")["events"]


def test_catchup_preserved_at_a_new_cut(still):
    from motionclean.evaluate import inject

    still.xyz[:, :, 0] += 0.4 * still.time[:, None]
    m, key = inject(still, "freeze300", 113, start=150)
    a = quality_scan(features(m), "A4sim")
    assert a["cut_edges"] == [186] and a["review_intervals"] == [(150, 186)]
    assert next(e for e in a["events"] if e["reason"] == "freeze_catchup")["evidence"][1] == 187
    q = quality_scan(features(m), cut_edges=[186])
    assert not q["review_intervals"]
    assert not a["invalid_frames"]
