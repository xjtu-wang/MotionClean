from dataclasses import replace

import numpy as np
import pytest

from motionclean.benchmark_b import (
    VARIANTS,
    _hide,
    _indexes,
    assess_arm,
    event_catalog,
    legacy,
    missing_guard,
    survival,
)
from motionclean.build_views import flat_mask
from motionclean.counterfactual import overlap_control
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig, scene_scan
from motionclean.training import Windows, center_mask


def test_two_independent_length_gates_and_semantic_veto(clean):
    m = replace(clean, take="walk_up_stairs")
    events = [dict(start=55, end=56, action="cut"), dict(start=200, end=221, action="review")]
    r, c = legacy(m, events)
    assert r["review_s"] == pytest.approx(21 / 120)
    assert r["after_a_s"] == pytest.approx((145 + 139) / 120)
    assert r["short_a_s"] == pytest.approx(55 / 120)
    assert r["semantic_s"] == r["after_a_s"]
    assert r["kinematic_s"] == r["short_b_s"] == r["after_b_s"] == 0
    assert not c["legacy_centers"].any()
    r, c = legacy(replace(m, take="stand"), [dict(start=120, end=121, action="cut")])
    assert r["after_a_s"] == pytest.approx(3.0)
    assert r["after_a_center_s"] == pytest.approx(1.0)
    assert r["long_no_center_s"] == pytest.approx(1.0)


def test_reversible_intervals_for_all_arms():
    m = control_motion("stairs", 60)
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    meta = dict(m.metadata(), id="test", split="development")
    events = list(event_catalog(f))
    assert any(e["kind"] == "step" for e in events)
    for variant in VARIANTS:
        r, flat, centers = assess_arm(f, SceneConfig(), variant, events)
        assert r["route"]["R"] is None and r["route"]["F"] is None
        from motionclean.benchmark_b import boundaries

        result = []
        _indexes(meta, result, variant, m.frames, flat, boundaries(f, True), centers, f["plane"])
        a, b = np.zeros_like(centers), np.zeros_like(centers)
        for item in result:
            assert item["translation_z_m"] + item["inverse_z_m"] == 0
            a[item["start"] : item["end"]] = True
            if item["center"]:
                b[slice(*item["center"])] = True
        assert np.array_equal(a, flat) and np.array_equal(b, centers)


def test_context_missing_cut_and_full_coverage():
    full = np.ones(300, bool)
    cuts = ~full
    catalog = [dict(kind="seat", a=140, b=170, available=True, left=100, right=210)]
    assert survival(catalog, full, cuts)["seat"]["context"] == 1
    cuts[120] = True
    r = survival(catalog, full, cuts)["seat"]
    assert r["context"] == 0 and r["whole"] == 1
    cuts[160] = True
    assert survival(catalog, full, cuts)["seat"]["whole"] == 0


def test_missing_asset_curve_does_not_improve_coverage():
    m = control_motion("push", 60)
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    arms = list(_hide(m, f, SceneConfig()))
    assert len(arms) == 5
    for d in arms[:2]:
        assert d["hidden"]["gained_n"] == d["hidden"]["lost_center_s"] == 0
    a = arms[-1]["guard_curve"]
    assert len(a) == 6 and all(v["center_s"] >= w["center_s"] for v, w in zip(a, a[1:]))
    m = control_motion("squat_reach", 120)
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    centers = center_mask(f, flat_mask(f), constant_plane=True)
    audit = list(missing_guard(f, centers, f["interaction_bits"] != 0, m.dt))
    assert audit[0]["lost_center_s"] == 0 and audit[-1]["lost_center_s"] > 0


def test_reference_core_is_a_window_measure():
    n = 360
    frame = np.arange(n)
    w = Windows.from_seconds(1 / 120)
    assert w.centers(0, n) == (45, 285)
    reference = (frame >= 150) & (frame < 180)
    result = overlap_control(np.zeros(n, bool), frame == 90, reference, ~reference, 1 / 120)
    assert result["gained_center_in_original_core"] == 0
    assert result["gained_window_touches_original_core"] == 1
    assert result["max_overlap_frames"] == 16
    with pytest.raises(ValueError):
        overlap_control(np.zeros(n, bool), frame == 2, reference, ~reference, 1 / 120)
