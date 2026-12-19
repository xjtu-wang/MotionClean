"""Regression controls for contact, terrain, object evidence and sample schedules."""

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motionclean.build_views import build_views, flat_mask
from motionclean.core import encode
from motionclean.geometry import INTERACTIONS, infer_terrain, signed_box_distance
from motionclean.scene_controls import CASES, control_motion, control_rows, with_box
from motionclean.scene_scan import (
    B_ABLATIONS,
    B_VARIANTS,
    VARIANTS,
    classify,
    replay_dynamics,
    scene_features,
    scene_intervals,
    scene_scan,
)
from motionclean.training import center_mask


def _scan(m, **kwargs):
    return scene_scan(m, np.zeros(len(m.frames), np.int8), **kwargs)


def _bit(f, label):
    return f["interaction_bits"] & (1 << INTERACTIONS.index(label)) != 0


def test_signed_gap_surface_outside_and_penetration():
    local = np.array([[0.2, 0, 0], [0.23, 0.24, 0], [0.0, 0.0, 0.0], [-0.1, 0.03, 0.0]])
    np.testing.assert_allclose(signed_box_distance(local, np.full(3, 0.2)), [0, 0.05, -0.2, -0.1])


@pytest.mark.parametrize("twice", [True, False])
def test_stationary_limb_does_not_create_a_platform(twice):
    events = []
    for side, runs in (
        ("Left", [(0, 198, 0), (246, 325, 0.199), (373, 1080, 0)]),
        ("Right", [(0, 750, 0), (798, 877, 0.199), (925, 1080, 0)] if twice else [(0, 1080, 0)]),
    ):
        for a, b, z in runs:
            events.append(
                dict(
                    part="foot",
                    side=side,
                    start=a,
                    end=b,
                    duration_s=(b - a) / 120,
                    confidence=0.95,
                    position=[0.0, 0.0, z],
                )
            )
    for order in (events, events[::-1]):
        fit = infer_terrain(order)
        assert fit["terrain"] == "single_plane" and fit["levels"] == [0.0]
        assert fit["parked_events"] == 1 + int(twice)
    m = control_motion("alternating_lift" if twice else "single_lift")
    f, _ = _scan(m)
    assert f["parked_foot"].any()
    assert not f["edge"].any() and (f["terrain"] == 1).all()
    assert not f["v4_step"].any() and not f["v4_jump"].any()
    assert flat_mask(f)[120:-120].all()


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_same_plane_ballistic_flight_and_nonballistic_hover(fps):
    mid = round(2.25 * fps)
    f, _ = _scan(control_motion("ballistic", fps), every_frame=True)
    g, _ = _scan(control_motion("hover", fps), every_frame=True)
    assert f["flight"][mid] and f["support"][mid] == 2
    assert f["dynamic"][mid] < 1e-6 and not f["grounded"][mid].any()
    assert not g["flight"].any() and not g["grounded"][mid].any()
    assert g["support"][mid] == 1 and g["terrain"][mid] == 0
    assert g["unconfirmed_lift"][mid] and not g["edge"].any()
    assert g["terrain"][fps] == 1 and g["terrain"][4 * fps] == 1
    assert g["dynamic"][mid] > 0.5


def test_source_phase_and_single_sample_contact_gap(still):
    for offset in range(10):
        m = still.select(slice(offset, None))
        f, _ = scene_features(m, np.zeros(len(m.frames), np.int8))
        # Interior frame 154 never lies on the 12 Hz grid.
        j = 154 - offset
        f["active"][j] = False
        f.update(replay_dynamics(f))
        assert f["contact_gap"][j] and f["d_status"][j] == "flight_check"
        assert f["dynamic"][j] == pytest.approx(1)
        assert f["d_dense"][j - 1 : j + 2].all()
        ordinary = ~f["d_dense"] & f["derivative_ok"]
        np.testing.assert_equal(np.isfinite(f["dynamic"])[ordinary], m.frames[ordinary] % 10 == 0)
        outcome = classify(f, variant="G+D")
        assert np.array_equal(m.frames[outcome["conflict"]], [154])
    f.update(replay_dynamics(f, every_frame=True))
    f["dynamic"][j] = 0
    f["dynamic"][j + 15] = 1
    assert f["d_stride"] == 1
    np.testing.assert_equal(m.frames[classify(f, variant="G+D")["conflict"]], [169])


def test_common_slide_is_an_independent_review_cue():
    m = control_motion("slide")
    f, _ = _scan(m, every_frame=True)
    assert np.nanmax(f["dynamic"]) < 1e-8
    assert np.nanmax(f["slide_work_w_kg"]) > 0.059
    assert f["slide_review"].sum() > 180
    assert np.all(~flat_mask(f)[f["slide_review"]])
    assert not classify(f, variant="G")["conflict"].any()
    assert not classify(f, variant="fusion-no-slide")["conflict"].any()
    assert not classify(f, variant="fusion-no-D")["conflict"].any()
    assert classify(f, variant="fusion")["conflict"].any()
    static, _ = _scan(control_motion("static"))
    assert not static["slide_review"].any()
    # A fixed heel or planted contralateral foot can supply external force.
    k = np.flatnonzero(f["kinds"] == "foot")[0]
    f["site_velocity"][:, k] = 0
    f["sites"][:, k] = f["sites"][0, k]
    stationary = replay_dynamics(f)
    assert not stationary["slide_review"].any()


@pytest.mark.parametrize(
    "case,expected",
    [
        ("push", "push"),
        ("pull", "pull"),
        ("carry", "carry"),
        ("tangential", "touch"),
        ("wall", "touch"),
        ("table_hands", "touch"),
        ("deep", None),
        ("remote", None),
        ("lag", None),
    ],
)
def test_prop_counterfactuals_and_variant_isolation(case, expected):
    m = control_motion(case)
    f, _ = _scan(m)
    for label in ("push", "pull", "carry"):
        assert bool(_bit(f, label).any()) == (label == expected)
    assert not (_bit(f, "push") & _bit(f, "pull")).any()
    if expected == "touch":
        assert _bit(f, "touch").any()
    if case in ("remote", "deep", "lag"):
        assert f["asset_review"].any()
        assert not f["interaction_observed"][f["asset_review"]].any()
        assert not flat_mask(f)[f["asset_review"]].any()
    for variant in ("S", "G", "G+D", "G+v4", "HOI_v4", "fusion-no-V"):
        z = classify(f, variant=variant)
        for field in ("interaction_bits", "interaction_observed", "asset_review"):
            assert not z[field].any()
    disabled = classify(f, variant="G+D+V", trigger=np.zeros(len(m.frames), bool))
    for k, v in classify(f, variant="G").items():
        np.testing.assert_equal(disabled[k], v)


def test_damaged_prop_is_local_and_separate_from_human_and_second_object():
    m = control_motion("push")
    f, _ = _scan(m)
    j = 240
    assert _bit(f, "push")[j]
    observed = m.xyz.copy()
    observed[j, m.props[0], 0] = np.nan
    g, e = _scan(replace(m, xyz=observed))
    for field in ("support", "quality", "dynamic", "acc", "grounded", "valid", "cut_edges"):
        np.testing.assert_equal(f[field], g[field])
    np.testing.assert_equal(np.flatnonzero(g["prop_gap"]), [j])
    assert g["asset_review"][j] and not g["interaction_observed"][j]
    assert _bit(g, "push")[j - 1] and _bit(g, "push")[j + 1] and not _bit(g, "push")[j]
    missing = next(x for x in e["scene_intervals"] if x["start"] <= j < x["end"])
    assert missing["start"] == j and missing["end"] == j + 1
    assert missing["interaction"] == ["unknown"] and missing["assets"]["trajectory"] == "missing"
    other = with_box(m, m.xyz[:, m.props[0]].copy(), (0.36, 0.24, 0.75))
    other.xyz[j, other.props[0]] = np.nan
    z, _ = _scan(other)
    assert z["prop_scores"].shape[1] == 2
    assert _bit(z, "push")[j] and not z["interaction_observed"][j] and z["asset_review"][j]


def test_persistence_cannot_join_different_objects_or_spans():
    m = control_motion("push")
    f, _ = _scan(m, cut_edges=[260])
    f["prop_scores"] = np.zeros((len(m.frames), 2, len(INTERACTIONS)))
    push = INTERACTIONS.index("push")
    pull = INTERACTIONS.index("pull")
    f["prop_scores"][10:17, 0, push] = 1
    f["prop_scores"][17:24, 1, push] = 1
    f["prop_scores"][253:267, 0, push] = 1
    assert not _bit(classify(f), "push").any()
    f["prop_scores"][340:370, 0, push] = 1
    f["prop_scores"][340:370, 1, pull] = 1
    y = classify(f)
    assert _bit(y, "push")[350] and _bit(y, "pull")[350]


@pytest.mark.parametrize("gaps", [[4], [713], np.arange(8, 720, 9)])
def test_interrupted_contacts_never_gain_centers(gaps):
    m = control_motion("push")
    full, _ = _scan(m)
    m.xyz[gaps, m.props[0]] = np.nan
    partial, _ = _scan(m)
    assert partial["prop_incomplete"].any()
    assert partial["hoi_proposal"][partial["prop_incomplete"]].all()
    assert not partial["interaction_observed"][partial["prop_incomplete"]].any()
    assert partial["asset_review"][partial["prop_incomplete"]].all()
    assert not (flat_mask(partial) & (full["interaction_bits"] != 0)).any()
    assert not center_mask(partial, flat_mask(partial), constant_plane=True).any()


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_bimanual_squat_review_cost_remains_visible(fps):
    m = control_motion("squat_reach", fps)
    f, _ = _scan(m)
    assert f["paired_reach"].any() and not f["v4_seat"].any()
    with_v = {**f, **classify(f, variant="fusion")}
    without = {**f, **classify(f, variant="fusion-no-V")}

    def centers(cache):
        return int(center_mask(cache, flat_mask(cache), constant_plane=True).sum())

    assert 0 < centers(with_v) < centers(without)
    assert not with_v["interaction_observed"].any() and not with_v["interaction_bits"].any()
    assert with_v["asset_review"].any() and not without["asset_review"].any()


def test_mime_and_real_push_share_human_motion_but_missing_is_not_negative():
    m = control_motion("mime")
    a, e = _scan(m)
    b, _ = _scan(control_motion("push"))
    for field in ("sites", "active", "support", "dynamic", "terrain"):
        np.testing.assert_equal(a[field], b[field])
    assert not a["interaction_bits"].any() and not a["interaction_observed"].any()
    assert a["asset_review"].any() and a["hoi_proposal"].any()
    assert _bit(b, "push").any() and b["interaction_observed"].all()
    assert all(x["interaction"] == ["unknown"] for x in e["scene_intervals"])
    c, _ = _scan(control_motion("static"))
    assert not c["asset_review"].any() and not c["interaction_observed"].any()
    assert flat_mask(c).any()
    d, _ = _scan(control_motion("ground_hands"))
    assert d["policy_review"].all() and not d["interaction_bits"].any()
    assert not d["asset_review"].any()


def test_new_cache_is_safe_to_replay_and_all_fields_are_paired():
    m = control_motion("push", 60)
    f, e = _scan(m)
    assert all(isinstance(x, np.ndarray) and x.dtype.kind != "O" for x in f.values())
    encode(e)
    stream = BytesIO()
    np.savez_compressed(stream, **f)
    stream.seek(0)
    with np.load(stream, allow_pickle=False) as data:
        g = dict(data)
    assert len(VARIANTS) == 5 and len(set(B_VARIANTS + B_ABLATIONS)) == 18
    for variant in B_VARIANTS + B_ABLATIONS:
        for k, v in classify(g, variant=variant).items():
            assert v.shape == m.frames.shape
            np.testing.assert_equal(v, classify(f, variant=variant)[k])


def test_orientation_and_constant_height_are_irrelevant():
    for case in ("push", "stairs", "rear_seat", "slide"):
        m = control_motion(case, 60)
        f, _ = _scan(m)
        rot = Rotation.from_euler("z", 73, degrees=True).as_matrix()
        y = replace(m, xyz=m.xyz @ rot.T + [0, 0, 4.3], world=rot @ m.world, raw=None)
        g, _ = _scan(y)
        for key in (
            "support",
            "asset_review",
            "terrain",
            "interaction_bits",
            "v4_kinematic",
            "slide_review",
        ):
            np.testing.assert_equal(f[key], g[key])
        np.testing.assert_allclose(f["static_margin"], g["static_margin"], atol=1e-11)


def test_control_table_preserves_the_paired_denominator():
    columns = ("G", "HOI_v4", "fusion")
    table = control_rows((30,), columns)
    assert len(table) == len(CASES) * len(columns)
    assert all(r["authority"] == "regression_only" for r in table)
    assert all(r["centers"] <= r["flat"] <= r["samples"] for r in table)
    for case in CASES:
        part = [r for r in table if r["case"] == case]
        assert len({row["source_sha256"] for row in part}) == 1
        assert {row["variant"] for row in part} == set(columns)
    encode(table)


def test_platform_context_and_constant_height_candidates_coexist():
    m = control_motion("stairs")
    f, _ = _scan(m)
    z = {**f, **classify(f, variant="fusion")}
    meta = dict(m.metadata(), family="control", split="development", difficulty="control")
    rows = build_views(meta, z)
    terrain = [r for r in rows if r["view"] == "terrain_candidate"]
    high = [r for r in rows if r["view"] == "flat_candidate" and r["translation_z_m"] < -0.15]
    assert len(terrain) == 1 and len(high) == 1
    a, b = terrain[0]["core"]
    assert a <= high[0]["start"] < high[0]["end"] <= b
    from motionclean.training import adapt

    assert "center_start" not in high[0] and next(adapt(high))["center_start"] is not None
    assert high[0]["translation_z_m"] == pytest.approx(-0.18)


def test_disabled_modules_cannot_claim_dynamic_or_object_observations():
    m = control_motion("push")
    f, e = _scan(m)
    for variant in ("G", "S", "HOI_kin"):
        z = {**f, **classify(f, variant=variant)}
        rows = scene_intervals(z, e["assets"])
        assert all(row["interaction"] == ["unknown"] for row in rows)
        assert all(row["dynamic_n"] == 0 and row["force_residual_p95"] is None for row in rows)
        if variant == "HOI_kin":
            assert all(
                row["legacy_baseline"] and row["reason"] == "document_filter_no_hit" for row in rows
            )


def test_unusable_known_box_and_per_frame_quality_list():
    m = control_motion("push")
    index = m.props[0]
    m.xyz[:, index + 1 : index + 9] = m.xyz[:, index + 1 : index + 2]
    quality = [0] * len(m.frames)
    quality[220] = 2
    f, _ = scene_scan(m, quality)
    assert not f["interaction_observed"].any()
    assert f["asset_review"][f["span"] >= 0].all()
    assert f["span"][220] == -1 and f["support"][220] == 0
