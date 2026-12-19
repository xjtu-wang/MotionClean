"""Document baseline, synthetic controls, missing inputs and isolation from v3."""

from dataclasses import replace

import numpy as np
import pytest

from motionclean.build_views import flat_mask
from motionclean.hoi_v4 import filename_semantics, legacy_features
from motionclean.scene_controls import control_motion, static_witness
from motionclean.scene_scan import classify, scene_scan


@pytest.mark.parametrize(
    "name",
    [
        "jump_high_50cm",
        "lift_chair",
        "carry_box",
        "chair_pick_up",
        "obstacles1_subject1",
        "stair_dance",
        "wave_arms_box",
        "jump_over_obstacle_no_hand_50cm",
    ],
)
def test_filename_needs_specific_support_context(name):
    assert filename_semantics(name) == ("filename", "")


@pytest.mark.parametrize(
    "name",
    ["sit_without_chair", "pretend_sitting_on_chair", "sitting_next_to_chair", "pretend_push_wall"],
)
def test_semantic_ambiguity_never_vetoes_static_input(name):
    m = replace(control_motion("static", 30), take=name)
    f, _ = scan(m)
    assert f["v4_semantic_ambiguous"].all() and not f["v4_semantic"].any()
    assert not classify(f, variant="fusion")["policy_review"].any()
    rear = replace(control_motion("rear_seat", 30), take=name)
    g, _ = scan(rear)
    assert classify(g, variant="fusion")["policy_review"][90]


@pytest.mark.parametrize(
    "name",
    [
        "jump_off_50cm",
        "sitOnChair.bvh",
        "jump_over_obstacle_50cm",
        "jump_onto_box",
        "walk_up_stairs",
        "carry_chair_upstairs",
        "walking_with_crutches",
        "lean_against_wall",
        "run_on_treadmill",
        "蹬墙起跳",
    ],
)
def test_filename_positive_pairs(name):
    assert filename_semantics(name)[1]


def scan(m, **kwargs):
    return scene_scan(m, np.zeros(len(m.frames), np.int8), **kwargs)


def test_filename_and_kinematics_do_not_share_labels():
    m = control_motion("static")
    assert filename_semantics(m.take) == ("opaque_filename", "")
    opaque, _ = scan(m)
    named, _ = scan(replace(m, take="walk_up_stairs"))
    assert not opaque["v4_semantic"].any() and named["v4_semantic"].all()
    for key in ("v4_kinematic", "support", "terrain", "plane", "interaction_bits", "asset_review"):
        np.testing.assert_equal(opaque[key], named[key])
    assert (classify(named, variant="HOI_sem")["support"] == 3).all()
    assert (classify(named, variant="HOI_kin")["support"] == 2).all()
    assert (classify(named, variant="HOI_v4")["support"] == 3).all()
    assert not classify(named, variant="fusion-no-sem")["policy_review"].any()
    assert classify(named, variant="fusion")["policy_review"].all()
    # No evidence of a specific object, even with a filename veto.
    assert not classify(named, variant="fusion")["interaction_bits"].any()


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_stationary_rear_seat_and_counterbalanced_squat(fps):
    for case in ("rear_seat", "squat"):
        m = control_motion(case, fps)
        f, e = scan(m)
        mid = 3 * fps
        assert f["v4_kinematic_available"].all()
        assert not f["v4_semantic"].any()
        assert not f["asset_review"].any()  # both wrists lowering is not a push
        assert flat_mask(f)[mid] and f["support"][mid] == 2
        witness = static_witness(m)
        assert witness["mass_variants"] == 16384
        assert witness["feet_force_only"] == pytest.approx(0)
        assert witness["seat_force_only"] == pytest.approx(0)
        assert witness["seat_known_static"] < 1e-8
        assert witness["wrong_height_without_geometry"] < 1e-8
        assert all(row["moment_residual"] is None for row in e["scene_intervals"])
        if case == "rear_seat":
            assert witness["com_y_bounds_m"][1] < -0.27
            assert witness["feet_known_static"] == pytest.approx(0.14261, abs=1e-4)
            assert f["static_margin"][mid] > 0 and f["v4_seat_core"][mid]
            assert f["v4_rear_margin"][mid] > 0.12
            assert f["v4_seat"].sum() - f["v4_seat_core"].sum() == fps
            assert classify(f, variant="HOI_v4")["support"][mid] == 3
            assert classify(f, variant="HOI_sem")["support"][mid] == 2
            assert classify(f, variant="fusion")["policy_review"][mid]
            assert not classify(f, variant="fusion-no-seat")["policy_review"][mid]
        else:
            assert witness["com_y_bounds_m"][0] > 0.045
            assert witness["feet_known_static"] < 1e-8
            assert f["static_margin"][mid] < 0 and not f["v4_seat"].any()
            assert not classify(f, variant="fusion")["policy_review"][mid]
    with pytest.raises(ValueError, match="stationary"):
        static_witness(control_motion("slide", fps))


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_level_changes_and_platform_followup(fps):
    for case in ("stairs", "flat_steps", "stairs_no_return", "jump_up"):
        m = control_motion(case, fps)
        f, e = scan(m)
        steps = e["hoi_v4"]["events"]
        if case == "flat_steps":
            assert not steps and not f["v4_kinematic"].any()
            assert (f["terrain"] == 1).all()
            continue
        assert (f["terrain"] == 2).any()
        if case == "jump_up":
            assert len(steps) == 1 and steps[0]["kind"] == "jump"
            assert steps[0]["acceleration_m_s2"] == pytest.approx(-9.81)
            assert not f["v4_step"].any() and f["v4_jump"].any()
            assert not classify(f, variant="fusion-no-jump")["v4_review"].any()
        else:
            assert len(steps) == (2 if case == "stairs" else 1)
            assert all(row["kind"] == "step" for row in steps)
            assert f["v4_step"].any() and not f["v4_jump"].any()
            assert not classify(f, variant="fusion-no-step")["v4_review"].any()
        if case == "stairs":
            assert all({p["side"] for p in r["landings"]} == {"Left", "Right"} for r in steps)
            assert all(r["core"][1] == r["landings"][-1]["frame"] for r in steps)
            assert f["v4_platform"][4 * fps]
            assert steps[0]["return_frame"] > 5 * fps
            assert classify(f, variant="G+v4")["policy_review"][4 * fps]
            fused = {**f, **classify(f, variant="fusion")}
            assert flat_mask(fused)[4 * fps]
            assert fused["terrain_proposal"][4 * fps]
            assert not classify(f, variant="fusion-no-platform")["terrain_proposal"][4 * fps]
            assert f["plane"][4 * fps] == pytest.approx(0.18)
        else:
            assert not f["v4_platform"].any()


def test_cut_cannot_leak_to_legacy_windows_or_pelvis_tracking():
    m = control_motion("stairs")
    split = round(2.0 / m.dt)
    f, _ = scan(m, cut_edges=[split])
    for a, b in ((0, split), (split, len(m.frames))):
        g, _ = scan(m.select(slice(a, b)))
        for key, value in g.items():
            if key.startswith("v4_") and value.ndim > 0:
                np.testing.assert_allclose(f[key][a:b], value, atol=1e-10, equal_nan=True)


def test_low_rate_irregular_clock_and_short_seat_abstain():
    low = replace(control_motion("rear_seat", 8), take="sit_on_chair")
    f, e = legacy_features(low, np.zeros(len(low.time), int))
    assert not f["v4_kinematic_available"].any() and f["v4_semantic"].all()
    assert e["annotation_source"] == "missing"
    m = control_motion("rear_seat")
    time = m.time.copy()
    time[300] += 0.10 * m.dt
    g, _ = legacy_features(replace(m, time=time), np.zeros(len(time), int))
    assert not g["v4_kinematic_available"].any()
    short = m.select(slice(300, 343))
    h, _ = legacy_features(short, np.zeros(len(short.time), int))
    assert h["v4_kinematic_available"].all() and not h["v4_seat"].any()
    # Wrist below the seat is an alternative support explanation.
    k = m.names.index("RightHand")
    m.xyz[:, k, 2] = 0
    z, _ = legacy_features(m, np.zeros(len(time), int))
    assert not z["v4_seat"].any()
