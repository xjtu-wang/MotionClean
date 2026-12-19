from dataclasses import replace

import numpy as np
import pytest

from motionclean.benchmark_a import observations
from motionclean.quality_controls import clean_case, paired_warp, pulse_case


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_unrecorded_skip_and_lawful_rate_change_can_be_identical(fps):
    real, lost, key = paired_warp(fps)
    assert key["action"] == "cut" and key["kind"] == "hidden1"
    assert np.array_equal(real.frames, lost.frames)
    a = observations(replace(real, raw=None), {})[0]
    b = observations(lost, {})[0]
    assert a == b and any(e["reason"] == "suspected_skip" for e in a["fusion"])


@pytest.mark.parametrize(
    "name,rate",
    [
        ("smooth_reach", 60),
        ("constant_rate", 60),
        ("repeat_dance", 120),
        ("fast_kick", 30),
        ("alternating_lift", 60),
        ("demo_clean", 120),
    ],
)
def test_legitimate_motion_cost_and_signatures(name, rate):
    rows = {r["method"]: r for r in clean_case((name, rate))}
    assert rows["fusion"]["center_s"] == rows["A0"]["center_s"]
    assert rows["rawclean"]["center_s"] < rows["A0"]["center_s"]
    if name in ("constant_rate", "repeat_dance", "demo_clean"):
        assert rows["fusion-rotation"]["center_s"] < rows["fusion"]["center_s"]
    if name == "alternating_lift":
        assert rows["A1-pre-restart"]["review_s"] > 3
    if name == "smooth_reach":
        assert rows["raw-no-pace"]["center_s"] == rows["A0"]["center_s"]


def test_landing_and_b_cannot_hide_a_cost():
    rows = {r["method"]: r for r in clean_case(("ballistic", 30))}
    assert rows["A1"]["center_s"] < rows["A0"]["center_s"]
    assert rows["A1"]["joint_center_s"] == rows["A0"]["joint_center_s"]


def test_low_pulse_credit_separate_from_prior_blanket_review():
    rows = {r["method"]: r for r in pulse_case(60, 15)}
    assert rows["rawclean"]["unmodified_usable"] == 0
    assert not rows["A1"]["matches"]
    assert rows["fusion"]["same_cause"] == 1 and rows["fusion"]["unmodified_unsafe"] > 0
