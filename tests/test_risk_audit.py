import numpy as np
import pytest

from motionclean.build_views import Windows, center_mask
from motionclean.quality_scan import features
from motionclean.risk_audit import exposure, flags, slip_policy
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import scene_scan


def test_exposure_counts_complete_windows():
    w = Windows(30, 60, 15)
    mask = np.zeros(360, bool)
    mask[150] = True
    valid = np.zeros_like(mask)
    valid[45:285] = True
    assert np.array_equal(np.flatnonzero(exposure(valid, mask, w)), np.arange(75, 196))
    with pytest.raises(ValueError, match="unsafe"):
        exposure(~valid, mask, w)


def test_exposure_keeps_opposite_side_of_a_cut_independent():
    m = control_motion("static", 60)
    cuts = np.zeros(len(m.time), bool)
    cuts[180] = True
    f, _ = scene_scan(m, np.zeros(len(cuts), np.int8), cut_edges=cuts)
    chosen = center_mask(f, np.ones_like(cuts))
    mask = np.zeros_like(cuts)
    mask[:180] = True
    assert np.array_equal(exposure(chosen, mask, Windows.from_seconds(m.dt)), chosen & mask)


def test_opposite_foot_sensitivity_retains_unrelated_events():
    m = control_motion("static", 60)
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    slip = dict(module="slip", start=40, end=130, part="LeftFoot", score=2)
    other = dict(module="jitter")
    _, remains, mask, fixed = slip_policy(f, [slip, other])
    assert np.array_equal(mask, fixed) and remains == [other]
    f["grounded"][:, f["sides"] == "Right"] = False
    _, remains, mask, fixed = slip_policy(f, [slip, other])
    assert not fixed.any() and remains == [slip, other]


@pytest.mark.parametrize("case", ["ballistic", "static", "ground_hands", "alternating_lift"])
def test_support_conditions_decompose_without_double_counting(case):
    m = control_motion(case, 60)
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    r = flags(f, features(m))
    assert np.array_equal(
        r["force_conflict"], r["force_conflict_no_contact"] | r["force_conflict_with_contact"]
    )
    assert not (r["force_conflict_no_contact"] & r["force_conflict_with_contact"]).any()
    if case == "ballistic":
        assert r["elevated_feet"].any()
    if case == "static":
        assert not r["low_hip"].any() and not r["braking"].any()
