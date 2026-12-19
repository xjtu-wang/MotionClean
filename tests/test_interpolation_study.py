from dataclasses import replace

import numpy as np
import pytest

from motionclean.interpolation_study import ARMS, aggregate, fill, paired, score, signatures, sinusoid
from motionclean.kinematics import landmark_ids
from motionclean.quality_extras import constant_rotation_run
from motionclean.rawclean import Ledger


@pytest.mark.parametrize("method", ["slerp", "euler"])
def test_native_and_slerp_keep_their_own_center_controls(original, method):
    x = original.raw.copy()
    m = fill(original, method, 99, 6)
    np.testing.assert_array_equal(m.raw[:99], x[:99])
    np.testing.assert_array_equal(m.raw[105:], x[105:])
    np.testing.assert_array_equal(original.raw, x)
    a = signatures(m)
    assert a == signatures(replace(m, raw=None))
    assert (99, 105) in a["dual"]
    signs = np.ones_like(m.local)
    signs[::2] *= -1
    assert a == signatures(replace(m, local=m.local * signs))
    ledger = Ledger(m, [])
    constant_rotation_run(ledger, dict(m=m, rot=m.local[:, landmark_ids(m)]), 0, len(m.time), 1.05e-6)
    assert a["reference"] == {(e["start"], e["end"]) for e in ledger.events}


@pytest.mark.parametrize("rate", (30, 60))
def test_smooth_motion_can_match_both_channel_and_root_signatures(rate):
    m = sinusoid(rate)
    x = signatures(m)
    assert len(x["dual_root"]) == 7
    assert not x["asymmetric_root"]
    assert not x["asymmetric"]
    decision = {r["arm"]: r for r in score(m, None, x)}["dual_root"]
    assert decision["base_centers"] > 0 and decision["usable_centers"] == 0
    assert (
        decision["unsafe_centers"] == 0 and decision["excess_lost_centers"] == decision["base_centers"]
    )


def test_shared_controls_and_exported_denominators(original):
    data = list(paired(original, "fixture"))
    assert len(data) == 28 * len(ARMS)
    assert len({tuple(r["truth"]) for r in data if r["count"] == 1}) == 1
    assert all(r["unsafe_centers"] == 0 for r in data if r["exact"])
    rows = list(
        aggregate(
            [
                dict(
                    split="development",
                    rate=120,
                    family="toy",
                    difficulty="easy",
                    status="passed",
                    items=data,
                )
            ]
        )
    )
    assert len(rows) == len(data) * 4 and all(r["takes"] == 1 for r in rows)
    partial = original.select(np.r_[0:50, 51:160])
    with pytest.raises(ValueError, match="uniform"):
        signatures(partial)
    with pytest.raises(ValueError, match="invalid intervention"):
        fill(original, "euler", len(original.time) - 1, 3)


def test_channel_evidence_abstains_around_gimbal_lock():
    from motionclean.counterfactual import from_raw

    m = sinusoid(60)
    x = m.raw.copy()
    idx = landmark_ids(m)[1]
    middle = sum(len(p.channels) for p in m.nodes[:idx]) + 1
    x[30, middle] = 90
    info = {}
    signals = signatures(from_raw(m, x), info)
    assert info["singular_frames"] == 1
    assert all(not (a - 2 <= 30 <= b + 1) for a, b in signals["channel"])
    assert (60, 61) in signals["channel"]


@pytest.mark.parametrize("method", ["slerp", "euler"])
def test_nonhuman_prop_precision_is_never_modified(method):
    from motionclean.counterfactual import from_raw
    from motionclean.scene_controls import control_motion

    m = control_motion("push", 60)
    first = sum(len(node.channels) for node in m.nodes[: m.props[0]])
    raw = m.raw.copy()
    raw[80, first] = 1.526544
    m = from_raw(m, raw)
    changed = fill(m, method, 80, 3)
    np.testing.assert_array_equal(changed.raw[:, first:], m.raw[:, first:])
    np.testing.assert_array_equal(changed.xyz[:, m.props], m.xyz[:, m.props])
