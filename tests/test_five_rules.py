"""Regression checks for the offline five-rule policy."""

import numpy as np
import pytest

from motionclean.five_rules import RULES, classify, evaluate, sample
from motionclean.scene_controls import _motion
from motionclean.tolerance_controls import control


@pytest.mark.parametrize(
    "kind,keep",
    [
        ("wall", False),
        ("table_hands", False),
        ("ground_hands", True),
        ("rear_seat", False),
        ("jump_up", False),
        ("ballistic", True),
        ("hover", False),
        ("squat", True),
        ("push", False),
        ("pull", False),
        ("carry", False),
        ("slide", False),
    ],
)
def test_targets(kind, keep):
    m, z, _ = control(("scene", kind, 30))
    y, _, flags = evaluate(m)
    assert tuple(flags) == RULES
    np.testing.assert_array_equal(y, ~np.logical_or.reduce(list(flags.values())))
    assert (y[z] == keep).all()


@pytest.mark.parametrize("kind", ["wall", "table_hands"])
def test_untracked_static_brace(kind):
    m, z, _ = control(("scene", kind, 60))
    nodes = m.nodes[: max(m.human) + 1]
    u = _motion(m, nodes, m.raw[:, : sum(len(n.channels) for n in nodes)].copy(), 60)
    np.testing.assert_allclose(u.xyz[:, u.human], m.xyz[:, m.human])
    assert not u.props
    assert evaluate(u)[2]["object"][z].all()


def test_low_unknown_and_diagnostic_signals_cannot_segment():
    m, _, _ = control(("scene", "ground_hands", 30))
    d, events, f, _, _ = sample(m)
    d["plane"][:] = np.nan
    d["terrain"][:] = 0
    d["side"][:] = 4
    for n in ["low_knee", "low_pelvis", "asset_review", "policy_review"]:
        d[n][:] = True
    for n in ["posture", "tilt", "pair", "ground", "step", "roll"]:
        f[n][:] = True
    y, c, _ = classify(d, events, f)
    assert y.all() and not c[1:].any()


@pytest.mark.parametrize("gap,keep", [(3, True), (30, False), (150, False)])
def test_still(gap, keep):
    m, z, _ = control(("hold", "still", 30, gap, 2.0))
    assert (evaluate(m)[0][z] == keep).all()
