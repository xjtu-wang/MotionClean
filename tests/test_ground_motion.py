"""Allow ground support without weakening checks for an external support."""

import pytest

from motionclean.ground_motion import evaluate
from motionclean.tolerance_controls import control


@pytest.mark.parametrize(
    "kind", ["ground_hands", "table_hands", "wall", "rear_seat", "jump_up", "hover", "carry"]
)
def test_support_kind(kind):
    m, zone, _ = control(("scene", kind, 30))
    y, _ = evaluate(m)
    assert (y[zone] == (kind == "ground_hands")).all()


def test_floor_pose_overlapping_scene_or_damage():
    import numpy as np

    from motionclean.ground_motion import posture_optional

    d = {"v4_review": np.array([False, True, False, False])}
    masks = {"posture": np.ones(4, bool), "quality": np.array([False, False, True, False])}
    y = np.array([False, False, False, True])
    np.testing.assert_array_equal(posture_optional(d, masks, y), [True, False, False, True])


def test_audit_preserves_baseline_and_is_monotone():
    import numpy as np

    from motionclean.ground_motion import audit

    m, zone, _ = control(("scene", "rear_seat", 30))
    runs = {key: (y, c) for key, y, c in audit(m)}
    for key, old in (("previous", True), ("current", False)):
        for got, expected in zip(runs[key], evaluate(m, legacy_posture=old)):
            np.testing.assert_array_equal(got, expected)
    assert runs["scene"][0][zone].all()
    for key, (y, _) in runs.items():
        if key != "previous":
            assert not (runs["current"][0] & ~y).any()
