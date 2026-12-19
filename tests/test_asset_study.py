import numpy as np
import pytest

from motionclean.asset_study import (
    _centers,
    _pad,
    _replay,
    aggregate,
    diagnose,
    far_object,
    near_box,
    review_curve,
)
from motionclean.counterfactual import hide_props
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig, classify, scene_scan


def get(case, fps=60):
    m = control_motion(case, fps)
    f, _ = scene_scan(m, np.zeros(len(m.time), int))
    return m, f


@pytest.mark.parametrize("case", ("carry", "push", "lag", "remote", "pull", "table_hands"))
def test_erase_only_props_and_verify_full_replay(case):
    m, f = get(case)
    cfg = SceneConfig()
    a = hide_props(m)
    replay = _replay(a, f, cfg)
    other, _ = scene_scan(a, f["quality"], cfg, cut_edges=f["cut_edges"])
    ref = {**other, **classify(other, cfg, "fusion")}
    assert np.array_equal(_centers(replay), _centers(ref))
    np.testing.assert_array_equal(far_object(m).xyz[:, m.human], m.xyz[:, m.human])
    row = diagnose(m, case, f, cfg)
    methods = {r["arm"]: r for r in row["arms"]}
    assert row["confirmed_empty"] is None
    assert methods["default"]["kept_s"] >= methods["guard35"]["kept_s"]
    assert methods["default"]["gained_n"] == methods["default"]["gained_unknown_n"]
    if case in ("push", "carry"):
        assert methods["default"]["lost_remote_s"] > 0
        assert methods["default"]["tracked_exposure_s"] < methods["no_V"]["tracked_exposure_s"]
        assert methods["no_V"]["uncovered_remote_s"] == 0


def test_no_object_no_false_remote_or_label():
    m, f = get("squat_reach")
    res = diagnose(m, "x", f, SceneConfig())
    assert res["observation"] == "missing" and res["budget"] == []
    assert all(r["lost_remote_s"] is None and r["tracked_exposure_s"] is None for r in res["arms"])
    assert res["stances"]
    candidates = {r["arm"]: r for r in res["arms"]}
    assert candidates["stance"]["kept_s"] > candidates["default"]["kept_s"]
    rows = list(
        aggregate(
            [
                dict(
                    rate=60,
                    split="development",
                    difficulty="low",
                    family="toy",
                    status="passed",
                    parent_take="toy",
                    **res,
                )
            ]
        )
    )
    assert len(rows) == 4 * len(candidates)
    assert all(r["paired_vs_random_s"] is None for r in rows)


def test_same_budget_without_using_proxy_labels_or_crossing_cuts():
    slots = np.zeros(600, bool)
    slots[100:500] = True
    risk = np.zeros_like(slots)
    risk[250:260] = True
    z = list(review_curve("uid", slots, risk, risk, 1 / 120))
    y = list(review_curve("uid", slots, ~risk, risk, 1 / 120))
    assert [a["review"] for a in z] == [a["review"] for a in y]
    for r in z:
        assert r["review"] == round(r["fraction"] * slots.sum())
        assert r["protected_s"] + r["residual_s"] == pytest.approx(r["reference_s"])
        assert r["random_expected_s"] == pytest.approx(r["review"] * r["reference_s"] / r["centers"])
    assert z[4]["paired_advantage_s"] > 0 and z[-1]["residual_s"] == 0
    f = dict(dt=0.01, span=np.repeat([0, 1], 300))
    assert not _pad(f, risk, 2.0)[300:].any()


def test_constructed_box_requires_clearance_and_coherent_motion():
    m, f = get("carry")
    palms = f["kinds"] == "palm"
    x = f["sites"].copy()
    x[:, palms, 0] = 0.8 + 0.2 * m.time[:, None]
    x[:, palms, 1] = [0.2, -0.2]
    x[:, palms, 2] = 1.0
    good = {**f, "sites": x, "plane": np.zeros(len(m.time))}
    assert near_box(m, good, 0, 300).all()
    bad = {**good, "plane": np.ones(len(m.time))}
    assert not near_box(m, bad, 0, 300).any()
    x[:, palms, 0] = 2.0
    assert not near_box(m, good, 0, 300).any()


def test_equal_score_randomization_has_exact_expectation():
    from motionclean.asset_study import tie_expectation

    x = np.array([0, 1, 1, 1, 2, 3])
    y = np.array([True, True, True, False, False, True])
    assert tie_expectation(x, y, 3) == pytest.approx(1 + 2 / 3)
    assert tie_expectation(x, y, 6) == 4
    assert tie_expectation(x, y, 0) == 0
    assert tie_expectation(np.ones(6), y, 3) == 2
