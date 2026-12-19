import numpy as np
import pytest

from motionclean.foot_controls import heel_rock
from motionclean.heel_bridge import CONFIG, FEET, compare_frozen, force_inputs, propose, rescan
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig, classify, scene_scan
from motionclean.wrench_ablation import run_arms


def case(n=4):
    m = n + 4
    strict = np.ones(m, bool)
    strict[2:-2] = False
    return dict(
        toe=strict.copy(),
        screened=strict,
        heel=np.ones(m, bool),
        heel_dense=np.ones(m, bool),
        cuts=np.zeros(m, bool),
        offset=np.full((m, 2), 0.008),
        toe_offset=np.full((m, 2), 0.08),
        anchor=np.ones((m, 2), bool),
        on=np.ones((m, 2), bool),
    )


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 17])
def test_whole_and_caps(n):
    x = case(n)
    masks, episodes = propose(x)
    assert masks["bridge"].all() and masks["same_side"].all()
    for cap in (1, 2, 4):
        assert masks[f"limit{cap}"].all() == (n <= cap)
    assert len(episodes) == 1 and episodes[0]["frames"] == n
    assert not x["screened"][2:-2].any()


@pytest.mark.parametrize("k", ("toe_offset", "offset", "on", "anchor", "heel_dense", "cuts", "screened"))
def test_one_failure_rejects_the_entire_episode(k):
    x = case()
    if k == "toe_offset":
        x[k][3, 0] = -0.02001
    elif k == "offset":
        x[k][4, 1] = np.nan
    elif k == "screened":
        x[k][1] = False
    elif k == "cuts":
        x[k][3] = True
    else:
        x[k][4] = False
    y, _ = propose(x)
    np.testing.assert_array_equal(y["bridge"], x["screened"])


def test_same_near_side_and_same_anchor_side_are_distinct():
    x = case()
    x["anchor"][2:4, 0] = False
    x["anchor"][4:6, 1] = False
    y, _ = propose(x)
    assert y["bridge"].all() and not y["same_side"][2:6].any()
    x["on"] = x["anchor"].copy()
    y, _ = propose(x)
    assert not y["bridge"][2:6].any() and y["no_common"].all()


@pytest.mark.parametrize("pos", (2, 3, 5, 6))
def test_boundaries_never_rejoin_through_a_cut_or_level_change(pos):
    x = case()
    x["cuts"][pos] = True
    y, _ = propose(x)
    assert not y["bridge"][2:6].any()


def test_strict_is_preserved_even_when_parents_are_not_nested():
    x = case()
    x["heel"][0] = False
    x["toe"][3] = True
    y, _ = propose(x)
    np.testing.assert_array_equal(y["bridge"], x["screened"])
    assert y["bridge"][0] and not y["bridge"][3]
    with pytest.raises(ValueError):
        propose(dict(x, anchor=x["anchor"].astype(float)))


@pytest.mark.parametrize(
    "name", ("squat", "jump_up", "ballistic", "static", "hover", "alternating_lift")
)
def test_derived_force_arms_match_full_reference_and_both_schedules(name):
    m = control_motion(name, 30)
    f, _ = rescan(m)
    raw, _ = scene_scan(m, f["quality"], SceneConfig(), cut_edges=f["cut_edges"])
    raw.update(classify(raw, SceneConfig(), "fusion"))
    frozen = run_arms(m, raw, SceneConfig(), priors=("reference",), sweep=False)
    checked = run_arms(m, f, CONFIG, priors=("reference",), sweep=False)
    x = force_inputs(m, f)
    compare_frozen(x, frozen)
    y, _ = propose(x)
    for foot in FEET:
        np.testing.assert_array_equal(y[foot], checked.masks["reference", foot, "source", "force"])
    assert not (y["bridge"] & ~y["screened"]).any()


def test_calibration_tilt_can_hide_eighteen_millimeters_without_changing_probe_pose():
    before = None
    for tilt in (False, True):
        m, _, z = heel_rock(30, 0.12, 8, 0.018, tilted=tilt)
        f, hover = rescan(m)
        x = force_inputs(m, f)
        y, _ = propose(x)
        assert z[90] == pytest.approx(0.018)
        assert not hover[90] and not y["toe"][90] and not y["screened"][90]
        assert y["bridge"][90] == y["limit4"][90] == tilt
        if tilt:
            np.testing.assert_allclose(m.xyz[70:111], before, atol=1e-12)
            assert abs(x["offset"][90, 0] - 0.00851) < 0.0001
        before = m.xyz[70:111].copy()
