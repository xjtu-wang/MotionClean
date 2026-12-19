from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motionclean.shallow_audit import cases, displacement_witnesses, make
from motionclean.shallow_audit import test_case as replay


@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("fps", [30, 60, 120])
def test_separate_shallow_step_from_a_full_shift_and_no_shift(direction, fps):
    def single(mm):
        return replay(("step", fps, 1, direction, mm, 0.64))[0]

    shallow = single(20)
    assert shallow["in_mixed"] > 0 and shallow["in_mixed"] == shallow["mixed_kept"]
    assert shallow["remaining_8"] == shallow["remaining_20"] == 0
    assert shallow["remaining_40"] == shallow["kept"] > 0
    assert single(80)["kept"] == 0
    flat = single(0)
    assert flat["remaining_8"] == flat["kept"] > 0


def test_slow_change_may_be_an_origin_shift_and_never_resolves_across_a_cut():
    m, region, _ = make(("drift", 30, 1, "flat_translation", 20, 1.14))
    j = np.flatnonzero(region)[len(np.flatnonzero(region)) // 2]
    assert displacement_witnesses(m, m.pieces())[8][region].all()
    assert not displacement_witnesses(m, m.pieces(cut_edges=[j]))[8].any()


def test_relative_displacement_ignores_yaw_and_offsets():
    m, _, _ = make(("step", 30, 1, "up", 30, 3.5))
    first = displacement_witnesses(m, m.pieces())
    rotation = Rotation.from_euler("z", 37, degrees=True).as_matrix()
    moved = replace(m, xyz=m.xyz @ rotation.T + [2, -1, 7])
    for k, v in displacement_witnesses(moved, moved.pieces()).items():
        np.testing.assert_array_equal(v, first[k])


def test_cases_and_screening_do_not_use_r2_decisions():
    assert len(set(cases())) == len(list(cases()))
    for case in [("step", 30, 1, "up", 10, 0.42), ("slope", 30, 8, "return", 5, 1.13)]:
        result = replay(case)
        assert len(result) == 3
        for r in result:
            assert r["gained"] == r["lost"] == 0
            assert r["kept"] == r["in_transfer"] > 0
            assert 0 <= r["remaining_8"] < r["kept"]
            assert r["remaining_8"] <= r["remaining_20"] <= r["remaining_40"]


@pytest.mark.parametrize("kind", ["alternating_lift", "squat", "static", "single_lift", "ballistic"])
def test_rise_without_both_feet_transport_does_not_vote(kind):
    m, _, _ = make(("negative", 30, 0, kind, 0, 0))
    assert not displacement_witnesses(m, m.pieces())[8].any()


def test_vertical_transfer_with_v4_veto_uses_the_same_policy_across_contacts():
    values = replay(("step", 30, 1, "up", 90, 0.64))
    assert len(values) == 3 and all(r["kept"] == 0 for r in values)
