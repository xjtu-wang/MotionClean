import numpy as np
import pytest

from motionclean.gap_review import inspect, opportunity, ordered
from motionclean.wrench_ablation import BASE, Trial


def fixture():
    base = np.ones(98, bool)
    base[40:42] = False
    ok = np.ones_like(base)
    z = ~ok
    d = dict(
        fusion=base,
        plane=np.zeros(len(base)),
        cut_edges=z,
        a_pass=ok,
        **{"fusion-no-D": ok},
        d_status=np.where(base, "solved", "flight_check"),
        dynamic=(~base).astype(float),
    )
    h = dict(
        gap=~base,
        eligible=ok,
        no_contact=~base,
        flight=z,
        angular=ok,
        heel_on=np.column_stack([~base, z]),
        heel_strict=np.column_stack([~base, z]),
        heel_stable=np.column_stack([~base, z]),
        heel_consensus=ok,
        heel_cop_consensus=z,
    )
    y = {BASE: base}
    for contact in ("heel", "screened"):
        for cadence in ("source", "dense", "fixed"):
            for metric in ("force", "wrench", "wrench_cop20"):
                y["reference", contact, cadence, metric] = ok.copy()
    return d, Trial(y, h, []), base.copy()


def test_whole_gap_qualification_requires_same_foot_and_every_frame():
    d, t, b = fixture()
    (r,) = inspect(d, t, b)
    assert r["tier"] == "stable_moment" and r["marginal_60"] == 98
    t.masks["reference", "screened", "dense", "wrench"][40] = False
    assert next(inspect(d, t, b))["tier"] == "stable"
    t.signals["heel_stable"][40] = [False, True]
    assert next(inspect(d, t, b))["tier"] == "screened"
    t.signals["heel_strict"][40] = [False, True]
    assert next(inspect(d, t, b))["tier"] == "nominal"
    t.signals["heel_on"][40] = [False, True]
    assert next(inspect(d, t, b))["tier"] == "observed_gap"


@pytest.mark.parametrize("where", [40, 41, 42])
def test_no_cut_or_plane_change_inside_or_abutting_review(where):
    d, t, b = fixture()
    d["cut_edges"] = d["cut_edges"].copy()
    d["cut_edges"][where] = True
    assert not list(inspect(d, t, b))
    d["cut_edges"][where] = False
    d["plane"][where:] = 0.06
    assert not list(inspect(d, t, b))


def test_coverage_budget_does_not_double_count_shared_flank_or_change_source():
    base = np.ones(101, bool)
    base[[33, 67]] = False
    original = base.copy()
    clips = {"s": (base, np.zeros_like(base))}
    items = [dict(take="s", start=i, end=i + 1, frames=1, left=33, right=33) for i in (67, 33)]
    assert ordered(items)[0]["start"] == 33
    scores = opportunity(clips, items)
    assert scores["coverage_60"] == scores["coverage_90"] == 101
    assert scores["fewer_clips"] == scores["possible_frames"] == 2
    np.testing.assert_array_equal(base, original)
    with pytest.raises(ValueError):
        opportunity(clips, items * 2)
