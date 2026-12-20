"""No private recordings, policy, or retargeter required."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from motionclean.dynamics import G
from motionclean.gait_tolerance import (
    Budget,
    Review,
    complete_contact,
    cone_distance,
    contiguous,
    exposure,
    grid,
    measures,
    persist,
)
from motionclean.tolerance_segments import tests as segment_decisions
from motionclean.tolerance_segments import witnesses
from motionclean.tolerance_study import STATS, stat
from motionclean.tolerance_verify import pressure_check


def trial(n=11):
    return SimpleNamespace(
        keep=np.zeros(n, bool),
        cuts=np.zeros(n, bool),
        contact=np.zeros(n, bool),
        com=np.zeros((n, 3)),
        z=np.zeros((n, 4)),
        low=np.full(n, 0.025),
        f=dict(dt=1 / 30, plane=np.zeros(n), quality=np.zeros(n, int), valid=np.ones(n, bool)),
    )


def test_independent_grid():
    params = list(grid())
    assert len({v.name for v in params}) == 540
    for x in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            Budget(5, 10, x, 50)


def test_cap_and_cone_vs_scalar_optimizer():
    rng = np.random.default_rng(9400)
    q = rng.normal(size=(60, 3))
    cap = rng.uniform(0, 3, len(q))
    cap[::5] = 0
    for mu in (0.0, 0.6, 1.2):
        d = cone_distance(q, cap, mu)
        for v, h, expected in zip(q, cap, d, strict=True):

            def loss(z):
                return np.hypot(z - v[2], max(0, np.linalg.norm(v[:2]) - mu * z))

            result = minimize_scalar(loss, bounds=(0, h), method="bounded", options={"xatol": 1e-11})
            assert expected == pytest.approx(min(loss(0), loss(h), result.fun), abs=1e-7)
    with pytest.raises(ValueError):
        cone_distance(q, -cap)
    with pytest.raises(ValueError):
        cone_distance(q, cap, np.nan)


def test_dose_respects_both_sides_and_direction():
    rng = np.random.default_rng(7002)
    x = rng.random(23)
    c = rng.random(23) < 0.3
    ok = np.ones(23, bool)
    ok[[7, 17]] = False
    x[~ok] = 0
    ids = contiguous(c, ok)
    for w in (1, 2, 4, 11, 70):
        expected = np.zeros_like(x)
        for i in range(len(x)):
            for j in range(i + 1, min(i + w + 1, len(x) + 1)):
                if ids[j - 1] == ids[i]:
                    expected[i:j] = np.maximum(expected[i:j], x[i:j].sum())
        np.testing.assert_allclose(exposure(x, ids, w), expected, atol=1e-13)
        np.testing.assert_allclose(exposure(x[::-1], ids[::-1], w)[::-1], expected, atol=1e-13)
    with pytest.raises(ValueError):
        exposure(-x, ids, 7)


def test_ballistic_domain_and_sustained_load():
    t = trial()
    x = np.arange(len(t.com)) * t.f["dt"]
    t.com[:, 2] = 2.5 + G * x * (x[-1] - x) / 2
    f = measures(t, 10)
    np.testing.assert_allclose(f.centre_mm[1:-1], 0, atol=1e-10)
    assert not pressure_check(t, f).any()
    t.com[:] = 0
    f = measures(t, 10)
    assert np.isinf(f.centre_mm[[0, -1]]).all()
    assert f.centre_mm[5] == pytest.approx(G * 0.1**2 * 250)
    assert pressure_check(t, f)[1:-1].all()
    assert f.excess[5] == pytest.approx(0.86 * 4 / 30)
    t.contact[:] = True
    assert not pressure_check(t, f).any()
    t.low[::2] = 0.009
    assert np.max(measures(t, 10).residual[1:-1]) == 0
    assert np.max(measures(t, 10, support="sample").residual[1:-1]) == 1


@pytest.mark.parametrize("damage", ["cut", "quality", "missing", "plane"])
def test_no_gravity_or_contact_across_damage(damage):
    t = trial()
    t.low[4] = 0.003
    if damage == "missing":
        t.z[5, 2] = np.nan
    if damage == "quality":
        t.f["quality"][5] = 1
    if damage == "plane":
        t.f["plane"][5:] = 0.2
    if damage == "cut":
        t.cuts[5] = True
    f = measures(t, 10)
    assert (f.ids[4] != f.ids[5]) and f.cap[5] == 0
    assert np.isinf(f.centre_mm[4:6]).all()
    assert f.centre_mm[6] <= G * (1 / 30) ** 2 * 250 + 1.0e-10 or np.isinf(f.centre_mm[6])


def test_reopening_is_whole_and_cannot_recruit_neighbors():
    t = trial()
    y = np.array([0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0], bool)
    d = SimpleNamespace(masks=dict(incomplete=y, original=y), diagnostic=dict(incomplete=({}, {})))
    r = Review(t, d)
    reject = np.zeros_like(y)
    reject[3] = True
    np.testing.assert_array_equal(r.reopen(reject), [0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0])
    t.cuts[7] = True
    t.z[4, 2] = np.nan
    r = Review(t, d)
    np.testing.assert_array_equal(r.reopen(np.zeros_like(y)), y)
    t.cuts[:] = False
    t.z[:] = 0
    d.diagnostic["incomplete"][0]["future_terrain_flag"] = reject
    np.testing.assert_array_equal(
        Review(t, d).reopen(np.zeros_like(y)), [0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0]
    )


def test_joint_solution_may_remove_all_proposed_gaps():
    obs = dict(
        n=9, take="x", cuts=[], spans=dict(incomplete=[(0, 2), (3, 5), (7, 9)], practical=[(0, 9)])
    )
    local = {("x", 2, 3): 1.0, ("x", 5, 7): 3.0}
    assert segment_decisions(obs, "practical", 3, local).all()
    y = segment_decisions(obs, "practical", 3, local, {("x", 0, 9): 3.01})
    np.testing.assert_array_equal(y, [1, 1, 0, 1, 1, 0, 0, 1, 1])
    for invalid in (np.nan, np.inf, -np.inf, -1.0):
        np.testing.assert_array_equal(
            segment_decisions(obs, "practical", 3, local, {("x", 0, 9): invalid}), y
        )
        lp = dict(local)
        lp["x", 2, 3] = invalid
        assert not segment_decisions(obs, "practical", 3, lp)[2]
    with pytest.raises(KeyError):
        segment_decisions(obs, "practical", 3, local, {})
    obs["cuts"] = [2]
    with pytest.raises(ValueError):
        segment_decisions(obs, "practical", 3, local)
    source = dict(take="x", panel="gap", model="material", lo=2, hi=3, mix_mm=1, ref_mm=2, upper_mm=3)
    with pytest.raises(ValueError):
        witnesses([source, source], "gap")
    with pytest.raises(ValueError):
        witnesses([dict(source, upper_mm=np.nan)], "gap")


def test_new_long_is_counted_once():
    a = np.ones(61, bool)
    before = a.copy()
    before[30] = False
    c = np.zeros_like(a)
    m = dict(zip(STATS, stat(a, c, 0.033333, a, before, closed=True), strict=True))
    assert (m["new_long"], m["carried"], m["sustained"]) == (1, 60, 61)
    with pytest.raises(ValueError):
        stat(before, c, 0.033333, a, a, closed=True)
    c[30] = True
    support = np.zeros_like(a)
    support[29] = True
    assert complete_contact(a, support, c).sum() == 30
    assert persist(a, c, 31).sum() == 31


def test_review_groups_respect_cuts_and_count_joint_gains():
    from scripts.build_tolerance_report import review_groups

    r = dict(take="run", dt=0.033333, n=180, cuts=[70, 140], spans=dict(fast=[[68, 70], [70, 140]]))
    expanded = np.ones(180, bool)
    base = expanded.copy()
    base[[1, 48, 49, 90, 145]] = False
    masks = {"run": dict(pressure0=base, practical_solved5=expanded)}
    rows = review_groups([r], masks, {("run", 0, 70): 3.2, ("run", 70, 140): 2.9})
    assert len(rows) == 2
    assert rows[0]["start"] == 70 and rows[0]["gain_sustained"] == 70
    assert rows[1]["intervals"] == "[1,2) [48,50)"
    assert rows[1]["gain_long"] == 70 and rows[1]["added"] == 3 and rows[1]["carried"] == 67
    assert rows[1]["gain_sustained"] == 0
    expanded[3] = False
    with pytest.raises(ValueError, match="non-nested"):
        review_groups([r], masks, {})
