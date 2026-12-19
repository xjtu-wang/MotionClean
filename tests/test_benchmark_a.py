import numpy as np
import pytest

from motionclean.benchmark_a import METHODS, _challenge, intervention_window, observations
from motionclean.build_views import Windows
from motionclean.compare import event_score, events_cost, paired_ci


def record(j, action="invalidate", part="RightKnee"):
    return dict(start=j, end=j + 1, peak=j, action=action, reason="local_rotation", part=part, score=2.0)


def test_event_cost_and_part_are_independent(clean):
    truth = dict(record(150, part="LeftHand"), kind="wrist", matching="peak")
    w = Windows(30, 60, 15)
    wrong = event_score(clean, truth, [record(150)], windows=w)
    assert wrong["matches"] == 1 and wrong["same_part"] == wrong["strict"] == 0
    r = event_score(clean, truth, [record(110)], windows=w)
    assert (r["guarded_leak_s"], r["unsafe_centers"], r["excess_lost_centers"]) == (0, 40, 30)
    both = event_score(
        clean, truth, [record(150, action="cut"), record(150, action="review")], windows=w
    )
    assert both["unsafe_centers"] == 0 and both["direct_unsafe"] == 1
    assert both["review_cost_centers"] == 1
    assert event_score(clean, truth, [truth], [truth], windows=w)["new_hit"] == 0
    assert event_score(clean, truth, [truth], [], windows=w)["strict"] == 1


def test_cost_partitions_and_short_tail(clean):
    w = Windows(30, 60, 15)
    d = events_cost(clean, [record(180, "cut")], w)
    assert d["center_s"] == pytest.approx(120 * clean.dt)
    assert d["cut_or_level_guard_s"] == pytest.approx(120 * clean.dt)
    d = events_cost(
        clean, [record(89, "cut"), record(150), record(150, "review"), record(200, "review")], w
    )
    assert d["short_s"] == pytest.approx((89 + 61 + 49) * clean.dt)
    assert (d["invalid_n"], d["review_n"]) == (1, 1)
    assert sum(
        d[k] for k in ("direct_s", "review_s", "policy_s", "short_s", "after_1s_s")
    ) == pytest.approx(d["source_s"])
    assert d["segment_guard_s"] + d["cut_or_level_guard_s"] + d["center_s"] == pytest.approx(d["kept_s"])


def test_interventions_are_fresh_and_skeleton_consistent(original):
    before = original.xyz.copy()
    m, j = intervention_window(original, "synthetic", 20261219)
    a, _ = observations(m, {})
    assert tuple(a) == METHODS and len(set(METHODS)) == 47
    for k in ("jitter", "twist", "pulse15", "hidden6", "drop3", "fill6"):
        x, key = _challenge(m, k, 777, j)
        assert key["start"] == m.frames[j] and x.raw is None
        for i, node in enumerate(x.nodes):
            if node.parent < 0:
                continue
            target = x.xyz[:, node.parent] + x.world[:, node.parent] @ (np.array(node.offset) * x.scale)
            np.testing.assert_allclose(x.xyz[:, i], target, atol=1e-8)
    np.testing.assert_array_equal(original.xyz, before)
    np.testing.assert_array_equal(m.frames, original.frames)


def test_bootstrap_preserves_take_level_vectors():
    assert paired_ci([], 2)["delta"] is None
    assert paired_ci([5], 4)["hi"] is None
    r = paired_ci([(1, 4), (-1, -4), (0, 0)], 3)
    np.testing.assert_array_equal(r["delta"], [0, 0])
    assert r["hi"][0] * 4 == r["hi"][1]


def test_summary_budget_frontier_and_bootstrap_are_paired():
    from motionclean.score_a import bootstrap_delta, budgets

    points = {
        m: dict(center_loss_proxy=loss, review_rate=r, new_recall=v, unsafe_centers_s=1.0)
        for m, loss, r, v in [
            ("A1", 0, 0, 0.7),
            ("A3", 0.04, 0.03, 0.9),
            ("rawclean", 0.001, 0.1, 0.95),
            ("fusion", 0.005, 0.001, 0.8),
        ]
    }
    matches = [
        r
        for r in budgets(points, list(points))
        if r["center_loss_cap"] == 0.005 and r["review_cap"] == 0.01
    ]
    assert [r["method"] for r in matches] == ["A1", None, "fusion"]
    values = np.array([[[1, 0], [-1, 0]], [[3, 4], [-3, -4]]])
    mid, lo, hi = bootstrap_delta(values, 5)
    np.testing.assert_array_equal(mid[0], -mid[1])
    np.testing.assert_array_equal(hi[0], -lo[1])


@pytest.mark.parametrize("digits,limit", [(None, 1e-12), (5, 1.1e-5), (4, 1.1e-4)])
def test_original_channel_order_round_trip(clean, digits, limit):
    from motionclean.benchmark_a import round_trip

    x, key = _challenge(clean, "fill6", 0, 135)
    observed, bound = round_trip(x, 135, 141, digits)
    assert bound < limit and observed.raw is None
    np.testing.assert_array_equal(observed.xyz[:135], x.xyz[:135])
    np.testing.assert_array_equal(observed.xyz[141:], x.xyz[141:])
    assert key["action"] == "invalidate"
