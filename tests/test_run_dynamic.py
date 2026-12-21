import numpy as np

from motionclean.run_dynamic import excursions, repeated_load


def test_impulses_require_one_uninterrupted_flight():
    q = np.zeros((6, 3))
    q[[0, -1], 2] = 2.35
    h = np.full(6, 0.035)
    contact = np.zeros(6, bool)
    ids = np.zeros(6, int)
    assert repeated_load(h, contact, q, ids).all()
    assert not repeated_load(h, contact, q, np.arange(6) // 3).any()
    assert not repeated_load(h, np.arange(6) == 2, q, ids).any()
    q[0] = 0
    assert not repeated_load(h, contact, q, ids).any()


def test_turn_does_not_cross_invalid_frame_or_cut():
    t = np.arange(-9, 10) / 30
    x = np.stack([np.minimum(t, 0), np.maximum(t, 0)], axis=1) * 2
    valid = np.ones(len(t), bool)
    cuts = np.zeros(len(t), bool)
    assert excursions(x, valid, cuts, 1 / 30)["turn"] == [(0, 19)]
    assert not excursions(x, valid, t == 0, 1 / 30)["turn"]
    assert not excursions(x, t != 0, cuts, 1 / 30)["turn"]


def test_short_gap_clock_and_large_demand():
    from motionclean.run_dynamic import brief_veto

    keep = np.r_[True, [False] * 9, True, [False] * 10, True]
    q = np.zeros((len(keep), 3))
    ids = np.ones(len(q))
    veto = brief_veto(keep, q, ids, 1 / 30, 0.30)
    assert not veto[1:10].any()
    assert veto[11:21].all()
    q[3, 2] = 2.35
    q[6:9, 1] = 0.4
    veto = brief_veto(keep, q, ids, 1 / 30, 0.30)
    assert veto[3] and veto[6:9].all()


def test_terrain_pocket_needs_two_sides():
    from motionclean.run_dynamic import terrain_pockets

    edge = np.array([0, 1, 0, 0, 1, 0], bool)
    np.testing.assert_array_equal(terrain_pockets(edge, edge & False, 1 / 30), [0, 0, 1, 1, 0, 0])


def test_long_slide_requires_uninterrupted_double_support():
    from motionclean.run_dynamic import sliding_windows

    xy = np.zeros((16, 4, 2))
    xy[:, :, 0] = np.arange(16)[:, None] * 0.01
    h = np.zeros((16, 4))
    foot = np.full(16, 3)
    ids = np.zeros(16, int)
    assert sliding_windows(xy, h, foot, ids, 1 / 30).all()
    assert not sliding_windows(xy, h, foot, np.arange(16) // 8, 1 / 30).any()
    foot[8] = 0
    assert not sliding_windows(xy, h, foot, ids, 1 / 30).any()
    foot[8] = 3
    xy[:, 2:] *= -1
    assert not sliding_windows(xy, h, foot, ids, 1 / 30).any()


def test_cycle_release_checks_every_sample_on_original_clock(monkeypatch):
    from types import SimpleNamespace

    from motionclean import run_dynamic
    from motionclean.gait_resolution import Closures

    previous = np.array([1, 0, 0, 1], bool)
    off = np.zeros(4, bool)
    allowed = ~off
    close = Closures(previous, off)
    review = SimpleNamespace(
        n=4,
        dt=1 / 30,
        connect=close,
        refit=close,
        fixed=off,
        fresh=dict(outside=allowed, missing=off),
        pre=dict(terrain=off),
        t=SimpleNamespace(cuts=off),
    )
    monkeypatch.setattr(run_dynamic, "proposals", lambda r: {"W300": r.unrestricted})
    assert run_dynamic.release_cycle(review, allowed, previous).all()
    deny_one = np.array([1, 1, 0, 1], bool)
    np.testing.assert_array_equal(run_dynamic.release_cycle(review, deny_one, previous), previous)
    review.fresh["missing"] = ~deny_one
    np.testing.assert_array_equal(run_dynamic.release_cycle(review, allowed, previous), previous)
    assert review.fresh["outside"].all()


def test_stance_requires_same_foot_load_and_clock():
    from types import SimpleNamespace

    from motionclean.run_dynamic import stance_pair

    t = SimpleNamespace(low=np.zeros(10), side=np.array([1, 1, 2, 2, 3, 1, 1, 4, 4, 0]))
    t.low[5] = 0.016
    f = SimpleNamespace(q=np.ones((10, 3)), ids=np.arange(10) >= 3)
    assert np.flatnonzero(stance_pair(t, f)).tolist() == [0, 1, 3, 4]
    f.q[0, 2] = -0.1
    f.q[3, 2] = 0
    assert not stance_pair(t, f).any()


def test_context_only_reopens_observed_gaps():
    from collections import defaultdict

    from motionclean.run_context import context

    old = np.array([1, 1, 0, 0, 0, 0, 1, 1], bool)
    n = len(old)
    d = defaultdict(lambda: np.zeros(n, bool))
    d.update(
        dt=1 / 30,
        ids=np.zeros(n, int),
        z=np.zeros((n, 4)),
        speed=np.zeros((n, 4)),
        q=np.zeros((n, 3)),
        side=np.ones(n, int),
        terrain=old.astype(int),
        reason=np.where(old, "keep", "terrain"),
        low=np.zeros(n),
        xy=np.zeros((n, 2)),
        one_sided_level=~old,
        scene=old.copy(),
        eligible=np.ones(n, bool),
        proposal_guard=np.ones(n, bool),
        safety=np.ones(n, bool),
    )
    assert context(d, old)["floor"].all()
    assert not context(d, old)["near"][2]
    d["terrain"][:] = 1
    d["reason"] = np.where(old, "keep", "nearby")
    assert context(d, old)["near"].all()
    d["speed"][:] = 2
    assert not context(d, old)["open"][2]
    d["speed"][:] = 0
    for key in ("cuts", "level_change", "asset_review", "p_stationary", "p_incline", "edge"):
        d[key][3] = True
        for y in context(d, old).values():
            np.testing.assert_array_equal(y, old)
        d[key][3] = False
    d["ids"][4:] = 1
    assert not context(d, old)["maximal"][4]


def test_only_brief_weak_limb_reversals_are_optional():
    from motionclean.run_context import mild_event

    event = dict(
        reason="direction_reversals", part="LeftFoot", action="review", score=1.3, start=1, end=3
    )
    assert mild_event(event, 1 / 30)
    for key, value in [("part", "Head"), ("action", "cut"), ("score", 1.7), ("end", 7)]:
        assert not mild_event({**event, key: value}, 1 / 30)
