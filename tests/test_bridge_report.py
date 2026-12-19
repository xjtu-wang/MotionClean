import numpy as np
import pytest

from motionclean.bridge_report import HIGHLIGHTS, reads, restrict, source_scores, summarize, transitions


def test_frame_conventions_and_training_are_separate():
    x = np.ones(30 + 60 + 61, bool)
    cuts = np.zeros_like(x)
    cuts[[30, 90]] = True
    r = summarize(x, cuts)
    assert r["clips"] == 3 and r["short"] == 1 and r["under_30"] == 0
    assert r["two_seconds"] == 61 and r["at_least_60"] == 121
    assert summarize(x, cuts, 1 / 30)["two_seconds"] == 121
    read = reads(x, cuts)
    assert read["strict"].centers.sum() == 57
    assert read["return"].centers.sum() == 145
    assert r["kept"] == len(x)


def test_multi_gap_gain_conserves_existing_and_new_frames():
    after = np.ones(72, bool)
    old = after.copy()
    old[[20, 41, 42]] = False
    edges = np.zeros_like(after)
    t = transitions(old, after, edges)
    assert t == dict(old_short_now_two=69, new_now_two=3, lost_from_two=0, old_clips_now_two=3)
    assert transitions(after, old, edges)["lost_from_two"] == 72
    witness = after.copy()
    witness[41] = False
    y = restrict(after, old, edges, witness)
    assert y[20] and not y[41:43].any()
    with pytest.raises(ValueError):
        restrict(old, after, edges, witness)


def test_window_touches_change_even_without_added_reference_frames():
    after = np.ones(120, bool)
    before = after.copy()
    before[59] = False
    flags = {"prior": np.arange(120) == 62}
    methods = dict.fromkeys(HIGHLIGHTS, after)
    methods["screened"] = before
    records = list(source_scores({}, methods, np.zeros_like(before), flags))
    risk = next(r for k, r in records if k == "risk" and r["arm"] == "bridge")
    assert risk["gained"] == 0 and risk["strict_gained_touch"] > 0
    train = next(
        r for k, r in records if k == "training" and r["arm"] == "bridge" and r["mode"] == "return"
    )
    assert train["old_start_touches_added"] > 0
    assert train["new_starts"] == 3


def test_random_segment_accounting():
    rng = np.random.default_rng(2)
    for _ in range(64):
        edges = rng.random(400) < 0.015
        a = rng.random(400) < 0.983
        b = rng.random(400) < 0.990
        tr = transitions(a, b, edges)
        delta = summarize(b, edges)["two_seconds"] - summarize(a, edges)["two_seconds"]
        assert delta == tr["old_short_now_two"] + tr["new_now_two"] - tr["lost_from_two"]
