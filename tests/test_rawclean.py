from dataclasses import replace

import numpy as np
import pytest

from motionclean.counterfactual import from_raw
from motionclean.evaluate import inject
from motionclean.kinematics import landmark_ids, length_scale, segment_distance
from motionclean.rawclean import inspect_raw, raw_events, raw_scan
from motionclean.tempo import pose_channels, survey


def test_location_and_cuts(clean, still):
    for kind, action in (("pulse", "invalidate"), ("step", "cut")):
        m, _ = inject(clean, kind, 112, start=120)
        for mode in ("rawclean", "raw_adaptive", "fusion"):
            a, _ = raw_scan(m, mode)
            hits = [e for e in a["events"] if e["start"] == 120 and e["action"] == action]
            assert hits
            if kind == "step":
                assert 120 in a["cut_edges"] and not a["invalid_frames"]
            else:
                assert a["invalid_frames"] == [120] and 121 not in a["cut_edges"]
    events = raw_events(inspect_raw(still))
    assert [e["action"] for e in events if e["module"] == "repeat"] == ["review"]
    assert not raw_scan(still, "fusion")[0]["mask"].any()


@pytest.mark.parametrize("mm", [15, 30])
def test_low_amplitude(still, mm):
    m = still.select(slice(None, None, 2))
    m = replace(m, dt=1 / 60, frames=np.arange(len(m.time)))
    x, _ = inject(m, "pulse", 101, start=90, severity=mm / 270)
    a, _ = raw_scan(x, "fusion")
    assert a["invalid_frames"] == [90]
    assert not a["cut_edges"]


def test_paired_shift_stays_paired_and_clock_control(clean):
    rel, q = pose_channels(clean)
    for d in (1, 3, 6):
        hidden, _ = inject(clean, "hidden" + str(d), 13, start=150)
        for w in (1, 3, 5):
            full = survey(rel, q, w, d)
            actual = survey(*pose_channels(hidden), w)
            for key in ("simple", "strict", "votes"):
                assert full[key][full["j"] == 150] == actual[key][actual["j"] == 150]
    t = clean.time.copy()
    t[95] -= 0.2 * clean.dt
    t[96] += 0.2 * clean.dt
    raw = inspect_raw(replace(clean, time=t, clock="measured"))
    assert any(e["reason"] == "nonuniform_clock_abstain" for e in raw["events"])
    assert not raw["metrics"]["votes1"].any()


def test_length_scale_degeneration_and_proximity(still):
    ids = landmark_ids(still)
    for scale, expect in ((0.25, 0.65), (1.0, 0.86 / 0.85), (2.0, 1.40)):
        assert length_scale(still.xyz[:, ids] * scale, still.valid) == pytest.approx(expect)
    still.xyz[:, ids[4]] = still.xyz[:, ids[3]]
    events = raw_events(inspect_raw(still))
    assert any(e["reason"] == "degenerate_segment" for e in events)
    assert all(e["action"] == "hint" for e in events if e["module"] == "proximity")
    a = np.zeros((2, 3))
    b = a + [1.0, 0.0, 0.0]
    c = np.array([[0.5, 1.0, 0.2], [0.5, 1.0, 0.0]])
    d = np.array([[0.5, -1.0, 0.2], [0.9, 1.0, 0.0]])
    np.testing.assert_allclose(segment_distance(a, b, c, d), [0.2, 1.0])


def test_jitter_and_direct_chain_cancellation(original):
    x = np.repeat(original.raw[:1], len(original.frames), axis=0)
    x[80:126, 1] = 0.004 * (-1.0) ** np.arange(46)
    m = from_raw(original, x)
    assert any(e["module"] == "jitter" for e in raw_events(inspect_raw(m)))
    # Zero the shoulder, elbow and wrist before applying exactly opposite
    # rotations. Recompute FK so the displacement veto sees real movement.
    x = np.repeat(original.raw[:1], len(original.frames), axis=0)
    x[:, 18:27] = 0
    x[80:130, 18] = (-1.0) ** np.arange(50) * np.rad2deg(0.04)
    x[80:130, 24] = -x[80:130, 18]
    out = raw_events(inspect_raw(from_raw(original, x)))
    assert any(e["module"] == "twist" and e["action"] == "invalidate" for e in out)


def test_boundaries_rebuild_window_statistics(original):
    x = original.raw.copy()
    x[145, 1] = 0.0
    x[180:, 2] += 0.27
    m = from_raw(original, x)
    for mode in ("rawclean", "raw_adaptive", "fusion"):
        full = raw_scan(m, mode)[0]
        assert 180 in full["cut_edges"]

        def secondary(a):
            return [
                (e["reason"], e["start"], e["end"], e["evidence"])
                for e in a["events"]
                if e["module"] in ("pace", "jitter", "twist", "floor", "penetration", "hover", "slip")
            ]

        left = raw_scan(m.select(slice(0, 180)), mode)[0]
        right = raw_scan(m.select(slice(180, None)), mode)[0]
        assert sorted(secondary(full)) == sorted(secondary(left) + secondary(right))
        assert all(not (e[3][0] < 180 < e[3][1]) for e in secondary(full))


def test_pace_recomputed_after_pulse(original):
    e = raw_events(inspect_raw(original))
    assert any(r["module"] == "pulse" and r["start"] == 145 for r in e)
    for r in e:
        if r["module"] in ("jitter", "twist", "pace", "floor", "hover", "penetration", "slip"):
            assert not r["evidence"][0] <= 145 < r["evidence"][1]


def test_only_human_channel_repetition_in_raw_and_derived(still, original):
    x = np.repeat(original.raw[:1], len(original.frames), axis=0)
    for sample in (still, from_raw(original, x)):
        assert any(
            e["module"] == "repeat" and e["action"] == "review" for e in raw_events(inspect_raw(sample))
        )
        assert np.all(raw_scan(sample, "fusion")[0]["mask"] == 0)


@pytest.mark.parametrize("n", [1, 3, 6])
def test_exact_reconstruction_is_record_only(original, n):
    data = np.repeat(original.raw[:1], len(original.frames), axis=0)
    for i in range(4, data.shape[1], 3):
        data[:, i] = 10 * np.sin((2.0 + i / 30.0) * original.time)
    clean = from_raw(original, data)
    x, _ = inject(clean, "fill" + str(n), 0, start=120)
    a, _ = raw_scan(x, "fusion")
    events = [e for e in a["events"] if e["module"] == "interp"]
    assert [(e["start"], e["end"], e["action"]) for e in events] == [(120, 120 + n, "hint")]


def test_real_cut_inside_oscillation_is_not_erased(original):
    from motionclean.benchmark_a import _challenge
    from motionclean.compare import event_score

    x = original.raw.copy()
    x[145, 1] = 0.0
    x[:, 0] = 0.74 * original.time
    m = from_raw(original, x)
    y, key = _challenge(m, "jitter", 0, 130)
    a, _ = raw_scan(y, "fusion")
    assert event_score(y, key, a["events"])["same_cause"] == 1
    y.xyz[148:, y.human, 0] += 0.27
    a, _ = raw_scan(y, "fusion")
    assert 148 in a["cut_edges"]
    for r in a["events"]:
        if r["module"] in ("twist", "jitter", "interp", "rescue"):
            assert not r["evidence"][0] < 148 < r["evidence"][1]


def test_natural_restart_versus_release(original):
    from motionclean.quality_scan import features, quality_scan

    x = np.repeat(original.raw[:1], len(original.time), axis=0)
    x[:90, 40] = np.arange(90) * 0.2
    x[90:220, 40] = x[89, 40]
    x[220:, 40] = x[89, 40] + np.arange(1, len(x) - 219) * 5.5
    f = features(from_raw(original, x))
    assert any(e["reason"] == "freeze_catchup" for e in quality_scan(f, confirm_restart=False)["events"])
    assert any(e["reason"] == "natural_restart_possible" for e in quality_scan(f)["events"])
    assert not (quality_scan(f)["mask"] > 0).any()
    x[220:, 40] = x[89, 40] + 5.5 + np.arange(len(x) - 220) * 0.2
    assert any(
        e["reason"] == "freeze_catchup" for e in quality_scan(features(from_raw(original, x)))["events"]
    )


def test_smooth_inflection_does_not_block_centers(clean):
    from motionclean.benchmark_a import observations
    from motionclean.compare import events_cost

    arms, _ = observations(clean, {})
    stats = {k: events_cost(clean, arms[k]) for k in ("fusion", "fusion-root", "fusion-rotation")}
    assert stats["fusion"]["center_s"] == stats["fusion-root"]["center_s"] == pytest.approx(2.0)
    assert stats["fusion-rotation"]["center_s"] < 0.2
