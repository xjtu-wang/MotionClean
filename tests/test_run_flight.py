from dataclasses import replace

import numpy as np
import pytest

from motionclean.dynamics import G
from motionclean.run_audit import empty_evidence, ledger, obstruction_rows
from motionclean.run_controls import measure, prescription
from motionclean.run_flight import arc_fit, episode_features, gap_runs, replay_arms, trace
from motionclean.scene_controls import control_motion


@pytest.mark.parametrize("steps", range(3, 12))
def test_exact_first_and_last_false_conflicts_on_analytic_arc(steps):
    r = measure(0.033333, steps, 7, 1.0)
    assert r["air"] == steps - 1 and r["sg_fail"] == r["touches_support"] == 2
    assert r["sg_fail_inside"] == r["sg_support_fail"] == 0
    assert r["short_fail"] == 0 and r["fit_pass"] == 1 and r["rel"] == 0
    assert r["sg_first"] == r["sg_last"]
    if steps == 6:
        assert r["sg_first"] == pytest.approx(0.265306)


@pytest.mark.parametrize("fraction", [0, 0.5, 1, 1.5])
def test_fixed_g_arc_error_is_relative_to_hover_and_frame_invariant(fraction):
    t, p, flight = prescription(0.033333, 6, 7, fraction)
    rms, az, normalized = arc_fit(p[flight], t[1] - t[0])
    assert az == pytest.approx(-G * fraction)
    assert normalized == pytest.approx(abs(1 - fraction))
    p[:, [1, 0]] = p[:, [0, 1]]
    p += np.array([1.0, 2.0, 1.2]) + t[:, None] * [0.4, 0.2, 2.0]
    np.testing.assert_allclose(arc_fit(p[flight], 0.033333), (rms, az, normalized), atol=1e-10)


def test_no_fit_across_missing_or_nonpositive_measurements():
    for p, dt in [(np.zeros((2, 3)), 0.02), (np.zeros((3, 3)), 0), (np.full((3, 3), np.nan), 0.01)]:
        with pytest.raises(ValueError):
            arc_fit(p, dt)


def test_touching_cuts_are_not_negative_duration_gaps():
    valid = np.array([1, 1, 1, 0, 0, 1, 0], bool)
    cuts = np.array([0, 1, 0, 0, 1, 0, 0], bool)
    assert list(gap_runs(valid, cuts)) == [(0, 1, 1, 3, True), (1, 3, 5, 6, True)]


@pytest.mark.parametrize(
    "name", ["static", "ballistic", "hover", "jump_up", "stairs", "alternating_lift"]
)
def test_every_frame_is_traced_and_nonforce_policy_stays_in_force(name):
    t = trace(control_motion(name, 30))
    before = t.keep.copy()
    ev = list(episode_features(t))
    info = ledger(t, ev, list(obstruction_rows(t)))
    assert empty_evidence(t)["frames"] == info["empty"]
    arms = replay_arms(t, ev)
    for kind, y in arms.items():
        if kind not in ("toe", "screened", "heel"):
            assert not (before & ~y).any()
            assert not (y & ~before & ~t.schedule.gate).any()
    np.testing.assert_array_equal(before, t.keep)
    if name != "stairs":
        np.testing.assert_array_equal(arms["arc_anchored"], before)


def test_episode_does_not_cross_a_cut_or_assume_missing_heel_is_low():
    t = trace(control_motion("static", 30))
    a, b = 73, 81
    on = t.contact.copy()
    on[a:b] = False
    side = np.ones_like(t.side)
    side[b:] = 2
    z = np.zeros_like(t.low)
    z[a:b] = 0.04
    gap = replace(t, contact=on, side=side, low=z)
    picked = [e for e in episode_features(gap) if a <= e["start"] < b]
    assert len(picked) == 1 and picked[0]["opposite"] and picked[0]["core_n"] == 8
    cut = gap.cuts.copy()
    cut[a + 3] = True
    broken = replace(gap, x=dict(gap.x, cuts=cut))
    episodes = [e for e in episode_features(broken) if a <= e["start"] < b]
    assert len(episodes) == 2 and not any(e["opposite"] or e["bounded"] for e in episodes)
    z[a + 3] = np.nan
    hit = next(e for e in episode_features(gap) if e["start"] == a)
    assert hit["regions"] == -1 and hit["core_n"] == 0 and not hit["arc_review"]
