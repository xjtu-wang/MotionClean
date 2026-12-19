import numpy as np
import pytest

from motionclean.rawclean import Ledger, _jitter
from motionclean.run_quality import controls, decisions, edit, inject_trial, oscillations
from motionclean.scene_controls import control_motion


def test_injections_are_copies_and_hidden_drop_has_no_clock_cue():
    m = control_motion("static", 30)
    original = m.raw.copy()
    hidden = edit(m, 90, 0, "hidden1")
    assert hidden.clock_valid.all() and len(hidden.frames) == len(m.frames) - 1
    for k in ["raw", "xyz", "local", "world"]:
        np.testing.assert_array_equal(getattr(hidden, k), np.delete(getattr(m, k), 90, axis=0))
    for key, axis in [("root_up4", 2), ("root_side4", 0)]:
        x = edit(m, 90, 1, key)
        delta = x.xyz - m.xyz
        np.testing.assert_allclose(abs(delta[86:95, m.human, axis]), 0.004, atol=1e-12)
        np.testing.assert_allclose(np.delete(delta, axis, axis=2), 0, atol=1e-12)
    np.testing.assert_array_equal(m.raw, original)


def test_finite_thresholds_and_identical_default_replay_on_static_and_moving_controls():
    for k in ["flat_steps", "ballistic", "squat", "rear_seat"]:
        m = control_motion(k, 30)
        a, f = decisions(m, verify=True)
        assert not f.any() and set(a) >= {"base", "three", "no_jitter", "pred48"}
    with pytest.raises(ValueError):
        _jitter(Ledger(m, []), 0, np.zeros((5, 2, 3)), np.array(["a", "b"]), 1, amplitude=np.nan)


def test_spectral_evidence_names_the_correct_forearm_and_stops_at_barriers():
    m = edit(control_motion("static", 30), 90, 1, "arm15")
    q = np.zeros(len(m.frames), np.int8)
    cuts = np.zeros(len(q), bool)
    hits = oscillations(m, q, cuts)
    assert hits[90, 15] and not hits[:, 12].any()
    cuts[90] = True
    assert not oscillations(m, q, cuts)[90].any()
    cuts[90] = False
    q[93] = 2
    assert not oscillations(m, q, cuts)[90].any()
    assert not oscillations(control_motion("static", 60), np.zeros(360, int), np.zeros(360, bool)).any()


def test_small_study_is_paired_with_unmodified_controls():
    paired = inject_trial(control_motion("static", 30), 90, 0)
    assert len(paired) == 9
    assert paired[0]["peak_mm"] == 0 and paired[0]["augmented"] == 0
    assert paired[1]["peak_mm"] == ""
    assert all(d["peak_mm"] > 0 for d in paired[2:])
    assert paired[-1]["osc_target"] == 1
    subset = list(controls())
    assert len(subset) == 25 and {d["case"] for d in subset} >= {"stairs", "squat", "jump_up"}
