import numpy as np
import pytest

from motionclean.dynamics import G
from motionclean.kinematics import com_prior
from motionclean.run_balance import batch_witness, connected
from motionclean.run_constraints import arc_errors, simulation
from motionclean.run_ik import exchange
from motionclean.run_mechanics import shape_error
from motionclean.run_phase_controls import control, evaluate, matched
from motionclean.run_phase_trials import ALL, probe, trace


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_ik_has_same_feet_and_independently_prescribed_force(fps):
    prior = None
    for profile, demand in (
        ("gravity", 0),
        ("uniform", 1),
        ("lateral", 0.30),
        ("cancel75", 0.75),
        ("cancel45", 0.45),
    ):
        m, air, height = exchange(fps, empty=4, profile=profile, sweep=0.07, reverse=True)
        n = 5 * (fps // 30) - 1
        assert air.sum() == n and (height[air] > 0).all()
        feet = m.xyz[:, [m.names.index(k + "Ankle_tip") for k in ("Left", "Right")]]
        if prior is not None:
            np.testing.assert_allclose(feet, prior, atol=1e-12, rtol=0)
        prior = feet.copy()
        f = np.diff(com_prior(m), n=2, axis=0) / (G * m.dt**2) + [0, 0, 1]
        load = np.linalg.norm(f[air[1:-1]], axis=1)
        assert load.max() == pytest.approx(demand, abs=1e-8)
        if profile.startswith("cancel"):
            assert np.linalg.norm(f[air[1:-1]].sum(0)) < 1e-8


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_regional_probe_and_whole_scan_agree(fps):
    m, focus, _ = exchange(fps, empty=3, height=0.024, sweep=0.03)
    t = trace(m)
    a, b = np.flatnonzero(focus)[[0, -1]]
    result, _ = evaluate(m, t)
    sub, _, _ = probe(m, t, int(a), int(b + 1), result)
    assert set(sub) == set(ALL)
    for key in ALL:
        np.testing.assert_array_equal(result[key][focus], sub[key][focus])
    for k, v in (
        ("sole3", "sole5"),
        ("sole5", "sole8"),
        ("sole8", "unloaded_attach"),
        ("rms14", "fit_restricted"),
    ):
        assert not (result[k] & ~result[v]).any()


def test_opposite_loads_defeat_mean_and_longer_arc_can_hide_local_error():
    rows = {(row["profile"], row["air"]): row for row in simulation(4) if not row["sigma_mm"]}
    for n in range(2, 6):
        assert rows["gravity", n]["rms14"] == rows["gravity", n]["curve10"] == 1
        assert rows["horizontal30", n]["curve10"] == rows["uniform", n]["curve10"] == 0
    for n in (2, 4):
        assert rows["cancel45", n]["quadratic"] == 1 and rows["cancel45", n]["rms14"] == 0
    assert rows["cancel45", 2]["curve10"] == 0 and rows["cancel45", 4]["curve10"] == 1
    with pytest.raises(ValueError):
        arc_errors(np.full((4, 3), np.nan), 1 / 30)


def test_transition_assumption_and_rolling_sole_each_have_low_clearance_counterexamples():
    def trial(h):
        records = matched((30, 2, h, 0.90, 0.03))
        return {r["profile"]: r for r in records}

    low, near, out = trial(0.009), trial(0.01999), trial(0.02017)
    assert low["uniform"]["unloaded_new"] and not low["uniform"]["sole5_new"]
    assert near["uniform"]["RE_new"] and not out["uniform"]["RE_full"]
    assert near["uniform"]["fit_edges_new"] and not near["uniform"]["fit_support_full"]
    assert near["cancel75"]["fit_restricted_new"] and not near["cancel75"]["rms14_full"]
    assert near["gravity"]["rms14_full"] and near["gravity"]["special"] == 0
    assert near["cancel75"]["special"] == 2


@pytest.mark.parametrize("name", ["up", "down"])
def test_real_height_difference_in_ik_versus_shared_plane_tolerance(name):
    low = control((name, 30, 0.0449, 1, 0.52))
    high = control((name, 30, 0.0451, 1, 0.52))
    assert low["inherited_special"] == low["special"] == high["special"] > 0
    assert high["inherited_special"] == 0 and high["RE_special"] == 0
    assert not high["opportunity"]


def test_batch_witness_constraints_forward_integration_and_missing_capacity():
    rng = np.random.default_rng(173)
    c = rng.normal(size=(20, 8, 3)) * 0.004
    prior = rng.normal(size=(20, 6, 3))
    cap = rng.choice([0, 2, 4], size=(20, 6))
    x, rms, peak, imp = batch_witness(c, prior, cap, 1 / 30)
    assert (x[..., 2] <= cap).all() and (x[..., 2] >= 0).all()
    assert (np.linalg.norm(x[..., :2], axis=-1) <= 0.6 * x[..., 2] + 1e-12).all()
    np.testing.assert_allclose(imp, np.linalg.norm((prior - x).mean(1), axis=1), rtol=1e-10)
    for i in range(len(c)):
        np.testing.assert_allclose([rms[i], peak[i]], shape_error(c[i], x[i], 1 / 30), atol=1e-10)
    with pytest.raises(ValueError):
        batch_witness(c, prior, cap - 1, 1 / 30)


def test_attach_only_continues_one_edge_without_filling_or_creating_a_clip():
    base = np.isin(np.arange(14), [0, 5, 8])
    edges = np.isin(np.arange(14), [1, 2, 4, 6, 7, 9, 11, 12])
    cuts = np.arange(14) == 9
    out = connected(base, base, edges, cuts)
    assert np.flatnonzero(out).tolist() == [0, 1, 2, 4, 5, 8]
    with pytest.raises(ValueError):
        connected(base, np.zeros_like(base), edges, cuts)
