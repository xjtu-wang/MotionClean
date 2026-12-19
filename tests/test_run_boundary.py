import numpy as np
import pytest
from scipy.optimize import linprog

from motionclean.dynamics import G
from motionclean.run_boundary import brake_pair, hazards, inner, minimax, upper, waves


def test_minimum_coordinate_motion_has_independent_linear_program_certificates():
    rng = np.random.default_rng(41)
    for n, dt in ((3, 0.03), (4, 0.033), (7, 0.016), (10, 0.03), (12, 0.005)):
        u = dt * np.arange(n)
        x = rng.normal(size=(n, 3))
        x[:, -1] -= 0.5 * G * u**2
        errors = minimax(x, dt)
        for expected, axis, active in zip(errors, x.T, (False, False, True), strict=True):
            obs = axis + (0.5 * G * u**2 if active else 0.0)
            h = np.stack([np.ones(n), u], axis=1)
            M = np.column_stack([np.vstack([h, -h]), -np.ones(2 * n)])
            sol = linprog([0, 0, 1], A_ub=M, b_ub=np.r_[obs, -obs], bounds=(None, None))
            assert sol.success and sol.fun == pytest.approx(expected, abs=1e-9)
        np.testing.assert_allclose(errors, minimax(x + 57 + u[:, None] * [1, 2, 3], dt), atol=1e-12)


def test_never_join_disjoint_air_samples_or_infer_from_two_points():
    x = np.zeros((7, 3))
    h = np.array([1, 1, 0, 1, 1, 0, 1], bool)
    assert inner(x, h, 0.033)["peak"] == ""
    assert minimax(x[:2], 0.05) is None
    x[2, 0] = 50
    h[5] = True
    d = inner(x, h, 0.033)
    assert d["peak"] == 1 and d["interior"] == 2 and d["longest"] == 4
    with pytest.raises(ValueError):
        minimax(x * np.nan, 0.05)
    with pytest.raises(ValueError):
        inner(x, h.astype(int), 0.05)
    r = upper(dict(nominal_peak="", nine_peak="", boundary=0))
    assert r["all"] and sum(r.values()) == 1


def test_loss_of_identical_free_flight_from_too_sharp_braking():
    original, brake, swing, both = brake_pair((1, 1.5, 0.028))
    assert original["adjacent_mu"] > 1 and original["endpoint_mu"] < 0.6
    assert original["CJH_full"] == swing["CJH_full"] == 0
    assert brake["CJH_full"] == both["CJH_full"] == 1


def test_true_shape_changes_can_be_masked_by_the_noise_assumption():
    base, uniform, lateral, opposite = hazards((2, 1.2, 0.120))
    assert base["CJH_full"] == uniform["time_shift_new"] == 1
    assert not uniform["CJH_full"]
    rows = waves((30, 2, 0.9, 0.12))
    selected = next(r for r in rows if r["amplitude_mm"] == 1.6)
    assert selected["C_new"] == selected["CJH_new"] == 1
    assert selected["sampled_peak"] > 0.28 and selected["mean_force"] == 0
    assert all(r["analytic_peak"] >= r["sampled_peak"] for r in rows)
