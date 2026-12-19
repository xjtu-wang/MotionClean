from dataclasses import replace

import numpy as np
import pytest

from motionclean.dynamics import G
from motionclean.run_controls import prescription
from motionclean.run_mechanics import (
    DEFAULT,
    diagnostics,
    force_projection,
    phase_acc,
    phase_profile,
    roll_profile,
    shape_error,
)
from motionclean.run_phase import solve, trace
from motionclean.scene_controls import control_motion


def test_roll_follows_the_same_material_point_across_the_pair():
    # A yaw about a steady midsole. Both endpoints move 2cm during the step.
    p = np.array([[[-0.10, 0.0, 0.0], [0.10, 0.0, 0.0]], [[-0.098, -0.02, 0.0], [0.098, 0.02, 0.0]]])
    on, where = roll_profile(p, 1 / 30)
    assert on[0] and where[0] == 0.5
    endpoints = replace(DEFAULT, material_points=2)
    assert not roll_profile(p, 1 / 30, endpoints)[0].any()
    p[1] = p[0] + [0.04, 0, 0]
    assert not roll_profile(p, 1 / 30)[0].any()


def test_roll_stays_connected_and_does_not_use_unobserved_endpoints():
    soles = np.tile([[0.0, 0, 0], [0, 0.2, 0]], (6, 1, 1))
    on, _ = roll_profile(soles, 1 / 30)
    assert on.tolist() == [True, True, True, False, False]
    for h in (np.nan, 0.012, -0.021):
        trial = soles.copy()
        trial[2, :, 2] = h
        on, where = roll_profile(trial, 1 / 30)
        assert on.tolist() == [True, False, False, False, False]
        assert np.isnan(where[1:]).all()


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_phase_interior_estimation_ignores_support_and_does_not_force_gravity(fps):
    k = fps // 30
    for amount in (0, 0.5, 1.0, 1.5):
        t, c, free = prescription(1 / fps, 6 * k, 7 * k, amount)
        left = np.flatnonzero(free)[0]
        n = free.sum()
        expected = np.array([0.0, 0.0, -amount * G])
        d = phase_profile(c, 1 / fps, left, n, np.zeros(n, int))
        assert np.isfinite(d).all()
        np.testing.assert_allclose(d, np.tile(expected, (n, 1)), atol=2e-10)
        c[~free] += 1000
        np.testing.assert_array_equal(d, phase_profile(c, 1 / fps, left, n, np.zeros(n, int)))
        assert np.isnan(phase_acc(c[:2], 1 / fps)).all()


def test_force_cone_bound_matches_independent_normal_line_search():
    rng = np.random.default_rng(215)
    f = rng.standard_normal((100, 3))
    caps = rng.uniform(0, 3, len(f))
    caps[:3] = 0
    for mu in (0, 0.35, 0.6, 0.8):
        q = force_projection(f, caps, mu)
        assert (q[:, 2] >= 0).all() and (q[:, 2] <= caps).all()
        assert (np.linalg.norm(q[:, :2], axis=1) <= mu * q[:, 2] + 1e-12).all()
        z = caps[:, None] * np.linspace(0, 1, 4001)
        norm = np.linalg.norm(f[:, :2], axis=1)
        ref = np.min(np.hypot(np.maximum(norm[:, None] - mu * z, 0), z - f[:, 2, None]), axis=1)
        actual = np.linalg.norm(q - f, axis=1)
        assert np.all(ref >= actual - 1e-11) and np.max(ref - actual) < 0.001


def test_zero_shape_error_for_a_known_force_history_and_linear_trend():
    dt = 1 / 30
    f = np.array([[0.1, 0.1, 0.88], [0, 0, 0], [0, 0, 0], [-0.2, 0, 1.2]])
    v = np.array([2.0, 0.3, 0.5])
    c = [np.array([0, 0, 1]), v * dt + [0, 0, 1]]
    for y in f:
        v += (y - [0, 0, 1]) * G * dt
        c.append(c[-1] + v * dt)
    c = np.array(c)
    assert max(shape_error(c, f, dt)) < 1e-12
    c += 10.0 + np.arange(len(c))[:, None] * [5.0, 1.0, 10.0]
    assert max(shape_error(c, f, dt)) < 1e-12
    assert max(shape_error(c, 0 * f, dt)) > 0.002
    with pytest.raises(ValueError):
        shape_error(c, f + np.nan, dt)


def test_flight_core_cannot_join_disjoint_foot_clearances():
    p = np.zeros((6, 3))
    n, c, j = diagnostics(p, 0.033333, np.array([1, 1, 0, 1, 1, 1], bool))
    assert n == 0 and np.isnan(c) and np.isnan(j)
    n, c, j = diagnostics(p, 0.033333, np.ones(6, bool))
    assert n == 6 and c == pytest.approx(1) and j == 0


@pytest.mark.parametrize("case", ["static", "stairs", "ballistic", "jump_up", "rear_seat", "hover"])
def test_baseline_is_frozen_and_no_recovery_outside_an_eligible_transition(case):
    m = control_motion(case, 30)
    t = trace(m)
    before = t.keep.copy()
    masks, rows, broad = solve(m, t)
    for y in [*masks.values(), *broad.values()]:
        np.testing.assert_array_equal(y, before)
    np.testing.assert_array_equal(t.keep, before)
    assert not rows
