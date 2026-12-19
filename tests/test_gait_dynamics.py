from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import minimize

from motionclean.gait_cycles import Stance, Stride, impulse_ok, streaks, strides, surface
from motionclean.gait_dynamics import reconstruct, required, stencil, summary
from motionclean.run_mechanics import force_projection


def test_fixed_endpoints():
    rng = np.random.default_rng(55)
    for n in (3, 5, 17, 58):
        u = rng.normal(size=(n + 2, 3))
        v = u.copy()
        v[2:-2] += rng.normal(size=(n - 2, 3)) * 0.002
        a, b = required(u, 1 / 30), required(v, 1 / 30)
        np.testing.assert_allclose(
            np.column_stack([np.ones(n), np.arange(n)]).T @ (a - b), 0, atol=1e-10
        )
        np.testing.assert_allclose(stencil(n) @ (v - u)[2:-2] * 900 / 9.81, b - a, atol=2e-12)


def test_impulse_can_hide_hover():
    n = 18
    contact = np.arange(n) % 9 < 6
    q = np.zeros((n, 3))
    q[contact, 2] = 1.5
    altered = q.copy()
    altered[5:8, 2] += [-0.5, 1, -0.5]
    for x in (q, altered):
        assert impulse_ok(x, contact)
    np.testing.assert_allclose(np.arange(n) @ (altered - q), 0)
    a = summary(q, np.where(contact, 4.0, 0.0), 1 / 30)
    b = summary(altered, np.where(contact, 4.0, 0.0), 1 / 30)
    assert a["force_peak"] == a["corr_peak"] == 0
    assert b["corr_peak"] > 2
    assert b["force_peak"] > 0
    assert not impulse_ok(q, ~np.ones(n, bool))
    assert not impulse_ok(q + [1, 0, 0], contact)


@pytest.mark.parametrize("dt", [1 / 30, 1 / 60, 1 / 120])
def test_projection_against_independent_solver(dt):
    rng = np.random.default_rng(41)
    q = rng.normal(size=(2, 15, 3)) * 0.3 + [0, 0, 1]
    cap = np.array([[4] * 5 + [0] * 4 + [4] * 6, [2] * 7 + [0] * 5 + [2] * 3])
    fit = reconstruct(q, cap, dt)
    for k in range(len(q)):
        f = fit.force[k]
        np.testing.assert_allclose(fit.applied[k], force_projection(f, cap[k], 0.6), atol=1e-12)
        np.testing.assert_allclose(np.arange(len(f)) @ (f - q[k]), 0.0, atol=1e-10)
        np.testing.assert_allclose((f - q[k]).sum(0), 0.0, atol=1e-12)
        # Solve the independent optimizer through SciPy.
        scale = 9.81 * dt**2
        D = stencil(len(f))

        def objective(y):
            x = y.reshape(-1, 3)
            u = q[k] + D @ x
            diff = u - force_projection(u, cap[k], 0.6)
            alpha = (0.14 * scale / 0.003) ** 2
            return np.sum(diff**2) + alpha * np.sum(x**2), 2 * (D.T @ diff + alpha * x).ravel()

        result = minimize(objective, np.zeros((len(f) - 2) * 3), jac=True, method="BFGS", tol=1e-9)
        cost = objective(fit.offset[k] / scale)[0]
        assert abs(cost - result.fun) < 2e-6


def test_refuse_invalid():
    for q in (np.full((12, 3), np.nan), np.ones((12, 4)), np.ones((2, 3))):
        with pytest.raises(ValueError):
            reconstruct(q, np.ones(12), 0.1)


def example():
    x = [Stance(i, i + 7, (i // 12) % 2 + 1, float(i == 12) * 0.04, 5, 0.01) for i in range(0, 61, 12)]
    t = SimpleNamespace(
        f={"dt": 1 / 30, "valid": np.ones(72, bool), "plane": np.zeros(72)},
        side=np.zeros(72, int),
        cuts=np.zeros(72, bool),
    )
    for p in x:
        t.side[p.start : p.end] = p.side
    t.contact = t.side != 0
    return t, x


def test_no_shortcuts():
    t, x = example()
    safe = np.ones(len(t.side), bool)
    c = list(strides(t, safe, x))
    assert c[0] == Stride(*x[:3])
    assert streaks(c, [True] * 4).tolist() == [2] * 4
    assert streaks(c, [True, True, False, True]).tolist() == [1, 2, 0, 2]
    m = surface(t, x)
    assert m["change"][7:24].all()
    t.f["plane"][:] = 0.04
    assert surface(t, x)["mismatch"][25:65].all()
    t.cuts[9] = True
    assert not surface(t, x)["change"][:11].any()
    assert len(list(strides(t, safe, x))) == 3
    t.contact[22] = True
    assert len(list(strides(t, safe, x))) == 2
    safe[40] = False
    assert not list(strides(t, safe, x))
