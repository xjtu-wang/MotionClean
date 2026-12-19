from itertools import product

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from motionclean.dynamics import Contact, G
from motionclean.flat_wrench import certify, cop_distance, required_cop
from motionclean.wrench_review import solve_wrench


def random_problem(n=220):
    rng = np.random.default_rng(70031)
    pos = rng.normal(size=(n, 5, 3)) * [0.20, 0.20, 0]
    on = rng.random(size=(n, 5)) > 0.54
    c = rng.normal(size=(n, 3)) * 0.06 + [0.0, 0.0, 0.86]
    a = rng.normal(size=(n, 3)) * [3, 3, 5]
    h = rng.uniform(1.48, 1.85, n)
    rate = rng.normal(size=(n, 3)) * 0.58
    return c, a, rate, pos, on, h


@pytest.mark.parametrize("mu", [0, 0.6])
def test_continuous_bounds_against_independent_column_generation(mu):
    c, a, rate, p, on, h = random_problem(100)
    out = certify(c, a, rate, p, on, h, mu=mu)
    assert not out.unknown.any()
    for i in range(len(c)):
        pts = [Contact(v, mu=mu) for v in p[i, on[i]]]
        z = solve_wrench(c[i], a[i], rate[i], pts, h[i], tolerance=1e-7, max_iter=80)
        assert z["lower_bound"] <= out.upper[i] + 1e-9
        assert out.lower[i] <= z["upper_bound"] + 1e-9
        if z["status"] != "solver_failed":
            assert out.conflict[i] == (z["residual"] > 0.14)


def test_threshold_invariant_to_yaw_translation_order_and_extra_contacts():
    c, a, rate, p, on, h = random_problem(800)
    out = certify(c, a, rate, p, on, h)
    yaw = 0.73082
    q = np.array([[np.cos(yaw), np.sin(yaw), 0], [-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
    shift = [10, 20, 1.0]
    other = certify(c @ q + shift, a @ q, rate @ q, p[:, ::-1] @ q + shift, on[:, ::-1], h)
    assert not out.unknown.any() and not other.unknown.any()
    np.testing.assert_array_equal(out.conflict, other.conflict)
    mask = on.copy()
    mask[:, 0] = True
    more = certify(c, a, rate, p, mask, h)
    assert not (out.compatible & more.conflict).any()
    dup = certify(c, a, rate, np.concatenate((p, p), axis=1), np.tile(on, (1, 2)), h)
    np.testing.assert_array_equal(out.conflict, dup.conflict)


def test_off_center_seat_and_cop_are_separate_from_joint_threshold():
    z = 0.6
    c = np.array([[0.0, -0.316, z]] * 2)
    p = np.array([[[x, y, 0] for x, y in product((-0.1, 0.1), (back, 0.16))] for back in (-0.05, -0.06)])
    acc = np.zeros_like(c)
    on = np.ones((2, 4), bool)
    root = required_cop(c, acc, acc, 0.0)
    np.testing.assert_allclose(cop_distance(root, p, on), [0.266, 0.256], atol=1e-14)
    h = 1.74
    out = certify(c, acc, acc, p, on, h)
    dx = np.array([0.266, 0.256])
    analytic = dx / np.sqrt(h * h + z * z + dx**2)
    assert np.all((out.lower <= analytic) & (analytic <= out.upper))
    assert out.conflict[0] and out.compatible[1]
    with pytest.raises(ValueError):
        certify(c, acc, None, p, on, h)


def test_nonzero_angular_change_in_cop_and_unloaded_are_not_static():
    c = np.tile([0.2, 0.1, 1.0], (3, 1))
    acc = G * np.array([[0.25, 0, 0], [0.25, 0, 0], [0, 0, -1]])
    angular = G * np.array([[0.0, 0.0, 0.0], [0.1, -0.25, 0.0], [0.0, 0.0, 0.0]])
    out = required_cop(c, acc, angular, 0.0)
    np.testing.assert_allclose(out[:2], [[-0.05, 0.1], [0.2, 0.2]])
    assert np.isnan(out[2]).all()


def test_cop_distance_matches_independent_hulls_and_degenerate_support():
    c, a, rate, p, on, h = random_problem(75)
    desired = required_cop(c, a, rate, 0.0)
    dist = cop_distance(desired, p, on)
    for r, pts, mask, d in zip(desired, p, on, dist):
        if not mask.any() or not np.isfinite(r).all():
            assert np.isnan(d)
            continue
        x = pts[mask, :2]
        if len(x) == 1:
            assert np.isclose(d, np.linalg.norm(x[0] - r))
            continue
        if len(x) >= 3:
            hull = ConvexHull(x)
            if (hull.equations[:, :-1] @ r + hull.equations[:, -1] <= 0.0).all():
                assert d == 0
                continue
            x = x[hull.vertices]
        values = []
        for u, v in zip(x, np.roll(x, 1, 0)):
            vec = v - u
            t = np.clip((r - u) @ vec / (vec @ vec), 0, 1)
            values.append(np.linalg.norm(u + t * vec - r))
        assert abs(d - min(values)) < 1e-11
    q = np.zeros((3, 2))
    points = np.array(
        [[[-1.0, 0], [0, 0], [1, 0]], [[1.0, 0], [1, 0], [1, 0]], [[0, 1.0], [0, 2], [0, 3]]]
    )
    np.testing.assert_allclose(cop_distance(q, points, np.ones((3, 3), bool)), [0, 1, 1])


def test_only_identified_frames_enter_certificates():
    c, a, rate, p, on, h = random_problem(5)
    p[0, 0, 2] = 0.2
    on[0] = True
    with pytest.raises(ValueError, match="projected"):
        certify(c, a, rate, p, on, h)
    p[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        certify(c, a, rate, p, on, h)
    on[0, 0] = False
    res = certify(c, a, rate, p, on, h)
    assert np.isfinite(res.upper).all()


def test_missing_com_and_rates_cannot_improve_pressure_evidence():
    c, a, rate, p, on, _ = random_problem(3)
    c[0, 2] = np.nan
    a[1, 2] = np.inf
    rate[2, 2] = np.nan
    cop = required_cop(c, a, rate, 0.0)
    assert np.isnan(cop).all()
    with pytest.raises(ValueError):
        cop_distance(cop, p, on.astype(int))
