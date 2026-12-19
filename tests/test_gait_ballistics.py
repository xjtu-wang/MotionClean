"""Independent affine fits for the no-support position audit."""

from itertools import combinations

import numpy as np
import pytest
from scipy.optimize import linprog

from motionclean.gait_ballistics import G, bound, check


@pytest.mark.parametrize("dt", [1 / 30, 1 / 60, 1 / 120])
def test_exact_vertical_deviation_matches_continuous_chebyshev_fit(dt):
    rng = np.random.default_rng(6974)
    for n in range(3, 15):
        t = np.arange(n) * dt
        x = 0.84 + 0.32 * t - 0.5 * G * t * t
        assert max(r[1][0] for r in bound(x[None], dt, 0, n, 0, n)) < 1e-12
        x += 0.003 * rng.normal(size=n)
        y = x + 0.5 * G * t * t
        basis = np.column_stack([np.ones(n), t])
        lp = linprog(
            [0, 0, 1],
            A_ub=np.column_stack([np.r_[basis, -basis], -np.ones(2 * n)]),
            b_ub=np.r_[y, -y],
            bounds=[(None, None), (None, None), (0, None)],
        )
        assert lp.success
        results = list(bound(x[None], dt, 0, n, 0, n))
        assert len(results) == n - 2
        assert max(r[0][0] for r in results) == pytest.approx(lp.fun, abs=1e-10)
        assert all(a == b for a, b in results)


def test_common_bound_requires_one_sign_across_all_models():
    t = np.arange(6) / 30
    z = np.tile(-0.5 * G * t * t, (3, 1))
    z[:, 3] += [-0.02, 0.02, 0.03]
    r = list(bound(z, 1 / 30, 0, 6, 3, 4))
    assert r[0][0][0] == pytest.approx(0.010)
    assert r[0][1][0] == 0
    z[0, 3] += 0.04
    assert list(bound(z, 1 / 30, 0, 6, 3, 4))[0][1][0] == pytest.approx(0.010)


def test_exhaustive_single_center_and_off_center_peak():
    h = np.random.default_rng(55).normal(0, 0.02, (6, 12))
    dt = 1 / 30
    expected = 0
    for i, j, k in combinations(range(2, 10), 3):
        if not 5 <= j < 7:
            continue
        f = (j - i) / (k - i)
        delta = (h[:, i] * (1 - f) + h[:, k] * f - h[:, j] + 0.5 * G * dt**2 * (j - i) * (k - j)) / 2
        expected = max(expected, min(delta), min(-delta))
    v = check(h, dt, np.ones(12, bool), np.zeros(12, bool), (2, 10), (5, 7))
    assert v["centers"] == 2 and expected == pytest.approx(v["common_nm"] * 1e-9, abs=1e-9)


def test_missing_intervals_cuts_and_unavailable_evidence():
    heights = np.ones((6, 10))
    valid = np.ones(10, bool)
    cut = np.arange(10) == 4
    x = check(heights, 1 / 30, valid, cut, (1, 6), (3, 5))
    assert x["centers"] == 0 and x["reference_nm"] == ""
    valid[4] = False
    heights[:, 4] = np.nan
    x = check(heights, 1 / 30, valid, cut, (1, 8), (1, 8))
    assert x["centers"] == 2
    assert x["common_nm"] > 0 and x["common_j"] in {2, 6}
    with pytest.raises(ValueError):
        list(bound(heights, 1 / 30, 1, 6, 3, 4))
    with pytest.raises(ValueError):
        check(heights, 1 / 30, valid, cut, (1, 6), (0, 5))
