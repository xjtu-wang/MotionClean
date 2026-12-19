from pathlib import Path

import numpy as np
import pytest

from motionclean.dynamics import G
from motionclean.run_joint_trials import checked, modes, prescribed


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 9])
def test_fixed_support_ends_and_force_truth(n):
    c = np.random.default_rng(n).normal(size=(n + 2, 3))
    dt = 1 / 30
    tests = modes("selected", n)
    assert ("loft12" in tests) == (n >= 3)
    assert ("cancel275" in tests) == (n >= 2)
    for mode in tests:
        if not mode.startswith(("lat", "cancel", "gravity", "linear")):
            continue
        y, loads = prescribed(c, dt, mode)
        np.testing.assert_array_equal(y[[0, -1]], c[[0, -1]])
        observed = np.diff(y, axis=0, n=2) / (G * dt**2) + [0, 0, 1]
        np.testing.assert_allclose(loads, observed, atol=1e-10)
        if mode.startswith("cancel"):
            np.testing.assert_allclose(observed.sum(0), 0, atol=1e-10)
            assert np.linalg.norm(observed[0]) > 0.14 or n % 2
        if mode == "cancel275" and n % 2 == 0:
            assert loads[0, 0] == 0.275
        if mode == "linear":
            np.testing.assert_allclose(np.diff(y, axis=0, n=2), 0, atol=1e-12)


def test_sampling_refuses_wrong_bounds():
    with pytest.raises(ValueError):
        prescribed(np.zeros((3, 3)), 1 / 30, "cancel45")
    with pytest.raises(ValueError):
        prescribed(np.zeros((2, 3)), 1 / 30, "linear")
    with pytest.raises(ValueError):
        modes("incompatible", 2)
    with pytest.raises(FileNotFoundError):
        checked(Path("nonexistent_run_path"), "selected")
