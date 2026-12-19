import numpy as np
import pytest

from motionclean.gait_local import pulses, repeated
from motionclean.gait_study import ik


@pytest.mark.parametrize("n", [1, 2, 5, 8])
def test_run_count(n):
    for j in range(1, 10):
        x = np.r_[False, np.ones(j, bool), False, True]
        expected = np.r_[False, np.full(j, j >= n), False, n == 1]
        np.testing.assert_array_equal(repeated(x, n), expected)


def test_delayed_cancellation_requires_contiguous_evidence():
    q = np.zeros((9, 3))
    q[[1, 5], 0] = [0.5, -0.5]
    np.testing.assert_array_equal(np.flatnonzero(pulses(q, 1 / 30)), np.arange(1, 6))
    q[3, 2] = 1.0
    assert not pulses(q, 1 / 30).any()
    q[3, 2] = np.nan
    with pytest.raises(ValueError):
        pulses(q, 1 / 30)


@pytest.mark.parametrize(
    "kind,value", [("oscillate", 0.004), ("opposed", 0.2), ("stall", 0), ("gravity", 0)]
)
def test_imperfect_landing_phase(kind, value):
    r = ik(("flight", kind, value, 30, 0.24, {}))
    if kind == "gravity":
        assert r["tested_kept"] == r["frames"]
    else:
        assert r["tested_full"] == r["tested_gain"] == r["tested_exposed_long"] == 0


@pytest.mark.parametrize("kind", ["stall", "gravity"])
def test_low_lift(kind):
    r = ik(("low", kind, 0, 30, 0, dict(low_gap=0.009, clearance=0.08)))
    if kind == "gravity":
        assert r["tested_full"]
    else:
        assert r["P_full"]
        assert r["tested_kept"] == 0
