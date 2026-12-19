from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.dynamics import G
from motionclean.gait_sensitivity import envelope, schedules
from motionclean.gait_timing import brackets


def test_duration_interval_contains_a_known_support_threshold():
    n = 3
    dt = 1 / 30
    target = 0.25
    # A stationary body needs a total weighted impulse of one. Only
    # the time x immediately before the center is allowed. Its
    # triangular weight integral is x - x*x/2. Maximum force is 4mg.
    actual = 1 - np.sqrt(1 - 2 * target)
    w = np.array([[0.0, 1.0], [0.0, 0.0]])
    y = np.zeros((1, n, 3))
    a, b = envelope(y, dt, (w, 0, True), threshold=1.0e-7)
    assert a <= actual * dt * 1.0e6 <= b
    assert b - a < 200
    with pytest.raises(ValueError):
        envelope(y, dt, (w, 1, False))
    with pytest.raises(ValueError):
        envelope(y, dt, (w, 0, True), steps=-1)


def test_no_load_calendar_does_not_explain_suspension():
    dt = 1 / 30
    y = np.zeros((1, 12, 3))
    a = np.zeros(12, bool)
    a[0] = True
    w = brackets(a, 1)
    assert envelope(y, dt, (w, 0, False)) is None
    y[0, :, 2] = -0.5 * G * (np.arange(12) * dt) ** 2
    assert envelope(y, dt, (w, 0, False)) == (0, 0)


def test_stricter_filters_change_only_proposed_extensions():
    n = 8
    feet = np.array([0.08, 0.003, 0.004, 0.006, -0.012, 0.01, 0.005, 0.0])
    z = np.tile(feet[:, None], (1, 4))
    flags = np.array([True, False, True, False, True, False, True, False])
    t = SimpleNamespace(
        keep=np.zeros(n, bool),
        contact=flags,
        low=feet,
        heel_xy=np.zeros((n, 2, 2)),
        z=z,
        f=dict(
            dt=1 / 30,
            plane=np.zeros(n),
            sites=np.zeros((n, 2, 3)),
            kinds=np.array(["foot", "foot"]),
            sides=np.array(["Left", "Right"]),
            quality=np.zeros(n),
            valid=np.ones(n, bool),
        ),
        cuts=np.zeros(n, bool),
        side=flags.astype(int),
    )
    options = schedules(t)
    previous = flags
    for key in ("close3", "close6", "close10", "material", "near"):
        state = options[key][0]
        assert not (previous & ~state).any()
        previous = state
    np.testing.assert_array_equal(options["close3"][0], [1, 1, 1, 0, 1, 0, 1, 1])
    assert options["close6"][0][3]
