"""Independent force and position checks for the contact calendar experiment."""

from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.dynamics import G
from motionclean.gait_feasibility import calendars
from motionclean.gait_moments import solve
from motionclean.gait_timing import brackets


def constant(n, q=(0.0, 0.0, 1.0), dt=1 / 30):
    times = np.arange(n)[None, :, None] * dt
    return 0.5 * G * (np.asarray(q) - [0, 0, 1]) * times**2


def box(n, contact):
    return brackets(np.full(n, contact, bool), 1.0)


@pytest.mark.parametrize("n,scale", [(3, 0.25), (4, 0.50), (5, 1.0)])
def test_stationary_without_any_support(n, scale):
    result = solve(constant(n), 1 / 30, box(n, False))
    assert result.valid and result.peak == 0
    for value in (result.lower, result.upper, result.correction):
        assert value == pytest.approx(scale * G / 900, abs=2e-9)
    supported = solve(constant(n), 1 / 30, box(n, True))
    assert supported.lower == 0 and supported.upper < 1e-9


@pytest.mark.parametrize("mu", [0, 0.35, 0.6, 1.1])
def test_single_sample_chebyshev_cone_distance(mu):
    # For a cardinal load, decreasing X and increasing Z by the same
    # amount reaches the friction cone at the minimum possible max error.
    q = constant(3, [mu + 0.25, 0, 1])
    result = solve(q, 1 / 30, box(3, True), mu=mu)
    expected = 0.25 / (1 + mu) * G / 900 / 4
    assert result.lower == pytest.approx(expected, abs=2e-9)
    assert result.upper >= expected - 1e-11
    assert result.peak <= 4.000001 and result.residual < 1e-8


def test_continuous_force_is_averaged_only_over_allowed_time():
    # The triangular integral on just the outer quarters of the two
    # cells is 1/16. At 4 g those intervals can explain at most .25 g.
    result = solve(constant(3), 1 / 30, [[0, 0.25], [0.75, 1]])
    assert result.lower == pytest.approx(0.75 * G / 3600, abs=2e-9)
    assert result.upper == pytest.approx(0.75 * G / 3600, abs=2e-9)


def test_fixed_whole_section_mixture():
    zero = constant(4, [0, 0, 0])
    s = constant(4)
    tracks = np.concatenate((s, zero), axis=0)
    result = solve(tracks, 1 / 30, box(4, False), fixed_lower=True)
    assert result.lower < 1e-9 and result.reference == pytest.approx(G / 1800, abs=2e-9)
    assert result.upper == pytest.approx(result.reference, abs=2e-9)
    # Either model can explain an individual sample, but not both.
    # Each supplies exactly one 1g peak.
    tracks[0] = zero
    tracks[0, 0, 2] += G / 900
    tracks[1, -1, 2] += G / 900
    result = solve(tracks, 1 / 30, box(4, False))
    assert result.lower > 1e-3


def test_known_nonconstant_force_from_exact_moments():
    # Integrate a piecewise-linear load with Simpson's rule, independently
    # of the reconstruction used to build the witness.
    rng = np.random.default_rng(18351)
    for n in (5, 7, 10):
        cal = np.sort(rng.uniform(0, 1, (n - 1, 2)), axis=1)
        sample = np.zeros((n, 3))
        for i, (a, b) in enumerate(cal):
            u, v = rng.uniform([-0.2, -0.2, 0.55], [0.2, 0.2, 2], size=(2, 3))
            for k, weight in [(0.0, 1), (0.5, 4), (1.0, 1)]:
                at = a + k * (b - a)
                load = (b - a) * weight * ((1 - k) * u + k * v) / 6
                sample[i] += (1 - at) * load
                sample[i + 1] += at * load
        z = np.zeros((1, n, 3))
        for j in range(1, n - 1):
            z[0, j + 1] = 2 * z[0, j] - z[0, j - 1] + (sample[j] - [0, 0, 1]) * G / 900
        assert solve(z, 1 / 30, cal).lower < 1e-9


def test_calendar_refinement_reversal_and_drift():
    rng = np.random.default_rng(1680)
    for n in (5, 9, 15):
        cal = np.sort(rng.uniform(0, 1, (n - 1, 2)), axis=1)
        source = rng.normal(0.0, 0.002, (3, n, 3))
        opts = dict(fixed_lower=True)
        first = solve(source, 1 / 30, cal, refine=1, **opts)
        second = solve(source, 1 / 30, cal, refine=4, **opts)
        backward = source[:, ::-1] + np.arange(n)[None, :, None] * 0.1 + 20
        third = solve(backward, 1 / 30, 1 - cal[::-1, ::-1], refine=4, **opts)
        assert first.lower <= second.lower + 1e-8
        assert second.lower <= second.reference + 1e-8
        assert second.reference <= second.upper + 1e-8
        assert second.upper <= first.upper + 1e-8
        for key in ("lower", "upper", "reference"):
            assert getattr(second, key) == pytest.approx(getattr(third, key), abs=1e-8)


def test_pair_requires_same_side_no_cut_no_occlusion_and_no_second_hop():
    n = 9
    z = np.zeros((n, 4))
    z[6:, 0] = 0.02
    z[6:, 2] = 0.02
    z[7, 1:4:2] = np.nan
    t = SimpleNamespace(
        keep=np.zeros(n, bool),
        heel_xy=np.zeros((n, 2, 2)),
        f=dict(
            dt=1 / 30,
            plane=np.zeros(n),
            sites=np.zeros((n, 2, 3)),
            kinds=np.array(["foot", "foot"]),
            sides=np.array(["Left", "Right"]),
            quality=np.zeros(n),
            valid=np.ones(n, bool),
        ),
        z=z,
        low=z.min(1),
        cuts=np.zeros(n, bool),
        side=np.array([0, 1, 0, 0, 0, 1, 0, 0, 2]),
    )
    t.cuts[1] = True
    t.f["quality"][4] = 1
    t.contact = t.side != 0
    assert np.flatnonzero(calendars(t)["material"][0]).tolist() == [1, 2, 5, 8]


@pytest.mark.parametrize("kw", [dict(cap=0.0), dict(facets=3), dict(mu=np.nan), dict(refine=0)])
def test_invalid(kw):
    with pytest.raises(ValueError):
        solve(constant(3), 1 / 30, box(3, True), **kw)
    with pytest.raises(ValueError):
        solve(constant(3) * np.nan, 1 / 30, box(3, True))
    with pytest.raises(ValueError):
        solve(constant(3), 1 / 30, [[0.5, 0.4], [0.0, 1.0]])


def test_incremental_does_not_break_shared_constraints():
    # Separated equation rows share positions even when an intermediate row
    # is not assessed. Take the max over the entire position witness.
    rng = np.random.default_rng(5221)
    for n in (6, 13):
        samples = rng.normal(0.0, 0.004, (4, n, 3))
        states = rng.random(n) > 0.3
        phase = brackets(states, 1.0)
        last = np.array([0.0, 0.0, 0.0])
        active = np.zeros(n - 2, bool)
        for i in rng.permutation(n - 2):
            active[i] = True
            rec = solve(samples, 1 / 30, phase, active=active, fixed_lower=True)
            current = np.array([rec.lower, rec.reference, rec.upper])
            assert (current > last - 5e-9).all()
            last = current
        with pytest.raises(ValueError):
            solve(samples, 1 / 30, phase, active=active.astype(int))
        with pytest.raises(ValueError):
            solve(samples, 1 / 30, phase, active=active[:-1])
        with pytest.raises(ValueError):
            solve(samples, 1 / 30, phase, active=active & False)


def test_same_calendar_grid_across_contact_extension():
    rng = np.random.default_rng(1131)
    for _ in range(9):
        samples = rng.normal(0.0, 0.003, (4, 8, 3))
        state = rng.random(8) > 0.4
        on = solve(samples, 1 / 30, brackets(state, 1.0))
        half = solve(samples, 1 / 30, brackets(state, 0.5))
        assert on.upper <= half.upper + 1e-9
        assert on.lower <= half.lower + 1e-9
