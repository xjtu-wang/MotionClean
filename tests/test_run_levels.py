import numpy as np
import pytest

from motionclean.run_flight import trace
from motionclean.run_level_study import scenario
from motionclean.run_levels import medians, stationary, switches, witnesses
from motionclean.terrain_controls import staircase


@pytest.mark.parametrize("direction", [-1, 1])
def test_median_windows_match_finite_masked_reference_and_leave_near_samples_out(direction):
    rng = np.random.default_rng(174)
    z = rng.uniform(size=(50, 2))
    z[10:15, 0] = np.nan
    z[40:, 1] = np.inf
    live = rng.random(z.shape) > 0.45
    for width, pad in ((3, 0), (10, 2), (57, 8)):
        out = medians(z, live, width, pad, direction)
        expected = np.full_like(z, np.nan)
        for i, j in np.ndindex(out.shape):
            delta = (np.arange(len(z)) - i) * direction
            p = z[(delta > pad) & (delta <= pad + width) & live[:, j] & np.isfinite(z[:, j]), j]
            if len(p) >= 2:
                expected[i, j] = np.median(p)
        np.testing.assert_allclose(out, expected, atol=1e-14)


def test_simultaneous_change_and_no_borrowing_the_other_foot():
    n = 100
    z = np.zeros((n, 2))
    z[50:] = 0.04
    live = np.ones_like(z, bool)
    on = np.ones(n, bool)
    on[48:53] = False
    review = switches(z, live, on, 1 / 30)
    assert review[48:53].all() and not review[:47].any()
    live[:, 1] = False
    assert not switches(z, live, on, 1 / 30).any()
    live[:] = True
    z[50:, 1] *= -1
    assert not switches(z, live, on, 1 / 30).any()
    with pytest.raises(ValueError):
        switches(z, live, on, 0)


def test_review_does_not_cross_span_boundaries():
    m, change, _ = staircase(30, levels=1, rise=0.040, step_s=0.52, swing_s=0.35, clearance=0.035)
    t = trace(m)
    assert (witnesses(m, t)["slow"] & change).any()
    t.f["span"][int(np.median(np.flatnonzero(change))) :] += 1
    assert not witnesses(m, t)["slow"].any()


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_stationary_elevation_requires_bilateral_height_and_same_position(fps):
    p = np.zeros((4 * fps, 2, 2, 3))
    p[fps : 2 * fps, ..., 2] = 0.024
    assert stationary(p, 1 / fps)[fps : 2 * fps].all()
    assert not stationary(p[: 2 * fps], 1 / fps).any()
    p[fps : 2 * fps, 0, :, 0] = 0.2
    assert not stationary(p, 1 / fps).any()
    p[fps : 2 * fps, 0] = 0
    assert not stationary(p, 1 / fps).any()


def test_local_evidence_does_not_identify_a_physical_terrain_cause():
    for case in [("drift", 30, 1, "flat_translation", 40, 1.14), ("step", 30, 1, "up", 40, 1.14)]:
        r = scenario(case)
        assert r["base_in"] == r["frames"] > 0 and not r["base_all_kept"]
    flat = scenario(("step", 30, 1, "up", 0, 1.14))
    assert flat["base_all_kept"] == flat["frames"]
    still = scenario(("stationary", 30, 0, "rise", 24, 0.25))
    assert still["base_mixed"] > 0 and not still["base_still_mixed"]
