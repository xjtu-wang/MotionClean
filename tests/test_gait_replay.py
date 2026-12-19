"""Regression tests for pressure, observability and source-aligned ledgers."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import linprog

from motionclean.dynamics import G, human_segments
from motionclean.gait_bank import capture, freeze, inputs, restore
from motionclean.gait_bounds import cone_bound
from motionclean.gait_calibration import correction, features, fit, parameters
from motionclean.gait_consistency import assess, local_support
from motionclean.gait_contact import contact_depth, line_error, open_ends
from motionclean.gait_controls import sequence
from motionclean.gait_costs import report
from motionclean.gait_impact import dips, impact_votes, pitch_ratio
from motionclean.gait_pressure import neighbor_reaction
from motionclean.gait_probes import demand, prescribe
from motionclean.gait_replay import GAPS
from motionclean.gait_resolution import Closures, combined, observe
from motionclean.run_flight import gap_runs, trace
from motionclean.run_gait import plan
from motionclean.segment_model import landmarks


def source(n=90):
    t = SimpleNamespace(
        keep=np.ones(n, bool),
        cuts=np.zeros(n, bool),
        contact=np.zeros(n, bool),
        side=np.zeros(n, int),
        z=np.zeros((n, 4)),
        speed=np.zeros((n, 4)),
        low=np.zeros(n),
        com=np.zeros((n, 3)),
        f=dict(
            valid=np.ones(n, bool),
            quality=np.zeros(n, np.int8),
            dt=1 / 30,
            cut_edges=np.zeros(n, bool),
            plane=np.zeros(n),
        ),
    )
    t.com[:, 2] = 0.83
    return t


def test_exhaustive_closure_logic():
    rng = np.random.default_rng(107)
    for _ in range(100):
        base = rng.random(95) > 0.32
        cuts = rng.random(95) < 0.025
        prior = rng.random(95) < 0.15
        extra = rng.random(95) < 0.22
        expected = base & ~prior
        for left, a, b, right, cut in gap_runs(base, cuts):
            if cut or prior[a - 1 : b + 1].any() or extra[a:b].any():
                continue
            expected[a:b] = True
        np.testing.assert_array_equal(Closures(base, cuts)(prior, extra), expected)


def test_open_clips_and_missing_heel():
    t = source()
    assert not open_ends(t).any()
    t.z[:5] = 0.08
    assert open_ends(t)[:5].all()
    t.z[:5, 1] = 0
    t.z[:10, 2:] = np.nan
    t.z[:2, 0] = [-0.18, -0.021]
    t.z[2:5, 0] = 0.10
    t.low = t.z.min(1)
    depth, edge, missing = contact_depth(t)
    assert np.isnan(t.low[0]) and depth[:2].all() and missing[:10].all()
    assert edge[:5].all() and not edge[5:].any()
    t.z[24, 1] = -0.021
    assert contact_depth(t)[0][24]
    assert not contact_depth(t, single=0.025)[0][24]
    t.z[25, 1] = -0.021
    assert contact_depth(t, single=0.025)[0][24]
    t.cuts[25] = True
    assert not contact_depth(t, single=0.025)[0][24]


def test_stencils_do_not_cross_a_cut_or_missing_observation():
    t = source()
    t.cuts[30] = True
    t.com[30:, 2] += 0.21
    t.f["plane"][30:] += 0.21
    t.f["quality"][50] = 1
    t.com[50] = 1e6
    t.z[72, 0] = -0.021
    t.com[72, 2] -= 0.021
    t.z[41, 0] = -0.021
    c, h, _ = dips(t)
    q, _ = observe(t)
    for x in (c, h, q[:, 0]):
        assert np.isnan(x[[0, 29, 30, 49, 50, 51, -1]]).all()
    assert np.flatnonzero(impact_votes(t)["common10"]).tolist() == [72]
    assert np.flatnonzero(impact_votes(t)["toe_only"]).tolist() == [41, 72]


def test_subframe_triangle_and_capacity():
    rng = np.random.default_rng(670)
    for u, z in rng.uniform([0.05, 0], [1, 1], size=(40, 2)):
        load = z * 2 * u * u
        a = np.sqrt(u**2 - load / 2)
        np.testing.assert_allclose(neighbor_reaction(load, u), 4 * (u - a) - load, atol=1e-10)
        assert np.isinf(neighbor_reaction(2 * u * u + 1e-4, u))
    assert np.isinf(neighbor_reaction(-0.2, 1))
    assert np.isinf(neighbor_reaction(0.1, np.nan))
    with pytest.raises(ValueError):
        neighbor_reaction(0.1, 1, -1)


def test_minimax_trajectory_matches_independent_linear_program():
    rng = np.random.default_rng(204)
    for n in range(3, 15):
        p = rng.normal(size=(n, 3))
        timing = np.arange(n) * 0.033333
        target = p.copy()
        target[:, 2] += 0.5 * G * timing**2
        x = np.column_stack((np.ones(n), timing))
        A = np.column_stack((np.vstack([x, -x]), -np.ones(2 * n)))
        e = []
        for y in target.T:
            result = linprog([0, 0, 1], A_ub=A, b_ub=np.r_[y, -y], bounds=[(None, None)] * 3)
            assert result.success
            e.append(result.fun)
        assert line_error(p, 0.033333) == pytest.approx(np.linalg.norm(e))
    with pytest.raises(ValueError):
        line_error(np.full((4, 3), np.nan), 0.02)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_cone_projection_calibration(fps):
    n = 91
    t = source(n)
    t.f["dt"] = 1 / fps
    t.low[:] = 0.005
    samples = np.arange(n)[:, None] / fps
    for accel, gap in [
        (np.array([0, 0, -1.65]), 0.65),
        (np.array([0.65, 0, -1]), 0.65 / np.sqrt(1.36)),
        (np.array([0.4, 0, 0]), 0),
    ]:
        t.com = (samples**2) * (0.5 * G * accel)
        lower, instant, stride = cone_bound(t.com, t.f["dt"])
        q = observe(t)[0]
        model = local_support(t, q)
        np.testing.assert_allclose(model["distance"][1:-1], gap, atol=2e-10)
        np.testing.assert_allclose(model["min_change"], instant, atol=1e-10)
        assert np.all(lower[1:-1] >= instant[1:-1] - 1e-12)
        if gap > 0:
            assert stride[n // 2] == int(0.08 * fps)
    with pytest.raises(ValueError):
        cone_bound(np.ones((4, 2)), 0.1)


def test_crossfit_coefficients_are_physical_and_symmetric():
    m = sequence(low_gap=0.035).motion
    t = trace(m)
    obs = features(m, t)
    assert len(obs.indices) >= 15
    coeff = np.linspace(-0.7, 0.8, 15)
    mass, alpha = parameters(obs, coeff)
    ids, tip = landmarks(m)
    order = np.r_[0:8, 2:8]
    fraction = alpha[order]
    w = mass[order] / np.bincount(order)[order]
    physical = m.xyz[:, ids] * (1 - fraction[None, :, None]) + m.xyz[:, tip] * fraction[None, :, None]
    np.testing.assert_allclose(
        t.com + correction(obs, coeff), np.einsum("tki,k->ti", physical, w), atol=1e-11
    )
    _, weight = human_segments(m, slice(None))
    np.testing.assert_allclose(
        parameters(obs, np.zeros(15))[0], np.bincount(order, weight) / weight.sum()
    )
    other = replace(obs, take="other", actor="other")
    assert np.abs(fit([obs], other)).max() <= 1 + 1e-10
    for rival in [obs, replace(obs, take="other"), replace(obs, actor="other")]:
        with pytest.raises(ValueError):
            fit([obs], rival)
    for invalid in [coeff[:5], np.full(15, 1.01), np.full(15, np.nan)]:
        with pytest.raises(ValueError):
            parameters(obs, invalid)


def test_measurements_roundtrip_then_independent_scoring(tmp_path):
    c = sequence(fps=30, low_gap=0.021)
    t = trace(c.motion)
    parent = plan(c.motion, t)
    observed, _ = capture(c.motion, t, parent)
    path = tmp_path / "obs.npz"
    sha = freeze(path, observed)
    args = inputs(restore(path, sha))
    d = assess(*args, pitch_ratio(c.motion))
    np.testing.assert_array_equal(d.masks["phase"], observed["masks"]["phase"])
    assert np.all(d.masks["selected"][c.air])
    for arm in GAPS:
        gaps, stats = report(t, parent, d, arm)
        assert sum(r["cut"] for r in gaps) <= len(gaps)
        assert all(r["loss"] == 0 for r in stats)
        b, q = d.diagnostic[arm]
        mat = Closures(parent.masks["base"], t.cuts)
        np.testing.assert_array_equal(
            d.masks[arm], mat(combined(b, len(t.keep)), combined(q, len(t.keep)))
        )
    with path.open("ab") as out:
        out.write(b"x")
    with pytest.raises(ValueError):
        restore(path, sha)


@pytest.mark.parametrize("case", ["launch_shear", "land_shear", "launch_inward", "land_inward"])
def test_boundary_pulse_is_not_positive_pressure(case):
    original = sequence(fps=30, low_gap=0.045)
    c = prescribe(original, demand(int(original.air.sum()), case))
    t = trace(c.motion)
    q, _ = observe(t)
    flags = local_support(t, q)
    assert flags["cone"][c.air].sum() == 1
    assert flags["min_change"][c.air].max() > 0.001
