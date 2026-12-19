from dataclasses import replace

import numpy as np
import pytest

from motionclean.core import digest, write
from motionclean.dynamics import G
from motionclean.ingest import forward
from motionclean.kinematics import com_prior
from motionclean.run_intervention import ARMS, probes, rooted, target, verify_audit
from motionclean.scene_controls import _template, control_motion


@pytest.mark.parametrize("up,scale", [("Z", 1.0), ("Y", 0.01)])
def test_root_only_counterfactual_no_endpoint_or_angular_drift(up, scale):
    m = _template()
    xyz, local, world, valid = forward(m.nodes, m.raw, scale, up)
    m = replace(m, up=up, scale=scale, xyz=xyz, local=local, world=world, valid=valid)
    u, v = 81, 88
    before = m.raw.copy()
    p = com_prior(m)[u:v]
    for mode in ARMS:
        q = target(p, 0.033333, mode)
        replica = rooted(m, u, v, q - p)
        assert not np.shares_memory(replica.raw, m.raw)
        np.testing.assert_allclose(com_prior(replica)[u:v], q, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(m.raw, before)
        np.testing.assert_array_equal(replica.raw[:, 3:], m.raw[:, 3:])
        np.testing.assert_array_equal(replica.raw[: u + 1], m.raw[: u + 1])
        np.testing.assert_array_equal(replica.raw[v - 1 :], m.raw[v - 1 :])


@pytest.mark.parametrize("count", [4, 5, 6, 7, 12])
def test_endpoints_identical_and_every_interior_sample_has_known_demand(count):
    dt = 0.033333
    p = np.random.default_rng(42).normal(size=(count, 3))
    for key, g in [("gravity", 1.0), ("linear", 0.0), ("half", 0.5), ("kink", 1.0)]:
        q = target(p, dt, key)
        np.testing.assert_array_equal(q[[0, -1]], p[[0, -1]])
        _, az, relative, force = probes(q, dt)
        assert az == pytest.approx(-G * g, abs=1e-8)
        if key == "kink":
            assert np.all(force > 0.14)
            np.testing.assert_allclose(
                q[1:-1, 0] - target(p, dt, "gravity")[1:-1, 0], 0.001 * (-1) ** np.arange(1, count - 1)
            )
        else:
            np.testing.assert_allclose(force, 1 - g, atol=1e-10)
            assert relative == pytest.approx(1 - g, abs=1e-10)


def test_interventions_refuse_invalid_or_unsupported_edits():
    m = _template()
    p = np.zeros((4, 3))
    for q, dt in [(p[:3], 0.03), (p, 0), (p, np.inf), (p + np.nan, 0.03)]:
        with pytest.raises(ValueError):
            target(q, dt, "gravity")
    with pytest.raises(ValueError):
        target(p, 0.03, "unknown")
    with pytest.raises(ValueError):
        rooted(m, 5, 9, p + 1)
    with pytest.raises(ValueError):
        rooted(m, -1, 3, p)
    with pytest.raises(ValueError):
        rooted(control_motion("static", 30), 5, 9, p)


def test_verify_reports_a_changed_or_missing_audit_in_advance(tmp_path):
    write(tmp_path / "receipt.json", {"verified": True})
    for name in ("arms", "events", "gaps", "spans", "channels", "takes", "noise", "analytic", "summary"):
        (tmp_path / (name + ".csv")).write_text("x\n5\n")
    mapping = {p.name: digest(p) for p in tmp_path.iterdir()}
    write(tmp_path / "checksums.json", mapping)
    assert verify_audit(tmp_path) == {"verified": True}
    (tmp_path / "events.csv").write_text("x\n6\n")
    with pytest.raises(ValueError, match="changed Run"):
        verify_audit(tmp_path)
    mapping.pop("events.csv")
    broken = tmp_path / "incomplete"
    write(broken / "checksums.json", mapping)
    with pytest.raises(ValueError, match="incomplete Run"):
        verify_audit(broken)


@pytest.mark.parametrize("count", [4, 5, 6, 7])
def test_smooth_horizontal_residuals_are_not_certified_by_the_vertical_fit(count):
    from motionclean.run_intervention import SMOOTH, fitted_demand

    p = np.random.default_rng(count).normal(size=(count, 3))
    dt = 0.033333
    for mode, (lateral, lift) in SMOOTH.items():
        q = target(p, dt, mode)
        np.testing.assert_array_equal(q[[0, -1]], p[[0, -1]])
        rms, az, rel, r = probes(q, dt)
        expected = np.hypot(lateral, lift)
        assert rel == pytest.approx(expected)
        np.testing.assert_allclose(r, expected, atol=1e-10)
        assert az == pytest.approx(G * (lift - 1))
        np.testing.assert_allclose(fitted_demand(q, dt), [lateral, 0, lift], atol=1e-10)
        if count == 4 and mode == "lat30":
            assert rms == pytest.approx(0.001635, abs=1e-6)
            assert rel < 0.35 and rms < 0.002 and abs(az + G) < 0.35 * G and np.all(r > 0.14)
    with pytest.raises(ValueError):
        fitted_demand(p[:2], dt)


def test_counterfactual_common_denominators_are_per_event():
    from motionclean.run_intervention import aggregate

    row = dict(mode="lift25", cases=1, interior=2, fit_mg=0.25, shared=1, shared_phase=0)
    events = [row, dict(row, shared=0), dict(row, shared_phase=1)]
    out = list(aggregate(events))
    assert all("fit_mg" not in item for item in out)
    assert [
        sum(item["cases"] for item in out if item["scope"] == k) for k in ("all", "shared", "stable")
    ] == [3, 2, 1]
