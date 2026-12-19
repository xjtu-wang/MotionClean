"""Numerical controls for the opt-in circular force/moment diagnostic."""

import numpy as np
import pytest

from motionclean import wrench_review as wr
from motionclean.core import digest, read, rows
from motionclean.dynamics import Contact, G, solve_frame


def check_witnesses(args, result):
    """Verify both bounds from physical force and moment, without solver helpers."""
    c, a, dl, contacts, h = args
    b = np.r_[a / G + [0.0, 0.0, 1.0], dl / (G * h)]
    y = result["dual"]
    assert np.linalg.norm(y) <= 1.0 + 1e-12
    wrench = np.zeros(6)
    for f, p in zip(result["forces_mg"], contacts, strict=True):
        n = p.normal / np.linalg.norm(p.normal)
        z = f @ n
        assert z >= -1e-11
        assert np.linalg.norm(f - z * n) <= p.mu * z + 1e-11
        r = (p.point - c) / h
        wrench += np.r_[f, np.cross(r, f)]
        # Explicitly apply the transpose of the three unit basis wrenches.
        dual = np.array([np.r_[e, np.cross(r, e)] @ y for e in np.eye(3)])
        assert dual @ n >= p.mu * np.linalg.norm(dual - (dual @ n) * n) - 1e-11
    error = wrench - b
    assert result["residual"] == pytest.approx(np.linalg.norm(error), abs=1e-11)
    assert result["force_residual"] == pytest.approx(np.linalg.norm(error[:3]), abs=1e-11)
    assert result["moment_residual"] == pytest.approx(np.linalg.norm(error[3:]), abs=1e-11)
    assert result["lower_bound"] <= max(0, -y @ b) + 1e-12
    assert result["lower_bound"] <= result["residual"] <= result["upper_bound"]
    assert 0 <= result["upper_bound"] - result["lower_bound"] <= wr.TOLERANCE


@pytest.mark.parametrize("amplitude", [0.6, 0.70, 0.735, 0.77])
@pytest.mark.parametrize("heading", [0, 22.5, 73, 139])
def test_yaw_analytic(amplitude, heading):
    args, expected = wr.yaw_case(amplitude, heading)
    result = wr.solve_wrench(*args)
    check_witnesses(args, result)
    assert result["lower_bound"] <= expected <= result["upper_bound"]
    assert wr.conflict(result) == (expected > 0.14)
    assert wr.conflict(result, limit=result["residual"]) is None
    if amplitude == 0.735 and heading in (0, 22.5):
        assert (solve_frame(*args)["residual"] > 0.14) == (heading == 22.5)
        assert wr.conflict(result) is False


def test_mixed_normals_and_optional_zero_force():
    for row in wr.stress_rows(14, 413):
        contacts = [Contact(*v) for v in zip(row["points"], row["normals"], row["mu"], strict=True)]
        args = (row["com"], row["acc"], row["ldot_per_kg"], contacts, 1.7)
        check_witnesses(args, row["base"])
        for key in ("yaw", "duplicate", "reorder"):
            assert abs(row["delta"][key]) <= wr.TOLERANCE
        assert row["delta"]["additional"] <= wr.TOLERANCE


def test_missing_moment_and_wrong_geometry():
    c = np.array([-0.25, 0, 0.8])
    zero = np.zeros(3)
    feet = [Contact(np.array([x, 0, 0])) for x in (-0.1, 0.1)]
    unknown = wr.solve_wrench(c, zero, None, feet, 1.7)
    assert unknown["moment_residual"] is None and wr.conflict(unknown) is None
    assert unknown["residual"] == solve_frame(c, zero, None, feet, 1.7)["residual"]
    unsupported = wr.solve_wrench(c, zero, zero, feet, 1.7)
    assert unsupported["lower_bound"] > 0.07
    for height in (0.45, 1.35):
        # Static equilibrium cannot distinguish a misplaced point on the same line.
        seat = Contact(np.array([-0.3, 0, height]))
        args = c, zero, zero, feet + [seat], 1.7
        result = wr.solve_wrench(*args)
        check_witnesses(args, result)
        assert result["upper_bound"] < 1e-10


def test_ballistic_and_no_tension():
    c = np.array([0.0, 0.0, 0.8])
    zero = np.zeros(3)
    for a in (np.array([0, 0, -G]), zero):
        args = c, a, zero, [], 1.7
        result = wr.solve_wrench(*args)
        check_witnesses(args, result)
        assert result["status"] == "flight_check"
        assert wr.conflict(result) == (a[2] == 0)
    args = c, np.array([0, 0, -2 * G]), zero, [Contact(zero, [0, 0, 0.7], 0)], 1.7
    result = wr.solve_wrench(*args)
    check_witnesses(args, result)
    assert result["lower_bound"] > 0.99999


def test_unresolved_bvls_or_ambiguous_interval(monkeypatch):
    args, _ = wr.yaw_case(0.735, 22.5)
    result = wr.solve_wrench(*args, max_iter=1)
    assert wr.conflict(result) is None and result["residual"] is None

    def fail(*args, **kwargs):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(wr, "lsq_linear", fail)
    failed = wr.solve_wrench(*args)
    assert failed["cause"] == "linear_solver_failure" and wr.conflict(failed) is None


@pytest.mark.parametrize("budget", [dict(max_iter=True), dict(max_iter=0), dict(tolerance=np.nan)])
def test_invalid_solver_inputs(budget):
    args, _ = wr.yaw_case(0.735, 0)
    with pytest.raises(ValueError):
        wr.solve_wrench(*args, **budget)
    with pytest.raises(ValueError):
        wr.solve_wrench(args[0], 0, None, *args[3:])
    with pytest.raises(ValueError):
        wr.solve_wrench(*args[:3], [Contact(np.zeros(3), np.zeros(3))], args[-1])
    with pytest.raises(ValueError):
        wr.conflict({}, np.nan)


def test_sweep_reproducible(tmp_path):
    out = tmp_path / "numerical"
    summary = wr.study(out, steps=16, samples=3)
    assert len(list(rows(out / "rotation.jsonl"))) == 64
    assert len(list(rows(out / "stress.jsonl"))) == 3
    assert summary["real_frames"] == 0
    assert all(r["misses_interval"] == r["circular"]["mismatches"] == 0 for r in summary["rotation"])
    assert summary["rotation"][2]["pyramid"]["mismatches"] == 8
    assert all(v["violations"] == v["unresolved"] == 0 for v in summary["stress"].values())
    assert all(digest(out / p) == v for p, v in read(out / "checksums.json").items())
    with pytest.raises(FileExistsError):
        wr.study(out, steps=1, samples=1)
