"""Independent mechanical and provenance checks for offline candidate masks."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.core import encode
from motionclean.dynamics import G
from motionclean.gait_air import evidence_spans, flight_bound
from motionclean.gait_certificate import common_margin, envelope, polar
from motionclean.gait_stream import read_stream
from motionclean.lafan import ARCHIVE_SHA256


def parabola(n, force=(0, 0, 0), hz=30):
    dt = 1 / hz
    s = np.arange(n)[:, None] * dt
    com = (
        np.array([-0.35, 0.45, 0.9])
        + s * [0.4, 1.0, 0.2]
        + 0.5 * G * s**2 * (np.array(force) - [0, 0, 1])
    )
    t = SimpleNamespace(
        com=com,
        f=dict(valid=np.ones(n, bool), quality=np.zeros(n, int), dt=dt),
        keep=np.ones(n, bool),
        cuts=np.zeros(n, bool),
        contact=np.zeros(n, bool),
        z=np.full((n, 4), 0.05),
        low=np.full(n, 0.05),
        low_min=np.full(n, 0.03),
    )
    return t, np.tile(com, (6, 1, 1))


@pytest.mark.parametrize("mu", [0.0, 0.35, 0.6, 1.2])
def test_common_is_polar_and_bounds_all_mixtures(mu):
    rng = np.random.default_rng(7209)
    q = rng.standard_normal((6, 150, 3))
    q[:, 0, :] = [0, 0, -1.0]
    q[:, 1, :] = [0, 0, 1.0]
    q[:, 2, :] = [0, 0, 0]
    q[:, 3, :] = np.array([[1.0, 0, 0], [-1.0, 0, 0]] * 3)
    u = polar(q, mu)
    assert (u[..., 2] + mu * np.linalg.norm(u[..., :2], axis=2) <= 1e-13).all()
    assert np.linalg.norm(u, axis=2).max() <= 1 + 1.0e-13
    common, exact, normal = common_margin(q, mu)
    np.testing.assert_allclose(common[:4], [1, 0, 0, 0], atol=1e-14)
    assert exact[:, 3].min() > 0.5
    assert (normal <= common + 1e-12).all()
    mixtures = np.einsum("ik,knj->inj", rng.dirichlet(np.ones(6), size=40), q)
    # Distances to the circular cone from a 2-D radial section.
    t = np.linalg.norm(mixtures[..., :2], axis=2)
    z = mixtures[..., 2]
    distance = np.where(z + mu * t <= 0, np.hypot(z, t), np.maximum(0, t - mu * z) / np.hypot(1, mu))
    assert (distance >= common - 1.0e-12).all()


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_asymmetric_precision_displacement_and_basis(hz):
    t, x = parabola(10, (0, 0, -0.75), hz)
    basis = np.zeros((10, 3, 2))
    basis[:, 2, 0] = 0.5 * G * 0.2 * (np.arange(10) / hz) ** 2
    basis[:, 0, 1] = np.cos(np.arange(10))
    y = envelope(t, x, basis=basis, asymmetric=True, max_time=5 / hz)
    assert y["steps"][1] == 1 and y["right"][1] == 4
    for i in range(1, 9):
        uv = max(a * b for a in range(1, i + 1) for b in range(1, 10 - i) if a + b <= 5)
        np.testing.assert_allclose(y["common"][i], 0.75 * G * uv / (4 * hz**2), atol=1.0e-14)
        np.testing.assert_allclose(y["box"][i], 0.55 * G * uv / (4 * hz**2), atol=1.0e-14)
    assert np.isnan(y["common"][[0, 9]]).all()


def test_friction_does_not_certify_unsupported_samples():
    t, x = parabola(9, (0.3, 0, 0.8))
    np.testing.assert_allclose(envelope(t, x)["common"][1:-1], 0, atol=1e-15)
    m = flight_bound(t, x, max_time=0.075)
    np.testing.assert_allclose(m["clear"][1:-1], np.hypot(0.3, 0.8) * G / (4 * 30**2), atol=1e-15)
    # Incompatible centroid models can have a physically valid convex mixture.
    free = parabola(9, (-0.3, 0, -0.8))[1]
    x[1] = free[1]
    np.testing.assert_allclose(flight_bound(t, x)["clear"][1:-1], 0, atol=1.0e-15)


@pytest.mark.parametrize("why", ["edge", "quality", "missing", "contact", "low", "unseen"])
def test_flight_evidence_keeps_exact_contiguous_foot_support(why):
    t, x = parabola(9, (0, 0, 0.9))
    if why == "edge":
        t.cuts[4] = True
    if why == "quality":
        t.f["quality"][4] = 1
    if why == "missing":
        x[2, 4] = np.nan
    if why == "contact":
        t.contact[4] = True
    if why == "low":
        t.low_min[4] = 0.009
    if why == "unseen":
        t.z[4, 1] = np.nan
    bound = flight_bound(t, x)
    assert np.isnan(bound["clear"][3:5]).all()
    if why in ("edge", "quality", "missing"):
        assert np.isnan(envelope(t, x)["common"][3:5]).all()
    # Only the first elevated interval has a conflict.
    bound["clear"][4:] = np.nan
    marked = evidence_spans(t, bound, "clear", 0.00125)
    assert np.array_equal(np.flatnonzero(marked), np.arange(4))


def test_pinned_stream_invalid_rows_do_not_make_a_report():
    header = encode(
        {"panel": "air-raw", "authority": "review_only", "archive_sha256": ARCHIVE_SHA256, "jobs": 1}
    )
    rows = [dict(scalar=22)]
    checksum = hashlib.sha256(encode(rows).encode()).hexdigest()
    entry = encode(dict(index=0, rows=rows, sha256=checksum))
    assert list(read_stream([header, entry]))[0][1] == rows
    for other in (
        [],
        [entry],
        [header],
        [header, entry, entry],
        [header, entry.replace("22,", "27,").replace("22}", "27}")],
        [header, header.replace("review_only", "ok"), entry],
    ):
        with pytest.raises(ValueError):
            list(read_stream(other))
