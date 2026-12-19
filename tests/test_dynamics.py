import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motionclean.dynamics import Contact, G, centroidal, impulse, solve_frame, solve_phase


def foot(mu=0.6):
    return [
        Contact(np.array([x, y, 0.0]), mu=mu, name=str((x, y)))
        for x in [-0.1, 0.1]
        for y in [-0.04, 0.04]
    ]


def test_planar_against_spatial_cones():
    for x, ax, ly, mu, feasible in [
        (-0.2, 0, 0, 0.6, False),
        (-0.2, -0.25 * G, 0, 0.6, True),
        (0, 0.25 * G, 0, 0.6, False),
        (0, 0.25 * G, -0.2 * G, 0.6, True),
        (0, 0.25 * G, -0.2 * G, 0.1, False),
    ]:
        r = solve_frame([x, 0, 0.8], [ax, 0, 0], [0, ly, 0], foot(mu), 1.7)
        assert (r["residual"] < 1e-6) == feasible
        F = r["forces_mg"]
        assert (F[:, 2] >= -1e-12).all()
        assert (np.linalg.norm(F[:, :2], axis=1) <= mu * F[:, 2] + 1e-8).all()
    with pytest.raises(ValueError):
        solve_frame([0, 0, 1], [0, 0, 0], None, [Contact([0, 0, 1], valid=False)], 1.8)


def test_flight_hover_and_inertia_abstention():
    assert solve_frame([0, 0, 1], [0, 0, -G], [0, 0, 0], [], 1.8)["residual"] == 0
    assert solve_frame([0, 0, 1], [0, 0, -G], [0, 1, 0], [], 1.8)["residual"] > 0
    r = solve_frame([0, 0, 1], [0, 0, 0], None, [], 1.8)
    assert r["residual"] == 1 and r["moment_residual"] is None
    with pytest.raises(ValueError):
        solve_frame([np.nan, 0, 1], [0, 0, 0], None, [], 1.8)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_spin_orbit_momentum_and_known_load(fps):
    t = np.arange(fps) / fps
    theta = t**2
    rotations = np.repeat(Rotation.from_euler("z", theta).as_matrix()[:, None], 2, axis=1)
    pos = np.zeros((fps, 2, 3))
    pos[:, :, 2] = 1
    pos[:, 0, 0] = 0.5
    pos[:, 1, 0] = -0.5
    pos[:, 0, 1] = t
    pos[:, 1, 1] = -t
    inertia = np.repeat(np.eye(3)[None], 2, axis=0) * 0.2
    d = centroidal(t, pos, rotations, [1, 1], inertia)
    np.testing.assert_allclose(d["orbit"][5:-5, 2], 0.5, atol=1e-7)
    np.testing.assert_allclose(d["ldot"][7:-7, 2], 0.4, atol=1e-6)
    assert centroidal(t, pos, None, [1, 1])["ldot"] is None
    with pytest.raises(ValueError):
        centroidal(t + np.where(t > 0.5, 1, 0), pos, None, [1, 1])


def test_phase_and_impact():
    t = np.array([0.0, 0.01, 0.02])
    c = np.tile([0.0, 0.0, 0.8], (3, 1))
    z = np.zeros_like(c)
    contacts = [foot()] * 3
    r = solve_phase(c, z, z, contacts, 1.7, [4, 4, 4])
    assert r["status"] == "solved" and r["residual"].max() < 1e-5
    with pytest.raises(ValueError):
        solve_phase(c, z, z, contacts, 1.7, [4, 5, 5])
    with pytest.raises(ValueError):
        solve_phase(c, z, z, [foot(), [], foot()], 1.7, [4, 4, 4])
    v = z.copy()
    v[0, 2] = -1.0
    r = impulse(c, v, z, [[], foot(), foot()], 1.7, t)
    assert r["residual"] < 1e-7
    assert r["forces_mg"][:, 2].sum() == pytest.approx(1 + 1 / (G * 0.02))


def test_shared_cone_rotations_and_load_non_uniqueness():
    c = np.array([0.0, 0.0, 0.8])
    contacts = foot()
    for amp in (0.3, 0.64, 0.70, 0.735):
        expected = max(0.0, (amp - 0.6) / np.hypot(1.0, 0.6))
        for angle in np.arange(0.0, 360.0, 0.5):
            a = Rotation.from_euler("z", angle, degrees=True).apply([amp * G, 0.0, 0.0])
            r = solve_frame(c, a, None, contacts, 1.7)
            assert r["solver"] == "circular_projection" and r["residual"] == pytest.approx(
                expected, abs=1e-12
            )
            assert r["moment_residual"] is None
            assert np.linalg.norm(r["forces_mg"].sum(0) - (a / G + [0, 0, 1])) == pytest.approx(
                expected, abs=1e-12
            )
    assert solve_frame(c, [0, 0, -2 * G], None, contacts, 1.7)["residual"] == 1


def test_wrong_nnls_result_triggers_verified_bvls(monkeypatch):
    monkeypatch.setattr("motionclean.dynamics.nnls", lambda A, b, maxiter: (np.zeros(A.shape[1]), 0.0))
    c = [-0.25, 0, 0.8]
    values = []
    for contacts in (foot(), foot()[::-1], foot() + foot()):
        r = solve_frame(c, [0] * 3, [0] * 3, contacts, 1.7)
        assert r["solver"] == "bvls_verified"
        values.append(r["residual"])
    np.testing.assert_allclose(values, values[0], atol=1e-10)
    for z in (0.45, 1.35):
        with_seat = foot() + [Contact([-0.30, 0, z])]
        assert solve_frame(c, [0] * 3, [0] * 3, with_seat, 1.7)["residual"] < 1e-9
    assert solve_frame(c, [0] * 3, None, foot(), 1.7)["residual"] == 0


def test_bad_geometric_evidence_abstains():
    from motionclean.controls import Constraint, dependency

    seat = Constraint("seat", "pelvis", (-0.34, 0, 0.43), (0, 0, 1), 20, 60, 0.6)
    for v in ([], [0.0], [np.nan, 0.0, 0.43], [0.1, 0.0, 0.43]):
        assert not seat.admit(30, {"pelvis": v})
    assert not seat.admit(30, {"pelvis": seat.point}, tolerance=np.nan)
    assert dependency([0.05], [0.0], [0.06], trusted=True, duration_s=np.nan) == "uncertain"


def test_exact_support_margin_rotation_and_degenerate_hulls():
    from motionclean.geometry import support_margin

    points = np.broadcast_to(
        np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 0.0]]), (5, 4, 3)
    ).copy()
    com = np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.1, 0.1, 1.0]])
    valid = np.arange(4)[None, :] < np.array([4, 4, 2, 0, 1])[:, None]
    for deg in (0, 17, 30, 119):
        r = Rotation.from_euler("z", deg, degrees=True).as_matrix()
        np.testing.assert_allclose(
            support_margin(com @ r, points @ r, valid),
            [-1.0, np.sqrt(2), 1.0, np.nan, np.sqrt(0.02)],
            atol=1e-10,
        )


def test_polar_zero_friction_and_scaled_normal():
    c = [0.0, 0.0, 0.8]
    r = solve_frame(c, [0.0, 0.0, -2 * G], None, [Contact(np.zeros(3), mu=0.0)], 1.7)
    assert r["residual"] == 1 and r["forces_mg"][0, 2] == 0.0
    n = np.array([0.02, 0.005, 0.95])
    n /= np.linalg.norm(n)
    ans = [
        solve_frame(
            c,
            G * np.array([0.766, 0.10, 0.0]),
            None,
            [Contact([0, 0, 0], n), Contact([0.05, 0.0, 0.0], n * k)],
            1.7,
        )
        for k in (1.0, 0.7)
    ]
    assert ans[0]["residual"] == pytest.approx(ans[1]["residual"], abs=1e-12)
    assert all(r["solver"] == "circular_projection" for r in ans)


def test_weaker_and_tilted_contact_cannot_make_force_balance_worse():
    c = [0.0, 0.0, 0.8]
    a = Rotation.from_euler("z", 22.5, degrees=True).apply([0.735 * G, 0.0, 0.0])
    r = solve_frame(c, a, None, foot(), 1.7)
    for mu in (0.0, 0.35):
        for n in ((0.0, 0.0, 1.0), (-0.05, 0.2, 0.98)):
            contacts = foot() + [Contact([0.05, 0.0, 0.0], normal=n, mu=mu)]
            out = solve_frame(c, a, None, contacts, 1.7)
            assert out["residual"] <= r["residual"] + 1e-7


def test_interior_support_point_does_not_change_margin():
    from motionclean.geometry import support_margin

    p = np.array([[[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.0, 0.1, 0.0], [0.001, 0.0, 0.0]]])
    for n in (3, 4):
        assert support_margin(np.zeros((1, 3)), p[:, :n], np.ones((1, n), bool))[0] == pytest.approx(
            -0.1 / np.sqrt(5)
        )
