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
