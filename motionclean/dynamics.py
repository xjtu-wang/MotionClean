"""Centroidal balance on measured kinematics. Contact forces are point forces only.

Rows of a wrench are [force / mg, torque / (mg * height)]. The optional
temporal term couples *resultant forces*, never coordinates on a friction cone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear, nnls
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

G = 9.81
GRAVITY = np.array([0.0, 0.0, -G])


@dataclass(frozen=True)
class Contact:
    point: np.ndarray
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    mu: float = 0.6
    name: str = "ground"
    valid: bool = True


def _rays(contact, sides=8):
    n = np.asarray(contact.normal, dtype=float)
    if (
        not contact.valid
        or n.shape != (3,)
        or not np.isfinite(n).all()
        or np.linalg.norm(n) < 1e-9
        or not np.isfinite(contact.mu)
        or contact.mu < 0
    ):
        raise ValueError("invalid contact")
    n = n / np.linalg.norm(n)
    seed = np.eye(3)[np.argmin(np.abs(n))]
    u = np.cross(n, seed)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    angles = np.arange(sides) * (2 * np.pi / sides) if contact.mu else np.zeros(1)
    return n + contact.mu * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)


def wrench_matrix(com, contacts, height, torque):
    if not np.isfinite(height) or height <= 0 or not np.isfinite(com).all():
        raise ValueError("invalid body geometry")
    blocks = []
    cones = []
    for contact in contacts:
        r = (np.asarray(contact.point) - com) / height
        if r.shape != (3,) or not np.isfinite(r).all():
            raise ValueError("invalid contact position")
        F = _rays(contact)
        cones.append(F.T)
        blocks.append(np.c_[F, np.cross(r, F)].T if torque else F.T)
    return np.hstack(blocks), sparse.block_diag(cones, format="csc")


def wrench_target(acc, ldot_per_kg, height):
    b = (np.asarray(acc) - GRAVITY) / G
    if ldot_per_kg is not None:
        b = np.r_[b, np.asarray(ldot_per_kg) / G / height]
    if not np.isfinite(b).all() or b.shape not in ((3,), (6,)):
        raise ValueError("nonfinite or malformed dynamics")
    return b


def _result(error, forces, status, torque):
    return dict(
        status=status,
        force_residual=float(np.linalg.norm(error[:3])),
        moment_residual=float(np.linalg.norm(error[3:])) if torque else None,
        residual=float(np.linalg.norm(error)),
        forces_mg=forces.reshape((-1, 3)),
        torque_enabled=torque,
    )


def _one_cone(b, contacts):
    """Exact Euclidean projection onto one cone shared by exchangeable contacts."""
    point = np.asarray([p.point for p in contacts], float)
    normal = np.asarray([p.normal for p in contacts], float)
    mu = np.asarray([p.mu for p in contacts], float)
    if (
        point.shape != (len(contacts), 3)
        or normal.shape != point.shape
        or not np.isfinite(point).all()
        or not np.isfinite(normal).all()
        or not np.isfinite(mu).all()
        or (mu < 0).any()
        or not all(p.valid for p in contacts)
    ):
        raise ValueError("invalid contact")
    norms = np.linalg.norm(normal, axis=1)
    if (norms < 1e-9).any():
        raise ValueError("invalid contact normal")
    normal /= norms[:, None]
    if np.max(np.abs(normal - normal[0])) > 1e-12:
        return None
    n = normal[0]
    # Coaxial friction cones are nested. For force-only balance, their sum
    # is exactly the largest cone, even when some contacts are frictionless.
    m = mu.max()
    z = b @ n
    tangent = b - z * n
    t = np.linalg.norm(tangent)
    if z >= 0 and t <= m * z:
        projected = b
    elif z + m * t <= 0:
        projected = np.zeros(3)
    else:
        height = (z + m * t) / (1 + m * m)
        projected = height * (n + (m / t) * tangent)
    # The resultant is unique. The individual loads are generally non-identifiable.
    winners = mu == m
    forces = winners[:, None] * (projected / winners.sum())
    return dict(
        _result(projected - b, forces, "solved", False),
        solver="circular_projection",
        distribution="max_mu_representative" if len(contacts) > 1 else "single",
    )


def _optimal(A, b, x):
    if not np.isfinite(x).all() or np.min(x) < -1e-10:
        return False
    gradient = A.T @ (A @ x - b)
    tol = 1e-8 * (1 + np.linalg.norm(A.T @ b, ord=np.inf))
    return bool(gradient.min() >= -tol and np.max(np.abs(x * gradient)) <= tol)


def _mixed_force(b, contacts):
    """Column generation for nonparallel cones, including exact circular-ray optima.

    A contact can add any ray n + mu*u where u is a tangent unit vector.
    The most negative reduced gradient is achieved opposite the tangential
    residual. Stop only with nonnegative reduced gradients for every contact.
    """
    n = np.array([p.normal for p in contacts], float)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    mu = np.array([p.mu for p in contacts])
    blocks = [_rays(p).T for p in contacts]
    for _ in range(48):
        A = np.hstack(blocks)
        solved = lsq_linear(A, b, bounds=(0, np.inf), method="bvls", tol=1e-12, max_iter=500)
        x = np.maximum(solved.x, 0)
        if not solved.success or not _optimal(A, b, x):
            break
        g = A @ x - b
        z = n @ g
        tangent = g - z[:, None] * n
        t = np.linalg.norm(tangent, axis=1)
        bad = np.flatnonzero(z - mu * t < -1e-9 * (1 + np.linalg.norm(b)))
        if not len(bad):
            F = sparse.block_diag(blocks, format="csc") @ x
            return dict(
                _result(g, F, "solved", False), solver="circular_refined", distribution="one_optimum"
            )
        for k in bad:
            ray = n[k] - mu[k] * tangent[k] / max(t[k], 1e-15)
            blocks[k] = np.column_stack([blocks[k], ray])
    raise RuntimeError("mixed cone residual not certified")


def solve_frame(com, acc, ldot_per_kg, contacts, height):
    """Exact shared force cone. For general wrenches verify optimality on the inscribed pyramid."""
    torque = ldot_per_kg is not None
    if height <= 0 or not np.isfinite(height) or np.shape(com) != (3,) or not np.isfinite(com).all():
        raise ValueError("unknown COM or height")
    b = wrench_target(acc, ldot_per_kg, height)
    if not contacts:
        return _result(-b, np.zeros((0, 3)), "flight_check", torque)
    if not torque:
        exact = _one_cone(b, contacts)
        if exact is not None:
            return exact
    try:
        if not torque:
            return _mixed_force(b, contacts)
        A, B = wrench_matrix(np.asarray(com), contacts, height, torque)
        solver = "nnls_verified"
        try:
            x, claimed = nnls(A, b, maxiter=500)
            ok = _optimal(A, b, x) and np.isclose(
                np.linalg.norm(A @ x - b), claimed, atol=1e-9, rtol=1e-7
            )
        except (RuntimeError, np.linalg.LinAlgError):
            ok = False
        if not ok:
            solver = "bvls_verified"
            alt = lsq_linear(A, b, bounds=(0, np.inf), method="bvls", tol=1e-12, max_iter=500)
            x = np.maximum(alt.x, 0)
            if not alt.success or not _optimal(A, b, x):
                raise RuntimeError("non-optimal contact force")
    except (RuntimeError, np.linalg.LinAlgError, ValueError, FloatingPointError):
        return dict(
            status="solver_failed",
            residual=None,
            force_residual=None,
            moment_residual=None,
            forces_mg=None,
            torque_enabled=torque,
        )
    return dict(_result(A @ x - b, B @ x, "solved", torque), solver=solver, distribution="one_optimum")


def solve_phase(com, acc, ldot_per_kg, contacts, height, phase, weight=0.03):
    """Short disputed window only. Require pre-segmentation at impact, lift-off and phase changes."""
    import osqp

    n = len(com)
    torque = ldot_per_kg is not None
    if n < 2 or not (len(phase) == len(contacts) == len(acc) == n) or len(set(phase)) != 1 or weight < 0:
        raise ValueError("phase changed or too short")
    identities = [[(c.name, c.normal, c.mu) for c in row] for row in contacts]
    if not identities[0] or any(x != identities[0] for x in identities[1:]):
        raise ValueError("contact switch")
    blocks = [wrench_matrix(com[i], contacts[i], height, torque) for i in range(n)]
    A = sparse.block_diag([v[0] for v in blocks], format="csc")
    B = sparse.block_diag([v[1] for v in blocks], format="csc")
    b = np.concatenate(
        [wrench_target(acc[i], ldot_per_kg[i] if torque else None, height) for i in range(n)]
    )
    diff = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
    D = sparse.kron(diff, sparse.eye(3 * len(contacts[0]))) @ B
    H = A.T @ A + weight * D.T @ D + 1e-10 * sparse.eye(A.shape[1])
    qp = osqp.OSQP()
    qp.setup(
        P=sparse.triu(H, format="csc"),
        q=-(A.T @ b),
        A=sparse.eye(H.shape[0], format="csc"),
        l=np.zeros(H.shape[0]),
        u=np.full(H.shape[0], np.inf),
        verbose=False,
        eps_abs=1e-7,
        eps_rel=1e-7,
        max_iter=6000,
    )
    res = qp.solve(raise_error=False)
    if res.info.status != "solved" or res.x is None or not np.isfinite(res.x).all():
        return dict(status="solver_failed", cause=res.info.status)
    x = np.maximum(0, res.x)
    return dict(
        status="solved",
        residual=np.linalg.norm((A @ x - b).reshape(n, -1), axis=1),
        forces_mg=(B @ x).reshape(n, -1, 3),
        smoothing=weight,
    )


def impulse(com, velocity, L_per_kg, contacts, height, t):
    """Check net linear and angular impulse about a fixed origin, including gravity."""
    t = np.asarray(t)
    if len(t) < 2 or (np.diff(t) <= 0).any() or len(com) != len(t) or len(contacts) != len(t):
        raise ValueError("impact interval or coverage unknown")
    duration = t[-1] - t[0]
    avg = (velocity[-1] - velocity[0]) / duration
    # z-up gravity contributes a moment about the fixed origin.
    center = np.sum((com[:-1] + com[1:]) * 0.5 * np.diff(t)[:, None], axis=0) / duration
    angular = None
    if L_per_kg is not None:
        H = L_per_kg + np.cross(com, velocity)
        angular = (H[-1] - H[0]) / duration - np.cross(center, avg)
    # The variables here are impulses divided by duration. Only actual contact
    # locations/times contribute rays, with no constant-force assumption.
    return solve_frame(center, avg, angular, [p for row in contacts for p in row], height)


def centroidal(t, positions, rotations, masses, inertias=None, smooth_s=0.075):
    """Segment COMs (m), rotations local-to-world and local inertias (kg m²)."""
    n = len(t)
    weights = np.asarray(masses, dtype=float)
    if n < 5 or np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("need five frames and positive segment masses")
    if positions.shape != (n, len(weights), 3) or not np.isfinite(positions).all():
        raise ValueError("incomplete segment geometry")
    dt = float(np.median(np.diff(t)))
    if dt <= 0 or np.max(np.abs(np.diff(t) - dt)) > dt * 1e-4:
        raise ValueError("split gaps and resample irregular clocks explicitly")
    window = min(n if n % 2 else n - 1, max(5, 2 * round(smooth_s / dt / 2) + 1))

    def filt(x, d=0):
        return savgol_filter(x, window, 3, deriv=d, delta=dt, axis=0, mode="interp")

    mass = weights.sum()
    w = weights / mass
    r, v = filt(positions), filt(positions, 1)
    c = np.einsum("s,nsi->ni", w, r)
    vel = np.einsum("s,nsi->ni", w, v)
    acc = np.einsum("s,nsi->ni", w, filt(positions, 2))
    orbit = np.einsum("s,nsi->ni", w, np.cross(r - c[:, None], v - vel[:, None]))
    spin = L = ldot = None
    if inertias is not None:
        if (
            rotations is None
            or rotations.shape != (n, len(weights), 3, 3)
            or inertias.shape != (len(weights), 3, 3)
            or not np.isfinite(inertias).all()
            or not np.allclose(inertias, np.swapaxes(inertias, -1, -2))
            or np.any(np.linalg.eigvalsh(inertias) < 0)
        ):
            raise ValueError("invalid inertia or rotation")
        dR = rotations[1:] @ np.swapaxes(rotations[:-1], -1, -2)
        omega = Rotation.from_matrix(dR.reshape(-1, 3, 3)).as_rotvec().reshape(n - 1, -1, 3) / dt
        omega = filt(
            np.concatenate(
                (
                    1.5 * omega[:1] - 0.5 * omega[1:2],
                    0.5 * (omega[:-1] + omega[1:]),
                    1.5 * omega[-1:] - 0.5 * omega[-2:-1],
                )
            )
        )
        inertia_world = rotations @ inertias @ np.swapaxes(rotations, -1, -2)
        spin = np.einsum("nsij,nsj->ni", inertia_world, omega) / mass
        L = orbit + spin
        ldot = filt(L, 1)
    return dict(
        com=c,
        velocity=vel,
        acc=acc,
        orbit=orbit,
        spin=spin,
        L=L,
        ldot=ldot,
        window=window,
        guard=window if L is not None else window // 2,
    )


def human_segments(m, sl):
    """Coarse unit-mass prior for diagnostic force checks, not measured subject inertia."""
    names = m.names

    def find(*choices):
        return next((names.index(name) for name in choices if name in names), None)

    pairs = [(m.root, find("Neck"), 0.50), (find("Neck"), find("Head_tip", "Head"), 0.08)]
    for side in ("Left", "Right"):

        def limb(*suffixes, side=side):
            return find(*(side + name for name in suffixes))

        hip, knee, foot = limb("UpLeg", "Hip"), limb("Leg", "Knee"), limb("Foot", "Ankle")
        shoulder, elbow, wrist = limb("Arm", "Shoulder"), limb("ForeArm", "Elbow"), limb("Hand")
        pairs.extend(
            [
                (hip, knee, 0.10),
                (knee, foot, 0.047),
                (foot, limb("ToeBase", "Ankle_tip"), 0.014),
                (shoulder, elbow, 0.028),
                (elbow, wrist, 0.016),
                (wrist, limb("Hand_tip"), 0.005),
            ]
        )
    if any(a is None or b is None for a, b, _ in pairs):
        return None
    centers = np.stack([(m.xyz[sl, a] + m.xyz[sl, b]) * 0.5 for a, b, _ in pairs], axis=1)
    return centers, np.array([w for _, _, w in pairs])
