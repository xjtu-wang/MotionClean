"""Local measurements for the Run factorial study. No production dependencies on this module."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dynamics import G
from .run_intervention import fitted_demand
from .virtual_foot import foot_ids


@dataclass(frozen=True)
class Settings:
    roll_upper: float = 0.010
    roll_lower: float = -0.020
    tangent: float = 0.27
    normal: float = 0.45
    travel: float = 0.035
    roll_s: float = 0.10
    material_points: int = 9
    transfer_s: float = 0.35
    transition_height: float = 0.020
    transition_travel: float = 0.040
    load_cap: float = 4.0
    shape_m: float = 0.002
    impulse: float = 0.14
    mu: float = 0.6
    core_height: float = 0.020

    def __post_init__(self):
        if not all(np.isfinite(x) for x in vars(self).values()) or self.roll_lower > 0:
            raise ValueError("invalid mechanical settings")
        if min(v for k, v in vars(self).items() if k != "roll_lower") < 0 or self.material_points < 2:
            raise ValueError("invalid mechanical limits")


DEFAULT = Settings()


def landmarks(t):
    """Time, left/right foot, heel/toe, world XY and signed height. No ground clamping."""
    ids = foot_ids(t.f)
    heel = np.concatenate([t.heel_xy, t.z[:, 2:, None]], axis=2)
    toe = np.concatenate([t.f["sites"][:, ids, :2], t.z[:, :2, None]], axis=2)
    return np.stack([heel, toe], axis=2)


def roll_profile(anchor_first, dt, params=DEFAULT):
    """Track material points inwards from a supported frame.

    The same fraction of the sole must be near the plane and move little
    between the two samples. A rolling foot can switch fractions between
    adjacent pairs. An arbitrary moving closest point cannot prove no slip.
    """
    soles = np.asarray(anchor_first, float)
    if soles.ndim != 3 or soles.shape[1:] != (2, 3) or len(soles) < 2 or dt <= 0 or not np.isfinite(dt):
        raise ValueError("expected an anchor and one or more foot poses")
    k = len(soles) - 1
    candidates = np.linspace(0, 1, params.material_points)
    xyz = soles[:, 0:1] + (soles[:, 1:2] - soles[:, 0:1]) * candidates[None, :, None]
    ok = np.isfinite(xyz).all(2)
    low = (xyz[:, :, 2] >= params.roll_lower) & (xyz[:, :, 2] <= params.roll_upper)
    floor = np.min(soles[:, :, 2], axis=1)
    valid = ok & low & (floor[:, None] >= params.roll_lower)
    d = np.diff(xyz, axis=0) / dt
    v = np.linalg.norm(d[:, :, :2], axis=2)
    active = valid[1:] & valid[:-1] & (abs(d[:, :, 2]) <= params.normal) & (v <= params.tangent)
    # A sample must remain connected to the same side's trusted boundary.
    xy = np.linalg.norm(xyz[1:, :, :2] - xyz[0:1, :, :2], axis=2)
    active &= xy <= params.travel
    active &= (np.arange(1, k + 1) * dt <= params.roll_s + 1e-9)[:, None]
    on = np.logical_and.accumulate(active.any(1))
    location = np.argmin(np.where(active, v, np.inf), axis=1)
    return on, np.where(on, candidates[location], np.nan)


def phase_acc(points, dt):
    """Constant unconstrained acceleration within one observed phase, in m/s².

    Fit all three coordinates. Fewer than three samples say nothing about
    curvature. Do not extrapolate a gravity trajectory to fill the phase.
    """
    points = np.asarray(points, float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("invalid phase")
    if len(points) < 3 or not np.isfinite(points).all():
        return np.full(3, np.nan)
    tt = (np.arange(len(points)) - (len(points) - 1) / 2) * dt
    col = 0.5 * (tt**2 - np.mean(tt**2))
    return col @ (points - points.mean(0)) / (col @ col)


def force_projection(required, cap, mu):
    """Closest admissible impulse density for each sample, normalized by mg.

    The cap is an assumption, never a measurement. An interior flight has
    zero contact capacity. Clamp the optimal normal before its tangential
    component to enforce both the circular cone and the vertical ceiling.
    """
    req = np.asarray(required, float)
    bounds = np.broadcast_to(cap, (len(req),))
    if (
        req.shape != (len(req), 3)
        or not (np.isfinite(req).all() and np.isfinite(bounds).all() and np.isfinite(mu))
        or mu < 0
        or np.any(bounds < 0)
    ):
        raise ValueError("non-finite or negative force constraints")
    norm = np.linalg.norm(req[:, :2], axis=1)
    z = req[:, 2]
    normal = np.clip(np.where(norm <= mu * z, z, (mu * norm + z) / (1 + mu * mu)), 0, bounds)
    factor = np.minimum(1.0, mu * normal / np.maximum(norm, 1e-30))
    return np.column_stack([factor[:, None] * req[:, :2], normal])


def shape_error(com, forces, dt):
    """RMS and peak change to raw COM implied by the proposed force sequence.

    With the two adjacent samples included, reconstruct using Δ²c = (f-g)dt².
    Fit only translation and constant velocity to the original COM positions.
    The reported error is for one feasible force proposal, not a global minimum.
    """
    com = np.asarray(com, float)
    forces = np.asarray(forces, float)
    if (
        len(com) < 3
        or com.shape != (len(forces) + 2, 3)
        or forces.shape != (len(forces), 3)
        or dt <= 0
        or not np.isfinite(dt)
    ):
        raise ValueError("invalid boundary data")
    if not (np.isfinite(com).all() and np.isfinite(forces).all()):
        raise ValueError("missing COM or force")
    c = np.zeros_like(com)
    c[2:] = np.cumsum(np.cumsum((forces - [0, 0, 1]) * G * dt * dt, axis=0), axis=0)
    t = np.arange(len(c)) - (len(c) - 1) * 0.5
    r = com - c
    residue = r - r.mean(0) - t[:, None] * (t @ r) / (t @ t)
    err = np.linalg.norm(residue, axis=1)
    return float(np.sqrt(np.mean(err**2))), float(err.max())


def phase_profile(com, dt, offset, n, side):
    """Use samples from the given phase only. Fit short stance ends separately."""
    result = np.full((n, 3), np.nan)
    ii = 0
    while ii < n:
        jj = ii + 1
        while jj < n and side[jj] == side[ii]:
            jj += 1
        # The caller provides up to four confirmed contact samples at each
        # end, excluding foreign stance, a level change and all invalid data.
        a = 0 if ii == 0 and side[ii] == -1 else ii + offset
        b = len(com) if jj == n and side[ii] == 1 else jj + offset
        if side[ii] == 0:
            result[ii:jj] = phase_acc(com[a:b], dt)
        else:
            radius = max(2, round(0.066667 / dt))
            for k in range(ii, jj):
                left = max(a, min(k + offset - radius, b - 2 * radius - 1))
                right = min(b, left + 2 * radius + 1)
                result[k] = phase_acc(com[left:right], dt)
        ii = jj
    return result


def diagnostics(points, dt, above):
    """Report curvature, position and local high-frequency residuals only for a unique flight core."""
    ids = np.flatnonzero(above)
    if len(ids) < 4 or ids[-1] - ids[0] + 1 != len(ids):
        return 0, np.nan, np.nan
    x = points[ids]
    if not np.isfinite(x).all():
        return 0, np.nan, np.nan
    bias = np.linalg.norm(fitted_demand(x, dt))
    forces = np.diff(x, n=2, axis=0) / (G * dt**2) + [0, 0, 1]
    alternating = np.linalg.norm(np.diff(forces, axis=0), axis=1).max()
    return len(ids), float(bias), float(alternating)
