"""Translation controls with identical foot trajectories and different required COM forces."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .dynamics import G, human_segments
from .kinematics import com_prior
from .scene_controls import _motion, control_motion

PROFILES = ("gravity", "uniform", "lateral", "cancel75", "cancel45")


@lru_cache(maxsize=3)
def _body(fps):
    m = control_motion("static", fps)
    centers, mass = human_segments(m, slice(0, 1))
    mass = mass / mass.sum()
    root = m.xyz[0, m.root, 1:]
    # All arms stay in the neutral posture. Motion in the sagittal plane.
    upper = mass.copy()
    upper[[2, 3, 4, 8, 9, 10]] = 0
    fixed = upper @ (centers[0, :, 1:] - root)
    return m, mass, fixed


def pelvis(target, ankles, mass, fixed):
    """Solve two-link IK and the prescribed 14-segment COM concurrently."""

    def legs(root):
        delta = ankles - root[:, None, :]
        length = np.linalg.norm(delta, axis=2)
        if (length > 0.86 + 1e-10).any() or (length < 1e-6).any():
            raise ValueError("unreachable control")
        offset = np.sqrt(np.maximum(0, 0.43**2 - (length / 2) ** 2))
        knee = 0.5 * delta + delta[:, :, [1, 0]] * [-1, 1] * (offset / length)[:, :, None]
        contributions = (
            mass[2] * knee / 2 + mass[3] * (knee + delta) / 2 + mass[4] * (delta + [0.08, -0.04])
        )
        return fixed + contributions.sum(1)

    root = target - [0.04, 0.13]
    for _ in range(24):
        correction = target - (root + legs(root))
        root += correction
        if np.abs(correction).max() < 1e-12:
            break
    np.testing.assert_allclose(root + legs(root), target, atol=2e-10, rtol=0)
    return root


def exchange(fps=30, *, empty=3, height=0.015, speed=0.9, profile="gravity", reverse=False, sweep=0.0):
    """Takeoff at time zero, landing at T. Height is the first toe rise at 30 Hz.

    Only the point-mass translation is prescribed. No assumption about
    angular feasibility or whether such a movement is easy for a human.
    """
    if (
        fps not in (30, 60, 120)
        or not 1 <= empty <= 5
        or profile not in PROFILES
        or not 0.002 <= height <= 0.065
        or not 0 <= sweep <= 0.20
    ):
        raise ValueError("control parameters")
    base, mass, fixed = _body(fps)
    dt = 1 / fps
    t = (np.arange(len(base.frames)) - 3 * fps) * dt
    T = (empty + 1) / 30
    air = (t > 0) & (t < T - 1e-10)
    # A point follows a smooth high arc once away from the stance.
    u = np.column_stack([t, T - t])
    z = np.where(u > 0, 0.10 * np.sin(np.minimum(np.arcsin(height / 0.10) * 30 * u, np.pi / 2)), 0.0)
    taper = np.clip((u - 0.4) / 0.35, 0, 1)
    z *= 1 - taper**2 * (3 - 2 * taper)
    y = np.broadcast_to([-0.105, 0.105], z.shape) + sweep * np.sin(
        np.clip(u, 0, 0.20) * np.pi / 0.40
    ) * [1, -1]
    ankles = np.stack([y, z + 0.08], axis=2)
    # End poses at the height and speed dictated by the supported phase.
    d = np.maximum(-t, t - T)
    coast = 0.11
    w = np.minimum(np.maximum(d, 0.0), coast)
    sign = np.sign(t - 0.5 * T)
    path = np.where(air, t - T / 2, sign * (T / 2 + w - 0.5 * w * w / coast))
    center = np.stack([speed * path, np.full(len(t), 0.886)], axis=1)
    g = 0 if profile == "uniform" else G
    lift = np.where(air, 0.5 * g * t * (T - t), -0.5 * g * T * (w - 0.5 * w * w / coast))
    center[:, 1] += lift
    if profile == "lateral":
        center[:, 0] -= 0.3 * lift
    if profile.startswith("cancel"):
        # Integrated velocity change vanishes for two opposite pulses.
        # Keep all endpoint and stance positions exactly unchanged.
        idx = np.flatnonzero(air)
        if len(idx) < 2:
            raise ValueError("need two opposite samples")
        i = (len(idx) - 2) // 2
        center[idx[i : i + 2], 0] += np.array([-1, 1]) * int(profile[6:]) * 0.01 * G * dt**2 / 3
    if reverse:
        ankles = ankles[:, ::-1].copy()
    raw = base.raw.copy()
    root = pelvis(center, ankles, mass, fixed)
    raw[:, 1:3] = root
    channels = [(n.name, c) for n in base.nodes for c in n.channels]
    for s, side in enumerate(("Left", "Right")):
        dy, dz = (ankles[:, s] - root).T
        theta = np.arctan2(dy, -dz)
        phi = np.arccos(np.clip(np.hypot(dy, dz) / 0.86, 0, 1))
        for label, val in (("Hip", theta + phi), ("Knee", -2 * phi), ("Ankle", phi - theta)):
            raw[:, channels.index((side + label, "Xrotation"))] = np.rad2deg(val)
    m = _motion(base, base.nodes, raw, fps)
    np.testing.assert_allclose(com_prior(m)[:, 1:], center, atol=1e-9, rtol=0)
    for s, side in enumerate(("Left", "Right")):
        toe = m.xyz[:, m.names.index(side + "Ankle_tip"), 1:]
        np.testing.assert_allclose(toe, ankles[:, s] + [0.16, -0.08], atol=1e-10, rtol=0)
        idx = m.names.index(side + "Ankle")
        heel = m.xyz[:, idx] + m.world[:, idx] @ np.array([0, -0.04, -0.08])
        np.testing.assert_allclose(heel[:, 1:], ankles[:, s] + [-0.04, -0.08], atol=1e-10, rtol=0)
    if not np.all(ankles[air, :, 1] > 0.08):
        raise ArithmeticError("not airborne")
    return m, air, np.min(ankles[:, :, 1] - 0.08, axis=1)
