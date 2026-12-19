"""Paired analytic foot kinematics and independent contact/flight targets for D."""

from __future__ import annotations

import numpy as np

from .scene_controls import _motion, control_motion


def heel_rock(
    fps,
    duration=0.12,
    angle=8.0,
    gap=0.012,
    *,
    tilted=False,
    hold_s=0.0,
    pelvis_y=-0.09,
    tilt_start=0.78,
    tilt_width=0.55,
):
    """Two rigid feet rotate about fixed heel axes, or lift by a known positive gap.

    The unsupported version is a prescribed trajectory, not free fall. A hypothetical
    external support can realize the non-ballistic COM acceleration. Pose is
    constructed by analytic IK and contact truth never goes to the classifier.
    hold_s inserts a static dwell at peak pitch between the two half pulses.
    """
    if (
        not np.isfinite([gap, duration, angle, hold_s, pelvis_y, tilt_start, tilt_width]).all()
        or tilt_start < 0
        or tilt_width <= 0
        or gap < 0
        or not 0 < duration < 1
        or not 0 < angle <= 30
        or not 0 <= hold_s <= 1
    ):
        raise ValueError("control range")
    base = control_motion("static", fps)
    t = base.time
    offset = t - 3
    if hold_s:
        offset = np.sign(offset) * np.maximum(0.0, abs(offset) - hold_s / 2)
    u = np.where(abs(offset) < duration * 0.5, np.cos(np.pi * offset / duration) ** 2, 0.0)
    v = np.clip((abs(t - 3) - tilt_start) / tilt_width, 0.0, 1.0) if tilted else np.zeros_like(t)
    v = v * v * (3 - 2 * v)
    beta = -np.deg2rad(3) * v
    alpha = np.deg2rad(angle) * u + beta
    heel = gap * u - 0.20 * np.sin(beta)
    # Heel relative to ankle is (0,-.04,-.08); toe is (0,.16,-.08).
    y = -0.04 + 0.04 * np.cos(alpha) - 0.08 * np.sin(alpha)
    z = heel + 0.04 * np.sin(alpha) + 0.08 * np.cos(alpha)
    raw = base.raw.copy()
    raw[:, 1] = pelvis_y + 0.31 * v
    raw[:, 2] = 0.909 - 0.0124 * v
    theta = np.arctan2(y - raw[:, 1], raw[:, 2] - z)
    reach = np.hypot(y - raw[:, 1], raw[:, 2] - z) / 0.86
    if np.max(reach) > 1:
        raise ValueError("unreachable leg pose")
    phi = np.arccos(reach)
    ch = [(n.name, c) for n in base.nodes for c in n.channels]
    for side in ("Left", "Right"):
        for part, r in (("Hip", theta + phi), ("Knee", -2 * phi), ("Ankle", phi - theta + alpha)):
            raw[:, ch.index((side + part, "Xrotation"))] = np.rad2deg(r)
    m = _motion(base, base.nodes, raw, fps)
    for side in ("Left", "Right"):
        i = m.names.index(side + "Ankle")
        xyz = m.xyz[:, i] + m.world[:, i] @ np.array([0, -0.04, -0.08])
        np.testing.assert_allclose(xyz[:, 1], -0.04, atol=1e-10)
        np.testing.assert_allclose(xyz[:, 2], heel, atol=1e-10)
        np.testing.assert_allclose(
            m.xyz[:, m.names.index(side + "Ankle_tip"), 2], heel + 0.20 * np.sin(alpha), atol=1e-10
        )
    return m, u >= 0.5 - 1e-9, heel
