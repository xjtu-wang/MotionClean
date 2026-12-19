"""Controlled cyclic foot motion and an independently specified whole COM.

Set the height of each physical landing. The two limbs follow matching IK
solutions. No contact, velocity, load or stair labels enter the detector.
Controls check translation and geometry, not full-body torque feasibility.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dynamics import G
from .kinematics import com_prior
from .run_ik import _body, pelvis
from .scene_controls import _motion


@dataclass
class Control:
    motion: object
    step: np.ndarray
    phase: np.ndarray
    target: np.ndarray
    heel: np.ndarray
    toe: np.ndarray
    level: np.ndarray
    transition: np.ndarray
    support: np.ndarray
    air: np.ndarray
    loaded: np.ndarray


def wave(u):
    x = np.clip(u, 0.0, 1.0)
    return x**3 * (10 + x * (-15 + 6 * x))


def sequence(
    kind="gravity",
    rise=0.0,
    fps=30,
    *,
    stride=12,
    airtime=5,
    speed=1.05,
    clearance=0.10,
    phase=0.0,
    steep=False,
    count=3,
    repeats=1,
    origin=0.0,
    low_gap=None,
    align_toes=False,
    pitch_heel=0.0,
    pitch_fraction=1.0,
    pitch_wave=0.0,
    prevent_dip=False,
    com_height=0.88,
    gap_profile=None,
    running_slope=False,
    missed_stance=0.0,
    toe_progress_mm=0.0,
):
    """The two duration arguments count *30 Hz* intervals irrespective of output FPS."""
    if fps not in (30, 60, 120) or not 0 < airtime < stride or not 0 <= phase < 1 or repeats < 1:
        raise ValueError("invalid timing")
    if (
        not np.isfinite(missed_stance)
        or not 0 <= missed_stance <= 0.05
        or (missed_stance and kind != "gravity")
    ):
        raise ValueError("missed stance requires a flat gravity reference")
    if not (0 <= pitch_fraction <= 1 and abs(pitch_wave) <= 0.05) or (
        not align_toes and (pitch_fraction != 1 or pitch_wave != 0)
    ):
        raise ValueError("pitch perturbations require the aligned geometry")
    m, mass, fixed = _body(fps)
    if repeats > 1:
        m = _motion(m, m.nodes, np.tile(m.raw, (repeats, 1)), fps)
    h = stride / 30
    T = airtime / 30
    S = h - T
    length = speed * h
    t = (np.arange(len(m.frames)) - phase) / fps
    i = np.floor(t / h + 1e-10).astype(int)
    d = t - h * i
    q = np.clip((d - S) / T, 0.0, 1.0)
    u = np.clip(d / S, 0.0, 1.0)
    start = 12 if repeats > 1 else 5

    def ground(k):
        if kind == "stair":
            return rise * np.clip(k - start + 1, 0, 4)
        if kind == "box":
            return rise * ((k >= start) & (k < start + count))
        if kind == "curb":
            return rise * (k == 6)
        if kind == "alternate":
            return rise * (k % 2)
        if kind == "ramp":
            return rise * k
        return np.zeros_like(k, dtype=float) + origin

    prev, z, next_z = ground(i - 1), ground(i), ground(i + 1)
    if running_slope and kind not in ("gravity", "box", "stair", "curb", "ramp"):
        raise ValueError("continuous running grade requires explicit geometry")
    vy0 = (z - prev) / T - 0.5 * G * T
    vy1 = (next_z - z) / T + 0.5 * G * T
    flight = (i == 5) if kind != "hover" else np.ones_like(i, bool)
    factor = np.ones_like(t)
    if kind in ("stall", "hover"):
        factor[flight] = 0.0
        vy1[flight] = 0.0
        vy0[np.roll(flight, 1) if kind == "hover" else i == 6] = 0.0
    if not np.isfinite(com_height) or com_height <= 0:
        raise ValueError("positive COM height required")
    center_z = (
        com_height
        + z
        + (next_z - z) * q
        + S * u * (1 - u) * ((1 - u) * vy0 - u * vy1)
        + factor * 0.5 * G * T**2 * q * (1 - q)
    )
    if running_slope:
        # Use the same support and flying times on either side of a
        # step. Change the climbing velocity only while supported.
        left = (z - prev) / h
        right = (next_z - z) / h
        grade = z + S * ((u - 0.5) * left + 0.5 * u * u * (right - left)) + q * T * right
        center_z = com_height + grade + S * u * (1 - u) * (-0.5 * G * T) + 0.5 * G * T * T * q * (1 - q)
    center_y = speed * (t - S / 2)
    if kind == "lateral":
        center_y -= flight * rise * 0.5 * G * T**2 * q * (1 - q)
    elif kind == "oscillate":
        center_y += flight * rise * np.sin(q * 2 * np.pi) ** 3
    elif kind == "opposed":
        j = np.flatnonzero(flight & (q > 1e-6) & (q < 1 - 1e-6))
        sign = (-1.0) ** np.arange(len(j))
        if len(j) < 2:
            raise ValueError("not enough samples")
        sign -= sign.mean()
        D = np.diff(np.eye(len(j) + 2), n=2, axis=0)[:, 1:-1]
        center_y[j] += np.linalg.solve(D, sign * rise * G / fps**2)
    elif kind not in ("curb", "gravity", "stall", "hover", "box", "alternate", "stair", "ramp", "toe"):
        raise ValueError(kind)

    target = np.column_stack([center_y, center_z])
    heel = []
    toe = []
    soles = []
    rotations = []
    for side in (0, 1):
        k = i - (i - side) % 2
        v = np.clip((t - k * h - S) / (2 * h - S), 0.0, 1.0)
        g = wave(v)
        y = k * length + 2 * length * g - 0.05
        lift = clearance * np.sin(np.pi * v) ** (1 if steep else 2)
        if low_gap is not None:
            elapsed = t - k * h - S
            lift = (
                low_gap * wave(elapsed * 30) * wave((h + T - elapsed) * 30)
                + clearance * np.sin(np.pi * np.clip((elapsed - T) / S, 0.0, 1.0)) ** 2
            )
        if gap_profile is not None:
            # Test one unequal-height interval on the same displacement
            # path. q is zero on support, including both tied endpoints.
            if low_gap is None or kind != "gravity":
                raise ValueError("height variations require a low flat control")
            first, last, bulge = gap_profile
            profile = first + (last - first) * q + bulge * np.sin(np.pi * q) ** 2
            if not (np.isfinite(profile) & (profile > 0)).all():
                raise ValueError("invalid foot height")
            local = (i == 5) & (q > 1e-6) & (q < 1 - 1e-6)
            lift[local] += (
                (profile[local] - low_gap)
                * wave(elapsed[local] * 30)
                * wave((h + T - elapsed[local]) * 30)
            )
        foot_z = ground(k) + (ground(k + 2) - ground(k)) * g + lift
        if missed_stance:
            # No platform. At step 6 this foot stops at a prescribed
            # positive height. Neither COM nor the swing timing changes.
            foot_z += missed_stance * ((k == 6) * (1 - g) + (k + 2 == 6) * g)
        angle = np.zeros_like(y)
        if running_slope and kind == "ramp":
            if length <= 0:
                raise ValueError("positive run required")
            angle[:] = np.arctan(rise / length)
        if toe_progress_mm:
            if kind != "ramp" or rise != 0 or not 0 < toe_progress_mm <= 50:
                raise ValueError("toe progress requires a flat reference")
            # Hold the heel at floor height. Interpolate pitch during swing.
            lift_mm = toe_progress_mm * np.clip((k + 2 * g) / max(1, int(6 * repeats / h) - 1), 0.0, 1.0)
            angle = np.arcsin(lift_mm / 200.0)
        if kind == "toe" and side == 0:
            angle = np.arcsin(np.clip(rise / 0.2, -1, 1)) * (
                wave((t - 4.75 * h) / (0.9 * h)) - wave((t - 6.75 * h) / (0.9 * h))
            )
        if align_toes:
            if kind not in ("curb", "box", "stair") or (abs(ground(k + 2) - ground(k)) > 0.18).any():
                raise ValueError("level change")
            top = max(0.0, rise * (4 if kind == "stair" else 1))
            if max(np.max(np.abs(top - ground(zs))) for zs in (k, k + 2)) > 0.18:
                raise ValueError("pitch outside control")
            angle = (1 - g) * np.arcsin((top - ground(k)) / 0.20) + g * np.arcsin(
                (top - ground(k + 2)) / 0.20
            )
            if pitch_fraction != 1 or pitch_wave != 0:
                angle = np.arcsin(np.sin(angle) * pitch_fraction) + pitch_wave * np.sin(6 * np.pi * t)
        if pitch_heel:
            if kind != "gravity" or align_toes or abs(pitch_heel) > 0.08:
                raise ValueError("heel only on flat ground")
            # Rise at the heel, pivot about a toe that stays on z=0.
            dz = pitch_heel * ((1 - g) * (k == 6) + g * (k + 2 == 6))
            angle = -np.arcsin(dz / 0.2)
            foot_z += dz
        if prevent_dip:
            if not align_toes or pitch_heel:
                raise ValueError("tip constraint only applies to aligned terrain")
            angle = np.maximum(angle, 0.0)
        sa, ca = np.sin(angle), np.cos(angle)
        heel.append(np.column_stack([y - 0.04, foot_z]))
        toe.append(np.column_stack([y - 0.04 + 0.20 * ca, foot_z + 0.20 * sa]))
        soles.append(np.column_stack([y - 0.04 + 0.04 * ca - 0.08 * sa, foot_z + 0.04 * sa + 0.08 * ca]))
        rotations.append(angle)
    ankles = np.stack(soles, axis=1)
    # The fixed midpoint in pelvis() assumes a horizontal foot.
    # Rotation changes the COM by half the rotated ankle-to-toe offset.
    pitch = sum(
        mass[4]
        * np.column_stack(
            [0.08 * (np.cos(x) - 1) + 0.04 * np.sin(x), 0.08 * np.sin(x) + 0.04 * (1 - np.cos(x))]
        )
        for x in rotations
    )
    pos = pelvis(target - pitch, ankles, mass, fixed)
    raw = m.raw.copy()
    raw[:, 1:3] = pos
    channels = [(o.name, key) for o in m.nodes for key in o.channels]
    for j, side in enumerate(("Left", "Right")):
        dy, dz = (ankles[:, j] - pos).T
        theta = np.arctan2(dy, -dz)
        phi = np.arccos(np.clip(np.hypot(dy, dz) / 0.86, 0, 1))
        for label, angle in (
            ("Hip", theta + phi),
            ("Knee", -2 * phi),
            ("Ankle", phi - theta + rotations[j]),
        ):
            raw[:, channels.index((side + label, "Xrotation"))] = np.rad2deg(angle)
    result = _motion(m, m.nodes, raw, fps)
    body = com_prior(result)
    np.testing.assert_allclose(body[:, 1:], target, atol=2e-9, rtol=0)
    for j, side in enumerate(("Left", "Right")):
        np.testing.assert_allclose(
            result.xyz[:, result.names.index(side + "Ankle_tip"), 1:], toe[j], atol=2e-9, rtol=0
        )
    if prevent_dip:
        keys = np.flatnonzero(q < 1e-6)
        active = i[keys] % 2
        seen = result.xyz[
            keys,
            np.array([result.names.index(side + "Ankle") for side in ("Left", "Right")])[active],
            1:,
        ]
        tips = np.stack(toe, axis=1)[keys, active]
        # Invert the two-dimensional rigid toe vector to recover the heel.
        vec = tips - seen
        unit = (0.16 * vec + 0.08 * np.column_stack([-vec[:, 1], vec[:, 0]])) / (0.16**2 + 0.08**2)
        point = tips - 0.20 * unit
        np.testing.assert_allclose(point, np.stack(heel, axis=1)[keys, active], atol=2e-9, rtol=0)
        np.testing.assert_allclose(point[:, 1], z[keys], atol=2e-9, rtol=0)
        if (tips[:, 1] < z[keys] - 1e-9).any():
            raise ArithmeticError("support penetration")
    air = (q > 1e-6) & (q < 1 - 1e-6) & flight
    support = (i == 6) & (q < 1e-6)
    transition = ((i == 5) & (q > 1e-6)) | (i == 6)
    if kind == "box":
        support = (i >= start) & (i < start + count) & (q < 1e-6)
        transition = ((i == start - 1) & (q > 1e-6)) | ((i >= start) & (i < start + count))
    if kind in ("stair", "alternate", "ramp"):
        transition = (i >= 3) & (i <= 9)
        support = transition & (q < 1e-6)
    if kind in ("gravity", "stall", "hover", "lateral", "opposed", "oscillate"):
        transition = air
        support = np.zeros_like(air)
    loaded = np.linalg.norm(np.diff(body, n=2, axis=0) * fps**2 / G + [0, 0, 1], axis=1) > 0.5
    return Control(
        result,
        i,
        q,
        target,
        np.stack(heel, 1),
        np.stack(toe, 1),
        z,
        transition,
        support,
        air,
        np.r_[False, loaded, False],
    )
