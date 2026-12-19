"""Can one input admit both a level sole and a step under different heel offsets?

No measurements are changed. Each trajectory is evaluated under two different
geometries, without allowing the chosen shoe to change during the trajectory.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from motionclean.dynamics import G
from motionclean.gait_contrasts import generate
from motionclean.gait_controls import wave
from motionclean.kinematics import com_prior

L = 0.20
STEP = 0.42
S = 7 / 30
T = 5 / 30


def bounds(kind):
    a = 5 if kind == "box" else 6
    b = 8 if kind == "box" else 7
    return (a - 0.5) * STEP + 0.01, (b - 0.5) * STEP + 0.01


def floor(y, kind, h):
    a, b = bounds(kind)
    return np.where((y >= a) & (y <= b), h, 0.0)


def heights(heel, toe, theta):
    """The two candidate rear points are fixed in ankle coordinates."""
    step = toe - heel
    np.testing.assert_allclose(np.linalg.norm(step, axis=-1), L, atol=1e-9, rtol=0)
    c, s = np.cos(theta), np.sin(theta)
    # The heel on the flat interpretation is toe - Rot(-theta) * (toe - heel).
    return toe - step @ np.array([[c, -s], [s, c]])


def clearance(kind, h, heel, toe):
    a, b = bounds(kind)
    high = (heel[..., 0] <= b) & (toe[..., 0] >= a)
    # Even a toe reaching the wall requires the whole sole over the top.
    return np.minimum(heel[..., 1], toe[..., 1]) - np.where(high, h, 0.0)


def dense_check(kind, h):
    u = np.linspace(0.0, 1.0, 6001)
    g = wave(u)
    theta = np.arcsin(h / L)
    for k in range(-2, 16):
        y = k * STEP - 0.09
        z = float(floor(y, kind, h))
        end_z = float(floor(y + 2 * STEP, kind, h))
        a = (1 - g) * np.arcsin((h - z) / L) + g * np.arcsin((h - end_z) / L)
        heel = np.stack([y + 2 * STEP * g, z + (end_z - z) * g + 0.1 * np.sin(np.pi * u) ** 2], axis=1)
        toe = heel + L * np.stack([np.cos(a), np.sin(a)], axis=1)
        other = heights(heel, toe, theta)
        if (
            min(clearance(kind, h, heel, toe).min(), (other[:, 1] - h).min(), (toe[:, 1] - h).min())
            < -1e-9
        ):
            raise ArithmeticError("swing intersects the chosen floor")


def check(spec):
    panel, kind, h, hz, p = spec
    c = generate((panel, kind, h, hz, p, dict(align_toes=True)))
    m = c.motion
    theta = np.arcsin(h / L)
    # Only the measured ankle and a measured rigid tip determine both rear points.
    ankles = m.xyz[:, [m.names.index(x + "Ankle") for x in ("Left", "Right")], 1:]
    toes = m.xyz[:, [m.names.index(x + "Ankle_tip") for x in ("Left", "Right")], 1:]
    r = toes - ankles
    direction = (0.16 * r + 0.08 * np.stack([-r[..., 1], r[..., 0]], axis=2)) / (0.16**2 + 0.08**2)
    heel = toes - L * direction
    other = heights(heel, toes, theta)
    np.testing.assert_allclose(c.heel, heel, atol=2e-9, rtol=0)
    level = np.minimum(toes[..., 1], other[..., 1])
    if level.min() < h - 2.0e-9 or clearance(kind, h, heel, toes).min() < -2.0e-9:
        raise ArithmeticError("heel below floor")
    idx = np.flatnonzero(c.phase < 1.0e-8)
    side = c.step[idx] % 2
    np.testing.assert_allclose(level[idx, side], h, atol=2e-9, rtol=0)
    np.testing.assert_allclose(heel[idx, side, 1], floor(heel[idx, side, 0], kind, h), atol=2e-9, rtol=0)
    for k in np.unique(c.step[idx]):
        rows = idx[c.step[idx] == k]
        for point in (heel, other, toes):
            if np.ptp(point[rows, k % 2], axis=0).max() > 2.0e-9:
                raise ArithmeticError("support moved")

    # Both interpretations share the exact same COM curve. Report only
    # translational compatibility with a unilateral vertical force.
    def ground(k):
        return floor(k * STEP - 0.09, kind, h if panel == "aligned" else 0.0)

    time = (np.arange(len(m.frames)) - p) / hz
    step = c.step
    local = time - step * (S + T)
    u = np.clip(local / S, 0.0, 1.0)
    z = ground(step)
    v0 = (z - ground(step - 1)) / T - 0.5 * G * T
    v1 = (ground(step + 1) - z) / T + 0.5 * G * T
    t = np.clip(local - S, 0.0, T)
    target = 0.88 + z + S * u * (1 - u) * ((1 - u) * v0 - u * v1) + v1 * t - 0.5 * G * t * t
    centers = com_prior(m)
    np.testing.assert_allclose(centers[:, 2], target, rtol=0, atol=2.0e-9)
    np.testing.assert_allclose(np.diff(centers[:, :2], n=2, axis=0), 0, rtol=0, atol=2.0e-9)
    # Linear in u, so the endpoints bound the entire support phase.
    normal = 1 + np.stack([-4 * v0 - 2 * v1, 2 * v0 + 4 * v1]) / (S * G)
    if normal.min() <= 0 or normal.max() > 4:
        raise ArithmeticError("unavailable normal load")
    return len(idx), normal.min(), normal.max()


def proof():
    cases = []
    for kind, h in itertools.product(("box", "curb"), (0.021, 0.04, 0.05)):
        dense_check(kind, h)
        for panel, hz, phase in itertools.product(("aligned", "squat"), (30, 60, 120), (0.0, 0.43)):
            cases.append(check((panel, kind, h, hz, phase)))
    return dict(
        cases=len(cases),
        supported_samples=sum(r[0] for r in cases),
        min_normal_bw=min(r[1] for r in cases),
        max_normal_bw=max(r[2] for r in cases),
        observations_changed=0,
        torque_checked=False,
    )


if __name__ == "__main__":
    print(json.dumps(proof(), indent=2))
