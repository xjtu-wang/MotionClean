"""Reproducible short-flight fixture from the independent 60-example review.

Solve sagittal two-link IK at each sample. Only the trajectory of the
reference point-mass COM inside the flight is prescribed. Landing contacts
and the transition into the flight are evaluated, not presumed correct.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .dynamics import G
from .kinematics import com_prior
from .scene_controls import _motion, _ramp, control_motion

GRID = tuple(product(range(1, 6), (0.9, 1.2, 1.5), (0.003, 0.013, 0.028, 0.045)))


def runner(
    n,
    velocity,
    gap,
    *,
    fps=30,
    interval=0.17,
    travel=0.24,
    brake=0.0,
    arc=1.0,
    horizontal=0.0,
    alternate=0.0,
    step=0.0,
    fast_rise=None,
    smooth_width=None,
    wave_m=0.0,
):
    if (
        fps not in (30, 60, 120)
        or n not in range(1, 6)
        or not 0 <= gap < 0.08
        or brake < 0
        or velocity <= 0
        or not np.isfinite(
            [velocity, gap, interval, travel, brake, arc, horizontal, alternate, step, wave_m]
        ).all()
        or interval <= 0
    ):
        raise ValueError("control parameters")
    # Keep the time between the two landing endpoints constant across rates.
    base = control_motion("static", fps)
    dt = 1 / fps
    launch = 2 * fps
    land = launch + (n + 1) * (fps // 30)
    count = land - launch - 1
    time = (base.frames - launch) * dt
    duration = (count + 1) * dt
    progress = np.column_stack((time, duration - time))
    swing = _ramp(progress, 0, interval)
    y = np.array([-0.0365, 0.0365]) + swing * [travel, -travel]
    z = np.where(progress > dt * 0.01, gap + (0.08 - gap) * swing, 0.0)
    if smooth_width is not None:
        if not 0 < smooth_width < 1 or fast_rise is not None:
            raise ValueError("invalid swing")
        u = np.clip(progress / smooth_width, 0, 1)
        z = 0.08 * u**3 * (10 - 15 * u + 6 * u**2)
    if fast_rise is not None:
        if not 0 < fast_rise < 0.08:
            raise ValueError("rise must be between zero and eight cm")
        z = np.interp(
            progress * 30, [-100, 0, 1, 2, 3, 6, 300], [0.0, 0.0, fast_rise, 0.080, 0.085, 0.100, 0.100]
        )
    z *= 1 - _ramp(progress - duration, 0.28, 0.19)
    z += step * _ramp(time, 0, duration)[:, None]
    travel_t = np.clip(time, 0, duration)
    t = time - duration / 2
    raw = base.raw.copy()
    raw[:, 1] = 0.16 * np.tanh(velocity * t / 0.16)
    raw[:, 2] = 0.829 + step * travel_t / duration
    channels = [(o.name, c) for o in base.nodes for c in o.channels]

    def solve():
        for i, side in enumerate(("Left", "Right")):
            h = raw[:, 2] - 0.08 - z[:, i]
            delta = y[:, i] - raw[:, 1]
            ratio = np.hypot(delta, h) / 0.86
            if ratio.max() > 1:
                raise ValueError("unreachable leg")
            theta = np.rad2deg(np.arctan2(delta, h))
            phi = np.rad2deg(np.arccos(ratio))
            for part, angle in (("Hip", theta + phi), ("Knee", -2 * phi), ("Ankle", phi - theta)):
                raw[:, channels.index((side + part, "Xrotation"))] = angle
        return _motion(base, base.nodes, raw, fps)

    m = solve()
    c = com_prior(m)
    target = c.copy()
    half = 0.5 * (c[-1, 1] - c[0, 1])
    target[:, 1] = 0.5 * (c[0, 1] + c[-1, 1]) + half * np.tanh(velocity * t / half)
    target[:, 2] = c[0, 2] + (c[-1, 2] - c[0, 2]) * travel_t / duration
    idx = slice(launch, land + 1)
    pulse = 0.5 * G * travel_t * (duration - travel_t)
    target[idx, 1] = np.linspace(target[launch, 1], target[land, 1], count + 2) - horizontal * pulse[idx]
    target[:, 2] += arc * pulse
    if wave_m:
        # A single smooth physical perturbation, sampled at each requested
        # rate. Its displacement, slope and curvature vanish at both ends.
        target[launch + 1 : land, 1] += (
            wave_m * np.sin(2 * np.pi * travel_t[launch + 1 : land] / duration) ** 3
        )
    if alternate:
        if count < 2:
            raise ValueError("alternating perturbation needs two samples")
        pattern = (-1.0) ** np.arange(count)
        pattern -= pattern.mean()
        diff = np.diff(np.eye(count + 2), n=2, axis=0)[:, 1:-1]
        target[launch + 1 : land, 1] += np.linalg.solve(diff, pattern * alternate * G * dt**2)
    if brake:
        v = (target[land, 1] - target[launch, 1]) / duration
        for sl, k, s, delta in (
            (slice(0, launch), launch, -1, -time),
            (slice(land + 1, None), land, 1, time - duration),
        ):
            elapsed = np.clip(delta[sl], 0, v / brake)
            target[sl, 1] = target[k, 1] + s * elapsed * (v - 0.5 * brake * elapsed)
    for _ in range(12):
        raw[:, 1:3] += 0.95 * (target - com_prior(m))[:, 1:3]
        m = solve()
    for i, side in enumerate(("Left", "Right")):
        toe = m.xyz[:, m.names.index(side + "Ankle_tip")]
        np.testing.assert_allclose(toe[:, 1], y[:, i] + 0.16, atol=1e-9, rtol=0)
        np.testing.assert_allclose(toe[:, 2], z[:, i], atol=1e-9, rtol=0)
    expected = np.diff(target[idx], n=2, axis=0) / (G * dt**2) + [0, 0, 1]
    force = np.diff(com_prior(m)[idx], n=2, axis=0) / (G * dt**2) + [0, 0, 1]
    np.testing.assert_allclose(force, expected, atol=1e-5, rtol=0)
    return m, launch + 1, land, force, z
