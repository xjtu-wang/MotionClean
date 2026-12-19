"""Analytic COM tests with explicitly known contact phases.

These trajectories prescribe translational balance only. They make no claims
about the moment balance, material point velocity or kinematics of a runner.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .dynamics import G, centroidal
from .lafan_probes import force_distance
from .run_flight import LIMIT, arc_fit, finite


def prescription(dt, steps, stance, gravity_fraction=1.0):
    """Both endpoints touch. Between them there are steps-1 empty samples."""
    if not np.isfinite([dt, gravity_fraction]).all() or dt <= 0 or steps < 2 or stance < 3:
        raise ValueError("invalid analytic schedule")
    t = np.arange(-stance, steps + stance + 1) * dt
    duration, support_time = steps * dt, stance * dt
    inside = (t > 0) & (t < duration)
    u = np.maximum(-t, t - duration)
    g = G * gravity_fraction
    z = 1 + np.where(
        inside, 0.5 * g * t * (duration - t), 0.5 * g * duration * u * (u / support_time - 1)
    )
    c = np.column_stack([3 * t, np.zeros_like(t), z])
    # Position and velocity agree on both sides of each switch. Acceleration
    # changes discontinuously and its point value at a switch is unspecified.
    return t, c, inside


def measure(dt, steps, stance, fraction, noise_mm=0, seed=0):
    t, c, air = prescription(dt, steps, stance, fraction)
    if noise_mm:
        c = c + np.random.default_rng(seed).normal(size=c.shape) * noise_mm * 0.001
    d = centroidal(t, c[:, None, :], None, np.ones(1))
    radius = d["guard"]
    original = force_distance(d["acc"], ~air)
    i = np.flatnonzero(air)
    # The 3-point calculation for the first and last air samples uses
    # positions at takeoff and touchdown, never positions beyond them.
    short = force_distance(np.diff(c, 2, axis=0)[i - 1] / dt**2, False)
    raw5 = original[i]
    # A quadratic estimate confined to the explicitly known phase.
    endpoints = c[i[0] - 1 : i[-1] + 2]
    rms, az, rel = arc_fit(endpoints, dt)
    # Independent position-fit test for a short arc, potentially under-powered.
    b = np.arange(len(t))
    contaminated = (i - radius < stance) | (i + radius > stance + steps)
    valid = (b >= radius) & (b < len(t) - radius) & (b != stance) & (b != stance + steps)
    return dict(
        fps=round(1 / dt),
        steps=steps,
        gravity=fraction,
        noise_mm=noise_mm,
        seed=seed,
        air=len(i),
        stencil=2 * radius + 1,
        truth=finite(abs(fraction - 1)),
        touches_support=int(contaminated.sum()),
        sg_fail=int((raw5 > LIMIT).sum()),
        sg_fail_inside=int(((raw5 > LIMIT) & ~contaminated).sum()),
        sg_support_fail=int(((original > LIMIT) & valid & ~air).sum()),
        sg_first=finite(raw5[0]),
        sg_last=finite(raw5[-1]),
        short_fail=int((short > LIMIT).sum()),
        max_short=finite(short.max()),
        az=finite(az),
        rms_mm=finite(rms, 1000),
        rel=finite(rel),
        fit_pass=int(rel <= LIMIT),
        whole_sg=int((raw5 <= LIMIT).all()),
        whole_short=int((short <= LIMIT).all()),
    )


def controls():
    for fps, steps, fraction in product((30, 60, 120), range(3, 12), (0.0, 0.5, 1.0, 1.5)):
        scale = fps // 30
        yield measure(0.033333 / scale, steps * scale, 7 * scale, fraction)
    for fps, fraction, noise, seed in product(
        (30, 60, 120), (1.0, 0.5), (0.25, 0.5, 1.0, 2.0), range(100)
    ):
        scale = fps // 30
        yield measure(0.033333 / scale, 6 * scale, 7 * scale, fraction, noise, seed)
