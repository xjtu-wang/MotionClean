"""Known contact and angular change: rigid-body inverted pendulum and noise stress.

All controls use the synthetic skeleton. The pivot is an independent point
constraint, not an observation inferred from foot landmarks.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from .dynamics import G, centroidal, human_segments
from .flat_wrench import required_cop
from .scene_controls import control_motion
from .segment_model import estimate, prior_inputs, segment_geometry


def pendulum(fps=30, amplitude=0.16):
    """A known point reaction, no control torque; inertia/M computed by parallel axes."""
    m = control_motion("static", fps).select(slice(0, fps + 1))
    t = m.time - 0.5
    geom = segment_geometry(m, slice(None))
    pos, mass, ten = prior_inputs(geom, "reference")
    c = (mass @ pos[0]) / mass.sum()
    r = pos[0] - c
    inertias = geom.rotations[0] @ ten @ geom.rotations[0].transpose(0, 2, 1)
    inertia = float((inertias[:, 0, 0].sum() + mass @ np.square(r[:, 1:]).sum(1)) / mass.sum())
    height = float(c[2])
    k = G * height / (height**2 + inertia)
    # Initial conditions give an even angle and odd angular velocity.
    ode = solve_ivp(
        lambda t, x: [x[1], k * np.sin(x[0])],
        (0, 0.51),
        (amplitude, 0),
        dense_output=True,
        rtol=1e-12,
        atol=1e-14,
    )
    if not ode.success:
        raise ArithmeticError("pendulum")
    angle, omega = ode.sol(abs(t))
    alpha = k * np.sin(angle)
    rot = Rotation.from_euler("x", angle).as_matrix()
    origin = c.copy()
    origin[2] = 0
    xyz = np.einsum("nij,nkj->nki", rot, m.xyz - origin)
    world = rot[:, None, :, :] @ m.world
    modified = replace(m, xyz=xyz, world=world, raw=None)
    center = rot @ (c - origin)
    acc = -np.square(omega)[:, None] * center + np.cross(
        np.column_stack([alpha, np.zeros((len(t), 2))]), center
    )
    truth = np.column_stack([inertia * alpha, np.zeros((len(t), 2))])
    np.testing.assert_allclose(required_cop(center, acc, truth, 0.0), 0.0, atol=1e-10)
    return modified, t, center, acc, truth, inertia, height


def evidence(m):
    n = len(m.time)
    c, w = human_segments(m, slice(None))
    baseline = centroidal(m.time, c, None, w)
    guard = baseline["guard"]
    f = dict(
        span=np.zeros(n, int),
        cut_edges=np.zeros(n, bool),
        plane=np.zeros(n),
        derivative_ok=(np.arange(n) >= guard) & (np.arange(n) < n - guard),
        com=baseline["com"],
        acc=baseline["acc"],
    )
    return estimate(m, f, ("reference", "long_filter"))


def rows(seeds=20):
    for fps in (30, 60, 120):
        clean, t, c, acc, rate, inertia, height = pendulum(fps)
        central = abs(t) <= 1 / 6 + 1e-9
        # A deliberately wrong comparator on a system with *known* nonzero
        # angular change. No such substitution is made on measured motion.
        omit = required_cop(c, acc, np.zeros_like(rate), 0.0)
        friction = np.linalg.norm(acc[:, :2], axis=1) / (G + acc[:, 2])
        if np.any(friction[central] > 0.60):
            raise ValueError("unachievable friction target")
        for sd in (0.0, 0.1, 1.0):
            errors = {k: [] for k in ("reference", "long_filter")}
            magnitudes = {k: [] for k in errors}
            experiments = seeds if sd else 1
            for seed in range(experiments):
                rng = np.random.default_rng(8500 + seed)
                noise = rng.normal(0, sd / 1000, (len(t), 1, 3))
                m = replace(clean, xyz=clean.xyz + noise)
                d = evidence(m)
                for k, x in d.items():
                    if not x["angular"][central].all():
                        raise ValueError("unequal evaluation interval")
                    z = required_cop(x["com"], x["acc"], x["ldot"], 0.0)
                    errors[k].extend(np.linalg.norm(z[central], axis=1) * 1000)
                    magnitudes[k].extend(np.linalg.norm(x["ldot"][central] - rate[central], axis=1))
            for k in errors:
                e = np.array(errors[k])
                use = np.isfinite(e)
                yield dict(
                    fps=fps,
                    filter=k,
                    noise_mm=sd,
                    seeds=experiments,
                    frames=len(e),
                    available=int(use.sum()),
                    miss_over30=int((e[use] > 30).sum()),
                    median_mm=round(np.nanmedian(e), 6),
                    p95_mm=round(np.nanpercentile(e, 95), 6),
                    max_mm=round(np.nanmax(e), 6),
                    p95_rate_error=round(np.percentile(magnitudes[k], 95), 7),
                    known_wrong_zero_max_mm=round(1000 * np.linalg.norm(omit[central], axis=1).max(), 5),
                    inertia_per_kg=round(inertia, 8),
                    com_height=round(height, 8),
                    required_mu=round(friction[central].max(), 7),
                )
