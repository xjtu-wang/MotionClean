"""Noise and contact-tolerance checks for the exploratory Run arms.

These checks never turn an unknown contact into a trusted measurement.
A narrower material-point gate can only remove opportunities.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .core import ranges
from .dynamics import G
from .run_balance import connected
from .run_flight import LIMIT
from .run_mechanics import DEFAULT, landmarks
from .run_phase import intervals, roll

WIDTHS = (8, 5, 3)
NARROW = tuple("sole" + str(i) for i in WIDTHS)
AUX = ("curve", "curve_attach", *NARROW)


def arc_errors(x, dt):
    """G-normalized quadratic coefficient error and 3D position RMS under gravity.

    Each interior sample is bracketed by the adjacent position on both sides.
    The fitted affine component is free. Accepting a single sample near takeoff
    assumes that the whole differencing stencil is already unloaded.
    """
    x = np.asarray(x, float)
    if (
        x.ndim not in (2, 3)
        or x.shape[-1] != 3
        or x.shape[-2] < 3
        or not np.isfinite(x).all()
        or not np.isfinite(dt)
        or dt <= 0
    ):
        raise ValueError("invalid arc")
    times = np.arange(x.shape[-2], dtype=float)
    times = (times - times.mean()) * dt
    q = 0.5 * (times**2 - np.mean(times**2))
    r = x - x.mean(axis=-2, keepdims=True)
    r -= times[:, None] * (times @ r)[..., None, :] / (times @ times)
    r[..., 2] += G * q
    curvature = np.linalg.norm(q @ r, axis=-1) / (G * (q @ q))
    rms = np.sqrt(np.mean(np.sum(r * r, axis=-1), axis=-1))
    return curvature, rms


def constraints(t, other, bounds):
    """Run a shape sensitivity arm and nested, tighter rolling-contact tests."""
    feet = landmarks(t)
    dt = float(t.f["dt"])
    masks = {"curve": t.keep.copy()}
    allow = {k: t.keep.copy() for k in NARROW}
    edges = {k: t.keep.copy() for k in NARROW}
    for e in intervals(t):
        a, b = e.a, e.b
        sl = slice(a, b)
        if other["fit_support"][sl].all() and not t.keep[sl].all():
            fits = True
            for i, j in ranges(t.low[sl] > 0.010):
                coefficient, rms = arc_errors(t.com[a + i - 1 : a + j + 1], dt)
                if coefficient > LIMIT or rms > 0.001:
                    fits = False
                    break
            if fits:
                masks["curve"][sl] = True
        force = np.linalg.norm(
            np.diff(t.com[a - 1 : b + 1], n=2, axis=0) / (G * dt**2) + [0, 0, 1], axis=1
        )
        for k, w in zip(NARROW, WIDTHS, strict=True):
            side, _ = roll(t, feet, e, replace(DEFAULT, roll_upper=w * 0.001))
            supported = side != 0
            if bounds["unloaded"][sl].all() and np.all(supported | (force <= LIMIT)):
                allow[k][sl] = True
            edges[k][sl] |= supported & other["rolling"][sl]
    masks["curve_attach"] = connected(t.keep, masks["curve"], other["rolling"], t.cuts)
    parent = bounds["unloaded_attach"]
    for k in NARROW:
        candidate = connected(t.keep, allow[k], edges[k], t.cuts)
        masks[k] = candidate & parent
        parent = masks[k]
    return masks


def simulation(draws=4096, seed=97131):
    """Known takeoff times. Noise is Cartesian IID on the COM, not joint data."""
    dt = 1 / 30
    rng = np.random.default_rng(seed)
    if draws < 1:
        raise ValueError("need at least one sample")
    for n in range(1, 6):
        t = np.arange(n + 2) * dt
        sag = G * 0.5 * t * (t[-1] - t)
        z = rng.normal(size=(draws, n + 2, 3))
        for kind in ("gravity", "horizontal30", "uniform", "cancel75", "cancel45"):
            if n < 2 and kind.startswith("cancel"):
                continue
            com = np.column_stack([2 * t, t * 0, sag if kind != "uniform" else t * 0])
            if kind == "horizontal30":
                com[:, 1] = -0.30 * sag
            if kind.startswith("cancel"):
                start = 1 + (n - 2) // 2
                com[start : start + 2, 1] = np.array([-1, 1]) * int(kind[6:]) * 0.01 * G * dt**2 / 3
            for sigma in (0, 0.25, 0.5, 1, 2):
                arr = com + z * (sigma * 0.001) if sigma else com[None]
                c, r = arc_errors(arr, dt)
                required = np.diff(arr, n=2, axis=1) / (G * dt**2) + [0, 0, 1]
                instant = np.sqrt(np.mean(np.sum(required**2, axis=2), axis=1))
                yield dict(
                    profile=kind,
                    air=n,
                    sigma_mm=sigma,
                    samples=len(c),
                    rms14=int(np.sum(instant <= LIMIT)),
                    quadratic=int(np.sum(c <= LIMIT)),
                    **{
                        "curve" + str(mm): int(np.sum((c <= LIMIT) & (r <= mm * 0.0001)))
                        for mm in (8, 10, 12)
                    },
                )
