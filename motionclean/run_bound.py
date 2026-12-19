"""Conditional review variants for opposite impulses and incomplete flight samples."""

from __future__ import annotations

import numpy as np

from .dynamics import G
from .run_balance import connected
from .run_flight import LIMIT
from .run_mechanics import DEFAULT, landmarks
from .run_phase import intervals, roll

BOUNDS = ("rms14", "rms50", "peak14", "unloaded", "rms_attach", "unloaded_attach")


def risk_variants(t, other, *, region=None):
    """Never use a small *net* as sufficient evidence of a small unsigned force."""
    feet = landmarks(t)
    result = {k: t.keep.copy() for k in BOUNDS[:4]}
    dt = float(t.f["dt"])
    for e in intervals(t):
        a, b = e.a, e.b
        if region is not None and (a >= region[1] or b <= region[0]):
            continue
        if not other["fit_restricted"][a:b].all() or t.keep[a:b].all():
            continue
        force = np.linalg.norm(
            np.diff(t.com[a - 1 : b + 1], n=2, axis=0) / (G * dt**2) + [0, 0, 1], axis=1
        )
        high = t.low[a:b] > 0.010
        peak = float(force[high].max()) if high.any() else 0.0
        rms = float(np.sqrt(np.mean(force[high] ** 2))) if high.any() else 0.0
        side, _ = roll(t, feet, e, DEFAULT)
        for k, ok in (
            ("rms14", rms <= LIMIT),
            ("rms50", rms <= 0.50),
            ("peak14", peak <= LIMIT),
            ("unloaded", np.all((side != 0) | (force <= LIMIT))),
        ):
            if ok:
                result[k][a:b] = True
    for method, key in (("rms_attach", "rms14"), ("unloaded_attach", "unloaded")):
        result[method] = connected(t.keep, result[key], other["rolling"], t.cuts)
    return result
