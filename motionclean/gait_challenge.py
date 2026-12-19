"""Independent positive and negative controls for complete stride decisions.

q is demanded support / weight in a specified 14-segment model. The frozen
detector sees only recomputed FK. No hidden reference or edit parameters
are passed into its decisions.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .dynamics import G
from .gait_contrasts import generate, grid, retarget
from .gait_controls import sequence, wave
from .gait_dynamics import required
from .gait_trials import MODES, perturb
from .run_intervention import rooted

SHAPES = (
    "center",
    "edges",
    "sparse",
    "cross",
    "reverse",
    "rotating",
    "up",
    "down",
    "small",
    "vertical",
    "arc",
    "slant",
)
AMPLITUDE = dict(
    center=0.65,
    edges=0.65,
    sparse=0.65,
    cross=0.65,
    reverse=0.65,
    rotating=0.20,
    up=0.50,
    down=0.40,
    small=0.10,
    vertical=1.0,
    arc=0.0,
    slant=0.20,
)


def loads(n, name):
    if n < 1:
        raise ValueError("positive interval required")
    alpha = AMPLITUDE[name]
    q = np.zeros((n, 3))
    ix = np.arange(n)
    if name == "center":
        q[n // 2, 2] = alpha
    elif name == "edges":
        q[[0, -1], 2] = alpha
    elif name == "sparse":
        q[::2, 2] = alpha
    elif name == "cross":
        q[::2, 2] = alpha
        q[1::2, 0] = 0.20
    elif name == "reverse":
        q[0, 0] = alpha
        q[min(2, n - 1), 0] = -alpha
        q[1::2, 2] = 0.16
    elif name == "rotating":
        q[:, 0] = alpha * np.cos(ix * 2 * np.pi / 3)
        q[:, 1] = alpha * np.sin(ix * 2 * np.pi / 3)
    elif name == "down":
        q[:, 2] = -alpha
    elif name in ("up", "small", "vertical"):
        q[:, 2] = alpha
    elif name == "slant":
        q[:, 1] = alpha
    elif name != "arc":
        raise ValueError(name)
    return q


def pinned(points, dt, q):
    """Prescribe a second difference without displacing the end samples."""
    r = required(points, dt)
    if r.shape != q.shape or not np.isfinite(r).all():
        raise ValueError("bad control")
    d = np.diff(np.eye(len(points)), 2, axis=0)[:, 1:-1]
    delta = np.linalg.solve(d, (q - r) * G * dt**2)
    target = points.copy()
    target[1:-1] += delta
    np.testing.assert_allclose(required(target, dt), q, atol=1e-8, rtol=0)
    return delta


def edit(m, t, items, mode):
    if mode in MODES:
        return perturb(m, t, items, mode)
    delta = np.zeros_like(t.com)
    used = np.zeros(len(m.frames), bool)
    for row in items:
        a, b, c, v = row.a, row.b, row.j, row.v
        if not (a + 2 < b < c < v - 1 and not used[a : v + 1].any() and not t.cuts[a : v + 1].any()):
            raise ValueError("crossed cycle")
        used[a : v + 1] = True
        q = loads(c - b, mode)
        part = pinned(t.com[b - 1 : c + 1], m.dt, q)
        delta[b:c] = part
        # This vertical translation is constant across the pinned arc.
        # Relative height is with respect to the nine original foot models.
        lift = max(0.022 - np.min(t.low_min[b:c] + part[:, 2]), 0.0)
        ix = np.arange(a, v + 1)
        delta[a : v + 1, 2] += lift * (wave((ix - a) / (b - a - 1)) - wave((ix - c) / (v - 1 - c)))
        np.testing.assert_allclose(required((t.com + delta)[b - 1 : c + 1], m.dt), q, atol=1e-8, rtol=0)
        if np.any(delta[[a, v - 1, v]]):
            raise ValueError("edge mismatch")
    return rooted(m, 0, len(delta), delta)


def extended():
    for hz, phase in product((30, 60), (0.0, 0.24)):
        for gap, airtime, name in product((0.005, 0.021, 0.045), (4, 5, 6), SHAPES):
            yield (
                "support",
                name,
                AMPLITUDE[name],
                hz,
                phase,
                dict(stride=12, airtime=airtime, low_gap=gap, clearance=0.09),
            )
    for gap, airtime, phase, height, lateral in product(
        (0.003, 0.005, 0.009, 0.012, 0.021),
        (3, 4, 5, 6),
        (0.0, 0.5),
        (0.0, 0.25, 0.5, 0.75, 1.0),
        (0.0, 0.15),
    ):
        yield (
            "skim",
            "zigzag" if lateral else "plain",
            height,
            30,
            phase,
            dict(stride=11, airtime=airtime, low_gap=gap, clearance=0.09),
        )
    for fps, phase in product((30, 60, 120), (0.0, 0.47)):
        for height, count in product((-0.05, 0.05, -0.08, 0.08), (2, 3)):
            yield "steps", "box", height, fps, phase, dict(align_toes=True, count=count, repeats=2)
    for idx in (0.045, 0.046, 0.047, 0.048, 0.050, 0.053):
        yield "shock", "gravity", idx, 30, 0.0, dict(low_gap=idx, clearance=0.09)


def build(job):
    panel, kind, value, hz, p, kw = job
    if panel == "support":
        c = sequence("gravity", fps=hz, phase=p, **kw)
        j = np.flatnonzero(c.air)
        # Enforce full differences including the two adjacent measured
        # samples, even when a sampled endpoint is not a true touchdown.
        start = j[0] - 1
        end = j[-1] + 2
        pts = np.column_stack((np.zeros(end - start), c.target[start:end]))
        d = pinned(pts, 1 / hz, loads(len(j), kind))
        target = c.target.copy()
        target[j] += d[:, 1:]
        x = np.zeros(len(c.air))
        x[j] = d[:, 0]
        try:
            return retarget(c, target, x)
        except ValueError as exc:
            raise ValueError(str(job)) from exc
    if panel == "skim":
        c = generate(("scale", "ballistic", value, hz, p, kw))
        if kind == "plain":
            return c
        j = np.flatnonzero(c.air)
        D = np.diff(np.eye(len(j) + 2), n=2, axis=0)[:, 1:-1]
        x = np.zeros(len(c.air))
        x[j] = np.linalg.solve(D, 0.15 * G / hz**2 * (-1.0) ** np.arange(len(j)))
        return retarget(c, c.target, x)
    return generate(job)


def controls():
    yield from extended()
    yield from grid()
