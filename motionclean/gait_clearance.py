"""Bound unsupported forces at several nominal heights and calibration margins.

Use identical foot trajectories and boundary conditions for all force pairs.
Correcting a COM prior cannot establish that an unobserved load existed.
"""

from __future__ import annotations

from copy import copy
from itertools import product

import numpy as np

from .core import ranges
from .gait_controls import sequence
from .gait_dynamics import norm
from .gait_levels import fresh
from .gait_pivot import compare
from .gait_probes import prescribe
from .gait_resolution import Closures, combined
from .gait_rim import apply, axes, unloaded
from .gait_tilt import review
from .gait_transition import decide, without_anchors
from .kinematics import com_prior
from .lafan_report import grouped
from .run_gait_report import long_mask


def mark(t, tracks, *, height=0.003, nominal=False, span=None, nominal_floor=None):
    """Test uninterrupted high samples without relying on fit labels."""
    if nominal:
        t = copy(t)
        t.low_min = t.low
    if nominal_floor is not None:
        if not np.isfinite(nominal_floor):
            raise ValueError("invalid nominal threshold")
        t = copy(t)
        # The entire derivative stencil, not just the peak, needs
        # simultaneous nominal visibility and ensemble clearance.
        t.low_min = np.where(t.low > nominal_floor, t.low_min, np.nan)
    demand = unloaded(t, tracks, clearance=height)
    high = (
        t.f["valid"]
        & (t.f["quality"] == 0)
        & np.isfinite(t.z).all(1)
        & np.isfinite(tracks).all((0, 2))
        & ~t.contact
        & (t.low_min > height)
    )
    review = np.zeros(len(high), bool)
    window = max(1, int(np.ceil(0.033332 / t.f["dt"])))
    for a, b in ranges(high, cut_edges=t.cuts):
        strong = np.flatnonzero(demand[a:b] > 0.14) + a
        if span is None and len(strong):
            review[a:b] = True
        elif span is not None:
            for j in strong:
                # Test all intervening heights in the central 1/15 second.
                if np.ptp(t.low[j - window : j + window + 1]) <= span:
                    review[j - window : j + window + 1] = True
    return review


ARMS = (
    "original",
    "moving",
    "moving_strict",
    "gap5",
    "gap3",
    "gap2",
    "uniform_low",
    "nominal10",
    "nominal3",
    "clearance",
    "clearance_strict",
)


JOINT = (
    "original",
    "moving",
    "moving_strict",
    "gap3",
    "clearance",
    "both2",
    "both3",
    "even10",
    "joint",
    "joint_strict",
    "both5",
    "level10",
)


def evaluate(t, s, d, tracks=None, *, joint=False):
    if tracks is None:
        tracks = d.scores["tracks"]
    flags = {"gap" + str(k): mark(t, tracks, height=k / 1000) for k in (5, 3, 2)}
    flags["uniform_low"] = mark(t, tracks, nominal=True, span=0.003)
    flags["nominal10"] = mark(t, tracks, nominal=True, height=0.010)
    flags["nominal3"] = mark(t, tracks, nominal=True)
    flags["clearance"] = flags["gap3"] | flags["uniform_low"]
    flags["clearance_strict"] = flags["clearance"]
    if joint:
        for k in (2, 3, 5):
            flags["both" + str(k)] = mark(t, tracks, height=k / 1000, nominal_floor=0.010)
        flags["even10"] = mark(t, tracks, height=0.010, nominal=True, span=0.003)
        flags["level10"] = mark(t, tracks, height=0.010, nominal=True, span=0.010)
        flags["joint"] = flags["both3"] | flags["even10"]
        flags["joint_strict"] = flags["joint"]
    n = len(t.keep)
    close = Closures(s.masks["base"], t.cuts)
    for k, flag in flags.items():
        original = "moving_strict" if k in {"clearance_strict", "joint_strict"} else "moving"
        first, second = d.diagnostic[original]
        pre = dict(first, low_clearance=flag)
        y = close(combined(pre, n), combined(second, n))
        off = without_anchors(t, y)
        d.masks[k] = y & ~off
        d.diagnostic[k] = (dict(pre, unanchored=pre["unanchored"] | off), dict(second))
        if (d.masks[k] & ~d.masks[original]).any():
            raise AssertionError("clearance is review-only")
    return d


def trials():
    # Include opposite sides of the 30 mm geometric switch.
    for hz, phase, stride, v, h, pattern in product(
        (30,),
        (0.0,),
        (9, 11, 13, 15),
        (0.8, 1.0, 1.1),
        (5.0, 9.0, 17.0, 21.0, 25.0, 29.999, 30.001, 33.0, 42.0),
        ("gravity", "small", "middle", "hover"),
    ):
        yield (hz, phase, stride, v, h, pattern)
    for hz, phase, h, pattern in product(
        (30, 60, 120),
        (0.0, 0.24, 0.65),
        (5.0, 17.0, 21.0, 29.999, 30.001, 42.0),
        ("gravity", "small", "middle", "hover", "diagonal", "turn"),
    ):
        yield (hz, phase, 12, 1.0, h, pattern)


def control(spec, *, profile=None):
    hz, phase, stride, v, h, pattern = spec
    c = sequence(
        "gravity",
        fps=hz,
        stride=stride,
        airtime=4,
        phase=phase,
        speed=v,
        clearance=0.09,
        low_gap=h / 1000,
        gap_profile=profile,
    )
    count = int(c.air.sum())
    u = np.linspace(0, 1, count)
    q = np.zeros((count, 3))
    if pattern == "hover":
        q[:, 2] = 1.0
    elif pattern in ("small", "middle", "diagonal"):
        q[:, 2] = 0.15 + (0.25 if pattern == "small" else 0.50) * np.sin(np.pi * u) ** 2
        if pattern == "diagonal":
            q[:, 1] = np.linspace(0.15, 0.35, count)
    elif pattern == "turn":
        q[:, 0] = 0.3 * np.cos(u * 2 * np.pi)
        q[:, 1] = 0.3 * np.sin(u * 2 * np.pi)
    elif pattern != "gravity":
        raise ValueError("unrecognized input")
    x = prescribe(c, q)
    diff = norm(com_prior(x.motion) - com_prior(c.motion))
    # This is a whole-body translation for X force, if any. Preserve
    # heights and the sagittal foot path throughout all the controls.
    ids = [x.motion.names.index(k + "Ankle_tip") for k in ("Left", "Right")]
    np.testing.assert_allclose(x.motion.xyz[:, ids, 1:], c.motion.xyz[:, ids, 1:], atol=1e-8, rtol=0)
    return x, q, diff


def measure(spec, *, joint=False):
    x, q, displacement = control(spec)
    hz, phase, stride, v, h, pattern = spec
    t, s, d = fresh(x.motion)
    obs = axes(x.motion)
    decide(t, s, d, obs.offset)
    apply(t, s, d, obs)
    review(t, s, d, obs)
    compare(t, s, d, obs)
    evaluate(t, s, d, joint=joint)
    mask = x.air
    out = []
    peak = np.flatnonzero(mask)[norm(q) >= np.max(norm(q)) - 1e-8]
    for k in JOINT if joint else ARMS:
        y = d.masks[k]
        long = long_mask(y, t.cuts, t.f["dt"])
        out.append(
            dict(
                hz=hz,
                phase=phase,
                stride=stride,
                speed=v,
                mm=h,
                pattern=pattern,
                arm=k,
                cases=1,
                frames=int(mask.sum()),
                kept=int(y[mask].sum()),
                long=int(long[mask].sum()),
                full=int(y[mask].all()),
                full_long=int(long[mask].all()),
                peak=int(y[peak].sum()),
                peak_long=int(long[peak].sum()),
                gained=int((y & mask & ~d.masks["original"]).sum()),
                contacts=int(t.contact[mask].sum()),
                direct=int((t.f["quality"][mask] != 0).sum()),
                max_um=round(1e6 * displacement.max()),
            )
        )
    return dict(cases=out)


def summarize(rows, arms=ARMS):
    specs = list(trials())
    fields = ("hz", "phase", "stride", "speed", "mm", "pattern")
    if len(rows) != len(specs) * len(arms):
        raise ValueError("incomplete force pairs")
    for j, spec in enumerate(specs):
        for row, key in zip(rows[j * len(arms) : (j + 1) * len(arms)], arms, strict=True):
            if tuple(row[k] for k in fields) != spec or row["arm"] != key:
                raise ValueError("mismatched inputs")
    return dict(
        cases=rows,
        summary=grouped(rows, ("hz", "pattern", "arm"), skip=fields + ("max_um",)),
        by_height=grouped(rows, ("hz", "pattern", "mm", "arm"), skip=fields + ("max_um",)),
    )
