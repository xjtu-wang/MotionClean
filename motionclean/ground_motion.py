"""Offline multi-contact complement to local_motion. Never change a source cut."""

import numpy as np
from scipy.ndimage import median_filter, minimum_filter1d

from .core import ranges
from .local_motion import decide, grow, observations, sustained


def extension(d, flags, cuts, xyz, names):
    """Require recurring non-foot proximity on a locally corroborated plane."""
    dt = float(d["dt"])
    joints = [
        i
        for i, x in enumerate(names)
        if x.endswith(("ForeArm", "Hand", "Knee", "Leg", "Arm")) and not x.endswith("UpLeg")
    ]
    out = np.zeros(len(cuts), bool)
    if not joints:
        return out
    body = xyz[:, joints, 2].min(1)
    protect = (
        flags["quality"]
        | flags["external"]
        | flags["landing"]
        | flags["step"]
        | flags["roll"]
        | flags["depth"]
        | flags["slide"]
        | flags["pair"]
    )
    multi = (
        d["level_change"]
        | d["mixed_support"]
        | d["intermediate_level"]
        | d["open_descent"]
        | d["local_slope"]
        | (d["terrain"] >= 2)
    )
    protect |= grow(multi, round(0.50 / dt))
    for a, b in ranges(~(flags["quality"] | flags["external"] | multi), cut_edges=cuts):
        s = slice(a, b)
        floor = d["plane"][s].copy()
        known = np.isfinite(floor)
        if not known.any():
            continue
        for i, j in ranges(~known):
            if i and j < len(floor) and abs(floor[i - 1] - floor[j]) <= 0.025:
                floor[i:j] = 0.5 * (floor[i - 1] + floor[j])
        dz = body[s] - floor
        toes = d["toes"][s, :, 2].min(1) - floor
        low = (dz < 0.085) & (dz > -0.09)
        witness = sustained(low & flags["posture"][s], max(2, round(0.10 / dt)))
        near = grow(witness, round(0.28 / dt))
        # Use the lowest observed joint. A stationary toe is not required
        # during a roll. A sustained joint rise still precludes a rescue.
        radius = round(0.135 / dt)
        lower = median_filter(xyz[s, :, 2].min(1), 2 * radius + 1)
        nearby = minimum_filter1d(lower, 2 * round(1.83 / dt) + 1)
        rise = (lower - nearby > 0.05) | (lower - floor > 0.035)
        lift = grow(sustained(rise, max(2, round(0.30 / dt))), round(0.30 / dt))
        out[s] = (
            ~lift
            & near
            & ((dz < 0.11) | (toes < 0.025))
            & (dz > -0.09)
            & (toes > -0.05)
            & (flags["posture"][s] | ~known | low)
        )
    return out & ~protect


def posture_optional(d, flags, previous):
    """Keep the independent scene veto when it overlaps a floor pose."""
    other = np.logical_or.reduce([v for key, v in flags.items() if key != "posture"])
    return previous | (flags["posture"] & ~d["v4_review"] & ~other)


def evaluate(m, *, legacy_posture=False):
    """Offline only. legacy_posture reproduces the multi-contact comparison."""
    d, events = observations(m)
    y, c, flags = decide(d, events)
    previous = y | extension(d, flags, c, m.xyz, m.names)
    return (previous if legacy_posture else posture_optional(d, flags, previous)), c


def audit(m):
    """Replay final vetoes with the original context and rescue decisions frozen."""
    d, events = observations(m)
    y, cuts, flags = decide(d, events)
    previous = y | extension(d, flags, cuts, m.xyz, m.names)
    current = posture_optional(d, flags, previous)
    flags["scene"] = flags.pop("posture") & d["v4_review"]
    yield "previous", previous, cuts
    yield "current", current, cuts
    for key in flags:
        blocked = np.logical_or.reduce([v for k, v in flags.items() if k != key])
        yield key, current | ~blocked, cuts
    yield "cut", current, np.zeros_like(cuts)
