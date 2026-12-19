"""Compare the height of an unknown rigid foot with itself at support.

For ankle height z and upward direction u in ankle coordinates, any fixed
foot point r with norm <= R has world height z + u.r. On one fixed plane,
if that point did not penetrate the floor at s, its clearance at t is at
least z[t]-z[s]-R*norm(u[t]-u[s]). In particular, no constant heel offset
needs to be identified. A missing or loose bound never certifies contact.
"""

from __future__ import annotations

from copy import copy
from itertools import product

import numpy as np

from .core import ranges
from .gait_clearance import control, mark
from .gait_dynamics import norm
from .gait_mass_controls import detect
from .gait_resolution import Closures, combined
from .gait_rim import axes, unloaded
from .gait_transition import without_anchors
from .lafan_report import grouped
from .run_gait_report import long_mask

ARMS = (
    "original",
    "moving_strict",
    "clearance_strict",
    "joint_strict",
    "positive",
    "radius28",
    "radius40",
    "under5",
    "contradict",
    "heel_free",
    "paired",
    "paired5",
    "paired_ref",
    "flanks",
    "flanks40",
    "bounded_foot",
)
FIELDS = ("hz", "phase", "stride", "speed", "profile", "pattern")
PROFILES = {
    "crest": (16.0, 16.0, 12.0),
    "valley": (28.0, 28.0, -12.0),
    "slope": (20.0, 28.0, 0.0),
    "level5": (5.0, 5.0, 0.0),
    "level9": (9.0, 9.0, 0.0),
    "level23": (23.0, 23.0, 0.0),
    "shallow": (13.0, 13.0, -6.0),
    "high": (35.0, 35.0, 0.0),
}


def lower(t, obs, *, radii=(0.28, 0.40), seconds=0.45):
    """Bound every material point on each side over an intact segment."""
    if not (0 < seconds < np.inf) or not all(0 < r < np.inf for r in radii):
        raise ValueError("positive finite observation horizon and foot radii required")
    z = t.z[:, :2] + obs.offset
    u = obs.up
    n = len(z)
    if z.shape != (n, 2) or u.shape != (n, 2, 3):
        raise ValueError("unaligned feet")
    cuts = t.cuts | np.r_[True, np.abs(np.diff(t.f["plane"])) > 1e-9]
    usable = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(t.f["plane"])
    valid = np.isfinite(z) & np.isfinite(u).all(-1) & (abs(norm(u) - 1) < 1e-6) & usable[:, None]
    count = int(np.floor(seconds / t.f["dt"] + 1e-9))
    result = {r: np.full_like(z, np.nan, dtype=float) for r in radii}
    for foot in (0, 1):
        anchored = (t.side & (1 << foot)) != 0
        for a, b in ranges(valid[:, foot], cut_edges=cuts):
            idx = np.flatnonzero(anchored[a:b]) + a
            if not len(idx):
                continue
            # Vectorize the complete set of ordered landmark pairs.
            # No interpolation across a cut, including a change of plane.
            span = min(count, b - a - 1)
            dst = idx[:, None] + np.arange(-span, span + 1)
            rows, cols = np.nonzero((dst >= a) & (dst < b))
            j = dst[rows, cols]
            k = idx[rows]
            distance = norm(u[j, foot] - u[k, foot])
            delta = z[j, foot] - z[k, foot]
            for r, out in result.items():
                np.fmax.at(out[:, foot], j, delta - r * distance)
    return {r: x.min(axis=1) for r, x in result.items()}


def diagnose(t, tracks, h, threshold, *, overrule=False, ref=False, flanks=False):
    # Preserve observation of the toes even without a calibrated virtual heel.
    # This calculation uses only measured ankle, toe, orientation, and h.
    x = copy(t)
    x.low_min = h
    x.z = t.z[:, :2]
    if overrule or flanks:
        # Includes frames with putative foot contact that contradict a
        # strictly positive rigid-foot bound. Never infer absence of other support.
        x.contact = t.side == 4
    q = unloaded(
        x, tracks if not ref else np.broadcast_to(tracks[:1], tracks.shape), clearance=threshold + 1e-9
    )
    if flanks:
        # A flanking foot assignment can conflict with the clearance
        # bound, but the central force peak needs no inferred support.
        q[t.contact] = np.nan
    usable = (h > threshold + 1e-9) & np.isfinite(x.z).all(1) & ~x.contact
    usable &= t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(tracks).all((0, 2))
    rejected = np.zeros(len(h), bool)
    for a, b in ranges(usable, cut_edges=t.cuts):
        if (q[a:b] > 0.14).any():
            rejected[a:b] = True
    return rejected


def evaluate(t, s, d, obs, tracks):
    heights = lower(t, obs)
    h = heights[0.28]
    checks = dict(
        positive=mark(t, tracks, height=1e-8, nominal_floor=0.010, span=0.010),
        radius28=diagnose(t, tracks, h, 0.010),
        radius40=diagnose(t, tracks, heights[0.4], 0.010),
        under5=diagnose(t, tracks, h, 0.005),
        contradict=diagnose(t, tracks, h, 0.010, overrule=True),
        heel_free=diagnose(t, tracks, h, 0.003, overrule=True),
    )
    checks["flanks"] = diagnose(t, tracks, h, 0.003, flanks=True)
    checks["flanks40"] = diagnose(t, tracks, heights[0.4], 0.003, flanks=True)
    checks["paired"] = checks["positive"] | checks["radius28"]
    checks["paired5"] = checks["positive"] | diagnose(t, tracks, h, 0.005, overrule=True)
    checks["paired_ref"] = checks["positive"] | diagnose(t, tracks, h, 0.010, ref=True)
    checks["bounded_foot"] = checks["paired"] | checks["flanks"]
    pre, late = d.diagnostic["joint_strict"]
    close = Closures(s.masks["base"], t.cuts)
    block = combined(late, len(h))
    for key, flag in checks.items():
        flags = dict(pre, rigid=flag)
        allowed = close(combined(flags, len(h)), block)
        missing = without_anchors(t, allowed)
        d.masks[key] = allowed & ~missing
        if (d.masks[key] & ~d.masks["joint_strict"]).any():
            raise AssertionError("a physical review added candidate samples")
        d.diagnostic[key] = (dict(flags, unanchored=flags["unanchored"] | missing), dict(late))
    d.scores["rigid"] = heights
    return d


def trials():
    for stride, v, profile, pattern in product(
        (9, 12, 15), (0.8, 1.1), PROFILES, ("gravity", "small", "middle", "hover")
    ):
        yield (30, 0.0, stride, v, profile, pattern)
    for hz, phase, profile, pattern in product(
        (30, 60, 120),
        (0.24, 0.65),
        PROFILES,
        ("gravity", "small", "middle", "diagonal", "turn", "hover"),
    ):
        yield (hz, phase, 12, 1.0, profile, pattern)


def measure(spec):
    hz, phase, stride, v, profile, pattern = spec
    settings = (hz, phase, stride, v, 20.0, pattern)
    x, q, delta = control(settings, profile=np.array(PROFILES[profile]) / 1000)
    t, s, d = detect(x.motion)
    evaluate(t, s, d, axes(x.motion), d.scores["tracks"])
    target = x.air
    floor = np.minimum(x.toe[:, :, 1], x.heel[:, :, 1]).min(1)
    h = d.scores["rigid"][0.28]
    measurable = target & np.isfinite(h)
    if (floor[target] <= 0).any():
        raise ValueError("degenerate airborne control")
    if np.any(h[measurable] > floor[measurable] + 1e-8):
        raise ArithmeticError("material bound exceeded known foot height")
    data = dict(zip(FIELDS, spec, strict=True))
    peak = np.flatnonzero(target)[norm(q) >= norm(q).max() - 1e-9]
    cases = []
    for k in ARMS:
        y = d.masks[k]
        long = long_mask(y, t.cuts, t.f["dt"])
        cases.append(
            dict(
                **data,
                arm=k,
                cases=1,
                frames=int(target.sum()),
                kept=int(y[target].sum()),
                full=int(y[target].all()),
                long=int(long[target].sum()),
                full_long=int(long[target].all()),
                peak=int(y[peak].sum()),
                peak_long=int(long[peak].sum()),
                contacts=int(t.contact[target].sum()),
                bound=int(measurable.sum()),
                known10=int((h[target] > 0.010 + 1e-9).sum()),
                min_um=round(1e6 * floor[target].min()),
                max_um=round(1e6 * floor[target].max()),
                rejected_a=int((t.f["quality"][target] != 0).sum()),
            )
        )
    return dict(cases=cases)


def summarize(rows):
    specs = list(trials())
    if len(rows) != len(specs) * len(ARMS):
        raise ValueError("missing trials")
    for i, spec in enumerate(specs):
        for row, arm in zip(rows[i * len(ARMS) : (i + 1) * len(ARMS)], ARMS, strict=True):
            if tuple(row[k] for k in FIELDS) != spec or row["arm"] != arm:
                raise ValueError("unmatched pressure pair")
    skip = (*FIELDS, "min_um", "max_um")
    return dict(
        cases=rows,
        summary=grouped(rows, ("hz", "pattern", "arm"), skip=skip),
        by_profile=grouped(rows, ("hz", "profile", "pattern", "arm"), skip=skip),
    )
