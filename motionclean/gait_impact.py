"""Independent pressure tests at a measured toe and the whole-body centroid.

These are B-side counterfactuals. The A detector and the fitted floor are
held fixed during rescoring. Each new intervention must run raw FK first.
"""

from __future__ import annotations

import numpy as np

from .core import ranges
from .gait_local import repeated
from .gait_pressure import examine
from .gait_resolution import Closures, combined


def dips(t):
    """Downward departure from the chord between neighboring measurements.

    Score the *same* point on all three samples. No finite-difference
    stencil straddles a change of plane or an invalid sample.
    """
    n = len(t.com)
    c = np.full(n, np.nan)
    foot = np.full(n, np.nan)
    h = np.full(n, np.nan)
    for a, b in ranges((t.f["quality"] == 0) & t.f["valid"], cut_edges=t.cuts):
        if b - a < 3:
            continue
        i = np.arange(a + 1, b - 1)
        y = t.z[a:b, :2] + t.f["plane"][a:b, None]
        sel = np.argmin(np.where(np.isfinite(y[1:-1]), y[1:-1], np.inf), 1)
        c[i] = np.diff(t.com[a:b, 2], n=2) * 0.5
        foot[i] = np.diff(y, n=2, axis=0)[np.arange(b - a - 2), sel] * 0.5
        h[i] = t.z[i, sel]
    return c, foot, h


def impact_votes(t):
    center, foot, h = dips(t)
    out = {}
    for mm in (6, 8, 10, 12, 15):
        x = mm * 0.001 + 1e-9
        co = (center > x) & (foot > x)
        out["common" + str(mm)] = co
        out["below" + str(mm)] = co & (h < -0.010)
    out["body_only"] = center > 0.010
    out["toe_only"] = foot > 0.010
    out["ankle_missing"] = (h < -0.020) & ~np.isfinite(t.low)
    # Two or more retained degrees of freedom are not needed to observe
    # the sign of normal support. Demand below -0.14 g on both neighbors
    # is separate evidence against an isolated landing spike.
    z = 1 + 2 * center / (9.81 * float(t.f["dt"]) ** 2)
    opposite = np.r_[False, z[:-1] < -0.14] & np.r_[z[1:] < -0.14, False]
    out["ring"] = (z > 4.0) & opposite & (foot > 0.003)
    return out


def pitch_ratio(m):
    """Vertical ankle-to-toe separation divided by segment length."""
    tracks = []
    for side in ("Left", "Right"):
        a = m.names.index(side + ("Foot" if side + "Foot" in m.names else "Ankle"))
        b = m.names.index(side + ("ToeBase" if side + "ToeBase" in m.names else "Ankle_tip"))
        d = m.xyz[:, a] - m.xyz[:, b]
        length = np.linalg.norm(d, axis=1)
        ratio = np.full(len(d), np.nan)
        np.divide(d[:, 2], length, out=ratio, where=length > 0.03)
        tracks.append(ratio)
    return np.column_stack(tracks)


def plateau(t, ratio):
    """Repeated low ankle pitch on both sides is an uncertain floor prior.

    This does not identify a true heel height. Distinguish lateral
    asymmetry from an offset repeated on alternating placements.
    """
    dt = float(t.f["dt"])
    duration = max(2, round(0.060 / dt))
    width = round(0.50 / dt)
    out = {k: np.zeros(len(t.keep), bool) for k in ("mild", "stable", "low", "repeat", "position")}
    if ratio.shape != t.z[:, :2].shape:
        raise ValueError("foot pitch axes")
    for a, b in ranges((t.f["quality"] == 0) & t.f["valid"], cut_edges=t.cuts):
        visits = []
        for side in (0, 1):
            colocated = (np.abs(t.z[a:b, side]) <= 0.020) & np.isfinite(ratio[a:b, side])
            quiet = repeated((t.speed[a:b, side] < 0.13) & colocated, duration)
            for i, j in ranges(quiet):
                v = ratio[a + i : a + j, side]
                visits.append((a + i, a + j, side, float(np.median(v)), np.ptp(v)))
        visits.sort()
        for k, (start, end, side, level, tilt) in enumerate(visits):
            if end - start < duration or tilt > 0.08:
                continue
            # Review the short neighborhood, not the entire recording.
            if level < 0.30 and tilt < 0.03:
                out["position"][start:end] = True
            if not k:
                continue
            prev, stop, leg, estimate, spread = visits[k - 1]
            if leg == side or not -duration <= start - stop <= width or spread > 0.08:
                continue
            h = max(level, estimate)
            section = slice(max(a, prev - width), min(b, end + width))
            if h < 0.35:
                out["mild"][section] = True
            if h < 0.30:
                out["low"][section] = True
            if h < 0.35 and max(tilt, spread) < 0.03:
                out["stable"][section] = True
            if k >= 2 and h < 0.35 and visits[k - 2][3] < 0.35 and prev - visits[k - 2][1] <= width:
                out["repeat"][section] = True
    return out


def enhanced(t, s, w, local, derived, ratio):
    d = examine(t, s, w, local, derived)
    impacts = impact_votes(t)
    posture = plateau(t, ratio)
    d.scores.update(impacts=impacts, posture=posture)
    bridge = Closures(s.masks["base"], t.cuts)
    n = len(t.keep)

    def add(k, prior, late):
        d.diagnostic[k] = (dict(prior), dict(late))
        d.masks[k] = bridge(combined(prior, n), combined(late, n))

    pre, late = d.diagnostic["partial"]
    for key, v in impacts.items():
        add("test_" + key, dict(pre, impact=v), late)
    for mm in (20, 21, 22, 23, 25, 30):
        depth = d.diagnostic["located" if mm == 20 else "depth" + str(mm)][0]["depth"]
        add("alone" + str(mm), dict(pre, depth=depth), late)
        add("joint" + str(mm), dict(pre, depth=depth, impact=impacts["common10"]), late)
    for name, lift in posture.items():
        add("pitch_" + name, dict(pre, pitch=local["all_pitch"], posture=lift), late)
    for name in (
        "partial",
        "partial_weak",
        "partial_time",
        "partial_upper",
        "partial_early",
        "partial_strict",
        "located",
    ):
        prior, after = d.diagnostic[name]
        protected = dict(
            prior,
            pitch=local["all_pitch"],
            posture=posture["stable"],
            impact=impacts["common10"] | impacts["ankle_missing"],
        )
        add("floor_" + name, protected, after)
    return d


def separated(t, q):
    """Detect separated endpoints including a low last flight sample.

    Paired impulses are not required to be adjacent or have the same sign.
    A high sample can be interior even when its neighbor has dropped below
    the nominal 10 mm threshold. Examine opposing shear independently of
    the vertical load *between* those two samples.
    """
    labels = (
        "shear",
        "impact",
        "adjacent",
        "uncertain",
        "extra",
        "flanks",
        "flat",
        "alternating",
        "embedded",
    )
    flags = {name: np.zeros(len(q), bool) for name in labels}
    dt = float(t.f["dt"])
    cap = max(3, round(0.34 / dt))
    ready = np.isfinite(q).all(1) & np.isfinite(t.low)
    for a, b in ranges(ready & (t.low > 0.001), cut_edges=t.cuts):
        elevated = t.low[a:b] > 0.010
        empty = ~t.contact[a:b]
        if not empty.any():
            continue
        demand = q[a:b]
        norm = np.linalg.norm(demand, axis=1)
        xy = demand[:, :2]
        shear = np.linalg.norm(xy, axis=1)
        potential = shear > 0.6 * np.maximum(demand[:, 2], 0) + 0.28
        hot = np.flatnonzero(potential)
        for i, j in zip(hot, hot[1:]):
            if (j - i) * dt > 0.15 or not empty[i : j + 1].any():
                continue
            if np.dot(xy[i], xy[j]) < -0.60 * shear[i] * shear[j]:
                flags["shear"][a + i : a + j + 1] = True
        for i, j in ranges(empty):
            if not elevated[i:j].any() or j - i < 2:
                continue
            x = norm[i:j]
            h = elevated[i:j]
            peaks = x > 0.50
            quiet = x < 0.14
            zone = slice(a + i, a + j)
            if (peaks[1:-1] & h[1:-1]).any():
                flags["impact"][zone] = True
            if peaks.sum() >= 2:
                flags["uncertain"][zone] = True
                if quiet.any() and (peaks & h).any():
                    flags["flanks"][zone] = True
            if len(x) <= cap and min(x) > 0.18:
                flags["flat"][zone] = True
            if len(x) <= cap and (x > 0.28).sum() >= 2 and quiet.any():
                flags["alternating"][zone] = True
        if (norm > 0.5).sum() >= 2 and (norm < 0.14).any() and ((norm > 0.5) & elevated & empty).any():
            flags["extra"][a:b] = True
        if b - a >= 3:
            inside = (norm[1:-1] > 0.5) & elevated[1:-1] & empty[1:-1]
            flags["adjacent"][a + 1 : b - 1] |= inside
            if (inside & (np.minimum(norm[2:], norm[:-2]) < 0.14)).any():
                flags["embedded"][a:b] = True
    return flags


def screen(t, s, w, local, derived, ratio):
    d = enhanced(t, s, w, local, derived, ratio)
    residual = separated(t, d.scores["q"])
    d.scores["separated"] = residual
    n = len(t.keep)
    close = Closures(s.masks["base"], t.cuts)

    def add(k, prior, late):
        d.diagnostic[k] = (dict(prior), dict(late))
        d.masks[k] = close(combined(prior, n), combined(late, n))

    extra = residual["impact"] | residual["flanks"] | residual["shear"]
    pre, post = d.diagnostic["floor_partial"]
    add("screen", dict(pre, separated=extra), post)
    add(
        "hard",
        dict(pre, separated=extra | residual["uncertain"] | residual["adjacent"] | residual["extra"]),
        post,
    )
    add(
        "limited",
        dict(pre, separated=residual["shear"] | residual["flanks"] | residual["embedded"]),
        post,
    )
    for mode in ("weak", "time", "upper", "early", "strict"):
        initial, late = d.diagnostic["floor_partial_" + mode]
        add("screen_" + mode, dict(initial, separated=extra), late)
    return d
