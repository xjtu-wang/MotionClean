"""Whole-recording exception for offline comparison only, never a training index."""

import numpy as np

from .core import ranges
from .dynamics import G
from .gait_rim import axes


def roll_change(m, d):
    """Maximum transverse change between successive steady poses of one foot."""
    o = axes(m)
    w = []
    for j in range(2):
        z = []
        for a, b in ranges((d["speed"][:, j] < 0.2) & (d["speed"][:, j + 2] < 0.2)):
            if np.linalg.norm(np.ptp(o.up[a:b, j], axis=0)) < 0.08 and b - a >= max(
                2, round(0.10 / m.dt)
            ):
                z.append((a, b, np.mean(o.up[a:b, j], 0)))
        for (a, b, u), (c, e, v) in zip(z, z[1:]):
            if (c - b) * m.dt > 1.1:
                continue
            n = np.cross(u + v, o.toe[a, j])
            w.append(abs((u - v) @ n) / max(np.linalg.norm(n), 1e-10))
    return max(w, default=0)


def shelf(d):
    """Flag sustained load high above the dominant floor, even if the plane refits."""
    dt = float(d["dt"])
    n = max(3, round(0.7 / dt))
    p = d["plane"]
    z = np.fmin.reduce(d["z"], axis=1) + p
    valid = np.isfinite(z) & d["valid"]
    if n > len(p) or not valid.any():
        return np.zeros(len(p), bool)
    q = np.diff(d["com"][:, 2], 2) / (G * dt**2) + 1
    windows = np.lib.stride_tricks.sliding_window_view
    elevated = windows(z - np.median(z[valid]), n) > 0.015
    raised = (elevated.sum(1) >= 0.85 * n) & windows(valid, n).all(1)
    force = windows(q, n - 2).mean(1) > 0.6
    flagged = np.convolve((raised & force).astype(int), np.ones(n, dtype=int)) > 0
    # A long, independently refitted floor may be a usable separate clip.
    # Leave its segmentation to the prior rather than discarding the entire level.
    for a, b in ranges(flagged):
        if (b - a) * dt >= 2 and np.median(p[a:b]) - np.median(z[valid]) > 0.015:
            flagged[a:b] = False
    return flagged


def limits(d, duration=0.267):
    """Report minimum tolerances for one source under fixed window definitions."""
    dt = float(d["dt"])
    n = max(2, round(duration / dt))
    p = d["plane"]
    if len(p) < max(4, n) or not np.isfinite(p).all() or not d["valid"].all():
        return None
    world = d["z"] + p[:, None]
    if not np.isfinite(world).all() or not np.isfinite(d["com"]).all():
        return None
    lo = np.nanmin(world, axis=1)
    ref = np.median(lo)
    band = np.lib.stride_tricks.sliding_window_view(lo - ref, n)
    q = np.diff(d["com"], n=2, axis=0) / (G * dt**2) + [0, 0, 1]
    # An isolated spike is only diagnostic. Two in the same short interval are different.
    z = q[:, 2]
    peaks = (z > 2) & np.r_[False, z[:-1] < 0.5] & np.r_[z[1:] < 0.5, False]
    ix = np.flatnonzero(peaks)
    pair = np.any(np.diff(ix) * dt <= 0.25)
    # Compare physical landing height with a common floor, separately from instantaneous peaks.
    rest = []
    for j in range(2):
        h = np.fmin(world[:, j], world[:, j + 2])
        speed = np.minimum(d["speed"][:, j], d["speed"][:, j + 2])
        for a, b in ranges((h <= lo + 0.015) & (speed <= 0.30)):
            if b - a >= max(2, round(0.1 / dt)):
                rest.append(np.median(h[a:b]) - ref)
    # Elevated feet with nearly constant COM velocity, including a missing support.
    uniform = (np.linalg.norm(q - [0, 0, 1], axis=1) < 0.1) & (d["z"].min(1)[1:-1] > 0.003)
    hover = any(
        b - a >= max(2, round(0.05 / dt)) and np.any(d["side"][1 + a : b + 1] == 0)
        for a, b in ranges(uniform)
    )
    # A persistent and slowly varying lateral load despite raised feet.
    longest = 0
    elevated = (
        (d["z"].min(1)[1:-1] > 0.001)
        & (np.linalg.norm(q, axis=1) > 0.25)
        & (np.linalg.norm(q[:, :2], axis=1) > 0.12)
    )
    for a, b in ranges(elevated):
        if b - a < 3:
            continue
        for i, j in ranges(np.linalg.norm(np.diff(q[a:b], axis=0), axis=1) < 0.18):
            if np.any(d["side"][1 + a + i : 2 + a + j] == 0):
                longest = max(longest, j - i + 1)
    locomotion = all(np.any(d["side"] == foot) for foot in [1, 2])
    return dict(
        shelf=bool(shelf(d).any()),
        roll=float(d["roll"]),
        hover=hover,
        load_seconds=longest * dt,
        locomotion=locomotion,
        plane_mm=1000 * np.ptp(p),
        below_mm=-1000 * (lo - ref).min(),
        high_mm=1000 * band.min(1).max(),
        low_mm=-1000 * band.max(1).min(),
        rest_mm=1000 * max(map(abs, rest), default=np.inf),
        peak=np.linalg.norm(q, axis=1).max(),
        isolated=int(peaks.sum()),
        pair=bool(pair),
        scene=bool(d["asset"].any() or d["level"].any() or (d["side"] == 4).any()),
    )


def exception(met, events, *, paired=True):
    if (
        met is None
        or met["shelf"]
        or not met["locomotion"]
        or met["hover"]
        or met["load_seconds"] >= 0.12
        or met["roll"] > 0.35
        or met["scene"]
        or (paired and met["pair"])
    ):
        return False
    if not all(
        met[k] <= v
        for k, v in dict(plane_mm=12, below_mm=29, high_mm=15, low_mm=20, rest_mm=29, peak=3.6).items()
    ):
        return False
    for e in events:
        if e["action"] == "hint":
            continue
        if e["part"] not in (
            "LeftFoot",
            "RightFoot",
            "LeftToeBase",
            "RightToeBase",
            "LeftLeg",
            "RightLeg",
        ):
            return False
        limit = {
            ("review", "direction_reversals"): 2.18,
            ("review", "local_rotation"): 1.02,
            ("cut", "step_rad"): 1.25,
        }.get((e["action"], e["reason"]))
        if limit is None or not e["score"] <= limit:
            return False
    return True


def signals(m):
    from .run_flight import raw_scan, trace

    t = trace(m)
    f = t.f
    d = dict(
        dt=m.dt,
        z=t.z,
        plane=f["plane"],
        speed=t.speed,
        valid=f["valid"],
        com=t.com,
        side=t.side,
        asset=f["asset_review"] | f["policy_review"] | (f["interaction_bits"] != 0),
        level=f["level_change"] | f["open_descent"] | f["local_slope"] | f["intermediate_level"],
    )
    d["roll"] = roll_change(m, d)
    return d, raw_scan(m, "fusion")[0]["events"]


def evaluate(m):
    from .run_context import evaluate as prior

    d, events = signals(m)
    met = limits(d)
    if exception(met, events):
        return np.ones(len(m.frames), bool), np.zeros(len(m.frames), bool), met
    arms, cuts = prior(m)
    return arms["openA"] & ~shelf(d), cuts, met
