"""Adjudicate local evidence separately from multi-stride model agreement.

An observation may share a three-point stencil with a ground reaction at
one of its neighbors. That ambiguity belongs to a boundary sample, not
every sample in the stride. Keep high internal peaks independently visible.
"""

from __future__ import annotations

import numpy as np

from .core import ranges
from .dynamics import G
from .gait_dynamics import norm
from .gait_local import repeated
from .gait_resolution import Closures, combined, decide


def open_ends(t):
    """An unbracketed lift has no measured takeoff or landing.

    Only source boundaries and confirmed discontinuities start an open
    interval here. A quiet toe or heel already present at the boundary
    needs no artificial head/tail trimming.
    """
    step = float(t.f["dt"])
    limit = int(np.ceil(0.42 / step))
    count = max(2, round(0.06 / step))
    guard = max(1, round(0.035 / step))
    active = (np.abs(t.z) < 0.018) & (t.speed <= 0.10)
    bad = np.zeros(len(active), bool)
    for start, end in ranges(t.f["valid"] & (t.f["quality"] == 0), cut_edges=t.f["cut_edges"]):
        for direction in (1, -1):
            ix = np.arange(start, end)[::direction][:limit]
            if len(ix) < count or t.side[ix[0]] == 4:
                continue
            stable = np.lib.stride_tricks.sliding_window_view(active[ix], count, axis=0)
            hit = np.flatnonzero(stable.all(-1).any(-1))
            if not len(hit) or hit[0] == 0:
                continue
            j = int(hit[0])
            # Admit an existing contact when the recording starts during
            # roll on the same plane. An unsupported or elevated prefix
            # cannot be verified by a later stable contact alone.
            prior = ix[:j]
            if (
                (~t.contact[prior]).any()
                or np.all(t.z[prior] > 0.010, axis=1).any()
                or (t.low[prior] < -0.010).any()
            ):
                bad[ix[: j + guard]] = True
    return bad


def contact_depth(t, *, single=0.020):
    """A missing heel must not erase an observed toe below the plane.

    Record shallow repeated contradictions separately. Only an open edge
    with direct depth evidence invokes the full bilateral check.
    """
    dt = float(t.f["dt"])
    evidence = np.isfinite(t.z)
    too_low = (t.z < -0.020 - 1e-9) & evidence
    deep = (t.z < -0.030 - 1e-9) & evidence
    raw = ((t.z[:, :2] < -single - 1e-9) & evidence[:, :2]).any(1) | deep.any(1)
    valid = (t.f["quality"] == 0) & t.f["valid"]
    depth = raw & valid
    edge = np.zeros_like(depth)
    gap = np.zeros_like(depth)
    count = max(2, round(0.06 / dt))
    limit = int(np.ceil(0.5 / dt))
    for a, b in ranges(valid, cut_edges=t.cuts):
        low = too_low[a:b].any(1)
        depth[a:b] |= repeated(low, count)
        for direction in (1, -1):
            ix = np.arange(a, b)[::direction][:limit]
            hit = np.flatnonzero(depth[ix])
            if not len(hit) or hit[0] * dt > 0.25:
                continue
            first = int(hit[0])
            for side in range(2):
                ids = [side, side + 2]
                positions = t.z[ix][:, ids]
                conflicts = too_low[ix][:, ids].any(1)
                if not conflicts[: first + count].any():
                    continue
                # Landing of the unaffected foot is not a witness.
                near = ((np.abs(positions) <= 0.018) & (t.speed[ix][:, ids] <= 0.10)).any(1)
                recent = repeated(near & ~conflicts, count)
                settled = np.flatnonzero(recent & (np.arange(len(ix)) > first))
                until = int(settled[0]) if len(settled) else len(ix)
                edge[ix[:until]] = True
        gap[a:b] = ~evidence[a:b].all(1) & ~t.contact[a:b]
    return depth, edge, gap


def line_error(points, dt):
    """Axis-wise minimax error after gravity subtraction, combined in L2.

    In one axis this equals half the largest deviation of an interior
    sample from the chord through any two other samples. A straight line
    must intersect every sample's error interval. Pairwise intersections
    of the resulting slope constraints suffice. Returns metres.
    """
    n = len(points)
    if n < 3 or np.shape(points) != (n, 3) or not np.isfinite(points).all() or not 0 < dt < np.inf:
        raise ValueError("finite uniformly sampled trajectory required")
    p = np.array(points, dtype=float)
    p[:, 2] += 0.5 * G * (dt * np.arange(n)) ** 2
    peak = np.zeros(3)
    for i in range(n - 2):
        # Largest difference of two sequential slopes, expressed at the
        # middle sample, with a common endpoint i.
        j, k = np.triu_indices(n - i - 1, k=1)
        j = j + i + 1
        k = k + i + 1
        error = p[j] - p[i] - (p[k] - p[i]) * ((j - i) / (k - i))[:, None]
        peak = np.maximum(peak, np.abs(error).max(0))
    return float(norm(peak) * 0.5)


def anomalies(t, q):
    """Retain location, magnitude and observability of residual loads."""
    names = (
        "interior",
        "extreme",
        "supported",
        "independent",
        "two",
        "both",
        "quiet",
        "contrast",
        "coherent",
        "edge",
        "mixed",
        "reverse",
        "steady",
        "single",
        "small",
        "sub_mm",
        "tiny",
        "one",
        "outer",
        "diagonal",
        "energy",
        "high_only",
    )
    out = {k: np.zeros(len(q), bool) for k in names}
    dt = float(t.f["dt"])
    good = np.isfinite(q).all(1) & np.isfinite(t.z).all(1) & (t.low > 0.010)
    for a, b in ranges(good, cut_edges=t.cuts):
        region = slice(a, b)
        free = ~t.contact[region]
        if not free.any():
            continue
        u = q[region]
        z = u[:, 2]
        f = norm(u)
        high = t.low_min[region] > 0.002
        center = np.arange(len(u))
        mid = (center > 0) & (center < len(u) - 1)
        inside = mid & free
        hot = (f > 0.28) & free
        strong = (f > 0.45) & free
        elevated = high & hot
        burst = (f > 0.18) & free
        quiet = (f < 0.14) & free
        out["interior"][region] = (strong & inside).any()
        out["extreme"][region] = (strong & inside & high).any()
        out["two"][region] = hot.sum() >= 2
        out["both"][region] = strong.sum() >= 2
        out["independent"][region] = elevated.sum() >= 2
        out["single"][region] = (strong & high).any()
        out["one"][region] = strong.any()
        out["quiet"][region] = burst.sum() >= 2 and quiet.any()
        out["contrast"][region] = burst.sum() >= 2 and quiet.any() and (burst & mid).any()
        out["coherent"][region] = free.sum() >= 2 and min(f[free]) > 0.14 and np.ptp(f[free]) < 0.10
        out["outer"][region] = bool((strong & ~mid).sum() >= 2)
        # Horizontal load outside a friction allowance or a downward
        # contact force cannot be explained by moving the touchdown time.
        adverse = norm(u[:, :2]) > 0.60 * np.maximum(z, 0) + 0.14
        invalid = (adverse | (z < -0.14)) & free
        out["mixed"][region] = invalid.sum() >= 2
        out["diagonal"][region] = (invalid & hot).sum() >= 2
        out["edge"][region] = ((~invalid) & hot & ~mid).any()
        out["supported"][region] = (strong & ~invalid).any()
        if 1 < len(u) <= max(3, round(0.42 / dt)):
            turns = (u @ u.T) < -0.6 * np.outer(f, f)
            out["reverse"][region] = (turns & np.outer(burst, burst)).any()
        out["energy"][region] = np.sum(f[inside] ** 2) > 0.45**2
        out["steady"][region] = (burst).sum() >= 2 and (burst | ~free).all()
        out["small"][region] = (hot & mid).any()
        out["high_only"][region] = (strong & mid).any()
        if b - a <= max(3, round(0.42 / dt)) and (burst.any() or strong.any()):
            bias = line_error(t.com[a - 1 : b + 1], dt)
            out["sub_mm"][region] = bias <= 0.001
            out["tiny"][region] = bias <= 0.0005
    return out


def adjudicate(t, s, w, local, derived):
    d = decide(t, s, w, grade=derived["grade"])
    q = d.scores["q"]
    x = anomalies(t, q)
    d.scores["alerts"] = x
    base = s.masks["base"]
    bridge = Closures(base, t.cuts)
    n = len(base)
    pre = {k: v for k, v in d.initial.items() if k != "intermittent"}
    pre.update(step=local["short"], pitch=local["pitch"], open_end=open_ends(t))
    after = d.fresh

    def put(name, before, late=after):
        d.diagnostic[name] = (dict(before), dict(late))
        d.masks[name] = bridge(combined(before, n), combined(late, n))

    depth, edge, missing = contact_depth(t)
    put("anchors", pre)
    pre = dict(pre, depth=depth, below_edge=edge)
    mandatory = x["extreme"] | x["independent"]
    strong = x["interior"] | x["both"]
    sparse = x["coherent"] | x["contrast"]
    abnormal = strong | x["independent"] | sparse
    veto = dict(pre, intermittent=abnormal)
    put("located", veto)
    for mm in (21, 22, 23, 25, 30):
        raw, _, _ = contact_depth(t, single=mm * 0.001)
        put("depth" + str(mm), dict(veto, depth=raw))
    put("no_visible_depth", {k: v for k, v in veto.items() if k not in ("depth", "below_edge")})
    put("all_observed", dict(veto, missing=missing))
    for tag, value in {
        "center": x["interior"],
        "nine": mandatory,
        "rim": strong,
        "wide": abnormal | x["quiet"] | x["mixed"],
        "load": abnormal | x["single"],
        "friction": strong | x["diagonal"] | sparse,
        "energy": abnormal | x["energy"],
        "height": mandatory | x["both"] | sparse,
        "stable": abnormal & ~x["tiny"],
        "tolerant": abnormal & ~x["sub_mm"],
        "impulse": abnormal | x["quiet"],
    }.items():
        put("local_" + tag, dict(pre, intermittent=value))
    put("open_pitch", dict(veto, pitch=local["all_pitch"]))
    put("open_steep", dict(veto, step=local["tip"]))
    put("no_open", {k: v for k, v in veto.items() if k != "open_end"})
    put("no_bracket", {k: v for k, v in veto.items() if k not in ("step", "pitch")})
    put("only_fit", veto, {k: after[k] for k in ("fit", "outside")})
    put("without_grade", dict(veto, incline=w["rising"]))
    return d
