"""Separate possible sub-frame support at a flight edge from internal loads.

All outputs are sensitivity studies. In particular the upper speed, normal
force ceiling and clearance are explicit hypotheses, not measurements.
"""

from __future__ import annotations

import numpy as np

from .core import ranges
from .gait_contact import adjudicate
from .gait_dynamics import norm
from .gait_local import repeated
from .gait_resolution import Closures, combined


def neighbor_reaction(z, deadline, limit=4.0):
    """Adjacent triangle contribution required by a positive edge impulse.

    Time is normalized to one sample interval. Nonnegative normal force
    bounded by limit must supply z = integral(t f(t), 0..deadline).
    Concentrating it as late as possible minimizes the simultaneous
    integral of (1-t) f(t) in the previous stencil. Reverse for landing.
    """
    z, u = np.broadcast_arrays(np.asarray(z, float), np.asarray(deadline, float))
    if limit <= 0 or not np.isfinite(limit):
        raise ValueError("positive load bound")
    feasible = (z >= 0) & (u >= 0) & (u <= 1) & np.isfinite(u) & (z <= 0.5 * limit * u**2 + 1e-12)
    length = u - np.sqrt(np.maximum(0, u**2 - 2 * z / limit))
    return np.where(feasible, np.maximum(length * limit - z, 0), np.inf)


def spill(t, q, scale=1.0, slack=0.14):
    """A neighboring foot can contribute only at an observed same-side edge.

    Return possible, not established, explanations of a large upward load.
    A zero-slope elevated foot supplies no launch/landing timing evidence.
    The hypothetical speed envelope uses the observed point speed and its
    immediate vertical secants, times a stated sensitivity factor.
    """
    dt = t.f["dt"]
    z = t.z
    usable = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(q).all(1)
    allowed = np.zeros(len(z), bool)
    capacity = np.zeros(len(z))
    for before in (True, False):
        j = np.arange(1, len(z) - 1)
        near = j - 1 if before else j + 1
        ok = usable[j] & usable[near] & t.contact[near] & ~t.contact[j]
        ok &= ~t.cuts[j] & ~t.cuts[j + 1]
        keep = j[ok]
        if not len(keep):
            continue
        flank = near[ok]
        side = t.side[flank, None]
        tracked = (side == 3) | (side == np.array([1, 2, 1, 2]))
        v = np.maximum.reduce(
            (t.speed[keep], np.abs(z[keep] - z[keep - 1]) / dt, np.abs(z[keep + 1] - z[keep]) / dt)
        )
        h = z[keep]
        near_height = z[flank]
        motion = (h - near_height) > 0
        ok = tracked & motion & (np.abs(near_height) <= 0.010) & (h > 0.002) & np.isfinite(v)
        last = 1.0 - np.maximum(h - 0.002, 0.0) / np.maximum(1e-12, v * scale * dt)
        deadline = np.max(np.where(ok, np.clip(last, 0, 1), 0.0), axis=1)
        z_req = q[keep, 2]
        normal = np.maximum(z_req - slack, 0)
        lateral = norm(q[keep, :2])
        previous = np.maximum(q[flank, 2] + slack, 0)
        mandatory = neighbor_reaction(normal, deadline)
        fits = (
            (mandatory <= previous) & (z_req > slack) & (lateral <= 0.6 * np.maximum(z_req, 0) + slack)
        )
        allowed[keep] |= fits
        capacity[keep] = np.maximum(capacity[keep], 2 * deadline**2)
    return allowed, capacity


def supported_runs(t, q):
    """Test weak or absent measurements of the supporting foot as a group."""
    result = {k: np.zeros(len(q), bool) for k in ("straight", "short", "level", "glide", "floating")}
    dt = t.f["dt"]
    n = max(2, int(np.ceil(0.04999 / dt)))
    ok = np.isfinite(q).all(1) & np.isfinite(t.low)
    for a, b in ranges(ok, cut_edges=t.cuts):
        u = q[a:b]
        straight = norm(u - [0, 0, 1.0]) < 0.14
        weak = ~t.contact[a:b]
        for i, j in ranges(straight):
            if j - i < n or not weak[i:j].any():
                continue
            sl = slice(a + i, a + j)
            result["straight"][sl] = True
            fast = (t.speed[sl] > 0.27).all(1)
            if (fast & weak[i:j]).any():
                result["glide"][sl] = True
            if weak[i:j].sum() >= n:
                result["short"][sl] = True
            if (t.low[sl] > 0.002).any():
                result["level"][sl] = True
        result["floating"][a:b] = repeated(weak & (np.abs(u[:, 2] - 1) < 0.14), n)
    return result


def free_motion(t, q, maybe, *, tight=0.28):
    """Mark complete elevated phases and keep the edge trade-off explicit."""
    live = np.isfinite(q).all(1) & ~t.contact & np.isfinite(t.z).all(1)
    slacks = (
        "internal",
        "elevated",
        "adjacent",
        "explanation",
        "adverse",
        "minimum",
        "alternating",
        "mid_burst",
        "bias3d",
        "repeat",
        "far",
        "opposed",
        "near",
        "hollow",
        "steep",
        "wide",
        "cross",
    )
    flags = {k: np.zeros(len(q), bool) for k in slacks}
    for a, b in ranges(live & (t.low > 0.010), cut_edges=t.cuts):
        sl = slice(a, b)
        u = q[sl]
        f = norm(u)
        z = u[:, 2]
        n = len(u)
        mid = (np.arange(n) > 0) & (np.arange(n) < n - 1)
        edges = ~mid
        veto = f > 0.45
        push = norm(u[:, :2]) > 0.14 + 0.6 * np.maximum(z, 0)
        bad = push | (z < -0.14)
        high = t.low_min[sl] > 0.002
        weak = f > 0.18
        strong = f > tight
        open_edge = maybe[sl] & edges
        unverified = ~open_edge
        conditions = dict(
            internal=(mid & veto).any(),
            elevated=(high & veto & mid).any(),
            adjacent=(veto & edges).sum() == 2,
            explanation=(veto & unverified).sum() >= 2,
            adverse=(bad & strong).sum() >= 2,
            minimum=n >= 2 and (f > 0.14).all() and np.ptp(f) < 0.10,
            alternating=(weak & unverified).sum() >= 2 and np.min(f) < 0.14,
            mid_burst=(weak & unverified).sum() >= 2 and (weak & mid).any() and np.min(f) < 0.14,
            bias3d=n >= 2 and np.min(f) > 0.14 and np.max(norm(u - u.mean(0))) < 0.08,
            repeat=(strong & high).sum() >= 2,
            far=(veto & high).any(),
            opposed=(weak & bad).sum() >= 2,
            near=(veto & unverified & edges).any(),
            hollow=(veto & high & unverified).sum() >= 2,
            steep=(strong & mid).any(),
            wide=(strong & unverified).sum() >= 2,
            cross=n >= 2 and weak.all() and norm(u.mean(0)) > 0.18,
        )
        for name, yes in conditions.items():
            flags[name][sl] = yes
    return flags


def examine(t, s, w, local, derived):
    """Retain an explicit cost for each rule and for its one-way removal."""
    d = adjudicate(t, s, w, local, derived)
    q = d.scores["q"]
    base = s.masks["base"]
    n = len(base)
    join = Closures(base, t.cuts)
    pre, late = d.diagnostic["depth25"]
    pre = {
        k: v
        for k, v in pre.items()
        if k not in ("intermittent", "pair", "spin", "bias", "phase", "coherent")
    }
    possible, cap = spill(t, q)
    loads = free_motion(t, q, possible)
    lower = supported_runs(t, q)
    d.scores.update(possible=possible, cap=cap, loads=loads, lower=lower)
    orient = ("pair", "spin", "bias", "phase", "coherent")

    def put(k, prior, addition=late):
        d.diagnostic[k] = (dict(prior), dict(addition))
        d.masks[k] = join(combined(prior, n), combined(addition, n))

    def combine(names=()):
        return combined({k: loads[k] for k in names.split()}, n)

    moderate = combine("internal explanation adverse minimum")
    strict = combine("internal explanation adverse minimum mid_burst repeat")
    support = dict(pre, **{k: w[k] for k in orient}, constant=lower["straight"])
    candidate = dict(support, intermittent=moderate)
    put("partial", candidate)
    put("partial_strict", dict(support, intermittent=strict))
    put("partial_weak", dict(support, intermittent=combine("elevated hollow minimum")))
    put("partial_time", dict(support, intermittent=combine("internal minimum adjacent")))
    put("partial_peak", dict(support, intermittent=combine("internal minimum adjacent repeat")))
    put("partial_raw", dict(support, intermittent=combine("internal minimum adjacent adverse")))
    put("partial_clear", dict(support, intermittent=combine("internal minimum adverse adjacent wide")))
    put(
        "partial_margin",
        dict(support, intermittent=combine("internal minimum explanation opposed mid_burst")),
    )
    put("partial_max", dict(support, intermittent=combine("internal minimum far near repeat")))
    put("partial_prior", dict(pre, constant=lower["straight"], intermittent=moderate))
    put("partial_no_trim", dict(candidate, open_end=np.zeros(n, bool)))
    put("partial_no_level", dict(candidate, constant=np.zeros(n, bool)))
    put("partial_short", dict(candidate, constant=lower["short"]))
    put("partial_no_shift", dict(candidate, **{k: d.initial[k] for k in orient}))
    put("partial_shortarm", candidate, dict(late, fit=s.flags["seen"] & ~w["fit"]))
    put("partial_agree", candidate, dict(late, raw=s.flags["disagree"] | s.flags["rejected"]))
    put("partial_noprior", {}, dict(late, previous=combined(candidate, n)))
    put("partial_upper", candidate, {k: late[k] for k in ("outside", "fit")})
    put("partial_nonear", candidate, dict(late, unassigned=s.flags["unassigned"]))
    put("partial_early", candidate, {k: x for k, x in late.items() if k != "risk"})
    return d
