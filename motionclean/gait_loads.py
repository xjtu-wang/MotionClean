"""Inspect sub-stride peaks independently of a reconstructed force history.

These are diagnostic strata. Inputs never include known contact times,
intervention positions, source take names or a ground-truth pose.
"""

from __future__ import annotations

import numpy as np

from .core import ranges
from .gait_dynamics import norm
from .gait_resolution import Closures, combined


def reversal(u, free, similarity=0.25):
    """A comparable pulse on either side of an unsupported sample.

    The middle demand may point in the other direction or have fallen
    markedly, without being below the static force tolerance.
    """
    if len(u) < 3:
        return np.zeros(0, bool)
    p, m, r = u[:-2], u[1:-1], u[2:]
    same = norm(p - r) < similarity * (norm(p) + norm(r))
    stronger = np.minimum(abs(p[:, 2]), abs(r[:, 2])) > 0.45
    changes = np.minimum(norm(p - m), norm(r - m)) > 0.28
    trough = (m[:, 2] * p[:, 2] < 0) | (norm(m) < 0.5 * np.minimum(norm(p), norm(r)))
    return free[1:-1] & same & stronger & changes & trough


def survey(t, q):
    """Do not infer that a free interval is safe if every sample is noisy.

    All samples come from the same quality interval and plane. Test a
    sustained flight and a low pass over the ground separately.
    """
    dt = float(t.f["dt"])
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(q).all(1)
    visible = valid & np.isfinite(t.z).all(1) & np.isfinite(t.low)
    flags = {
        k: np.zeros(len(q), bool)
        for k in (
            "triplet",
            "triple15",
            "triple35",
            "alternating",
            "excess",
            "series",
            "nearby",
            "near_pressure",
            "inside",
            "outside",
            "core",
            "all",
            "relaxed",
            "first",
            "uniform",
            "few",
            "feed",
            "every",
        )
    }
    for a, b in ranges(visible & (t.low > 0.001), cut_edges=t.cuts):
        if b - a < 2:
            continue
        sl = slice(a, b)
        u = q[sl]
        h = t.low[sl]
        normal = abs(u[:, 2])
        f = norm(u)
        strong = normal > 0.45
        hot = f > 0.45
        raised = h > 0.010
        missing = ~t.contact[sl]
        high = raised & missing
        # A footprint near the calibrated floor is not by itself evidence
        # of an external force. Do not test a fully supported stance.
        if not missing.any():
            continue
        for name, limit in (("triplet", 0.25), ("triple15", 0.15), ("triple35", 0.35)):
            marked = np.flatnonzero(reversal(u, missing, limit))
            if len(marked) and (b - a) * dt <= 0.34:
                flags[name][sl] = True
            else:
                for j in marked:
                    flags[name][a + j : a + j + 3] = True
        if (b - a) * dt > 0.42:
            continue

        def mark(name, active):
            if active:
                flags[name][sl] = True

        n = int(high.sum())
        few = high & strong
        middle = high.copy()
        middle[0] = middle[-1] = False
        interior = high.copy()
        interior[0] = interior[-1] = False
        if len(high) > 2:
            interior[1:-1] &= high[:-2] & high[2:]
        mark("alternating", few.sum() >= 2)
        mark("series", (hot & high).sum() >= 2)
        mark("excess", (hot & high).sum() >= 2 and (hot & middle).any())
        mark("core", (hot & interior).any())
        mark("inside", (hot & middle).any())
        mark("outside", (hot & high & (t.low_min[sl] > 0.002)).any())
        mark("all", (hot & high).any())
        mark("uniform", n >= 2 and strong[high].all())
        mark("nearby", not n and (hot & missing).any() and (f < 0.14).any())
        # Look at inferred contact edges too, but require uninterrupted
        # positive clearance and at least one unknown sample between them.
        high_min = h.min() > 0.002
        delta = np.ptp(h)
        if high_min and delta < 0.004:
            mark("near_pressure", hot.any() and ((f < 0.14).any() or strong.sum() >= 2))
            mark("feed", (f > 0.14 + 1e-9).any())
        near = h > 0.002
        if near.any():
            mark("every", np.sum((f > 0.18) & near) >= 2 and np.ptp(h[near]) < 0.008)
        mark("relaxed", (strong & middle).any() and n > 2)
        mark("first", bool(n and ((hot & high).any() and (f < 0.14).any())))
        mark("few", n >= 2 and (normal[high] > 0.28).sum() >= 2)
    return flags


def tests(t, s, w, d):
    """Keep each factor independently switchable after the earlier panels."""
    u = survey(t, d.scores["q"])
    d.scores["local"] = u
    base = s.masks["base"]
    n = len(base)
    close = Closures(base, t.cuts)
    pre, post = d.diagnostic["selected"]

    def put(key, early, late=post):
        d.diagnostic[key] = (dict(early), dict(late))
        d.masks[key] = close(combined(early, n), combined(late, n))

    for label, value in u.items():
        put("check_" + label, dict(pre, shape=value))
    p = dict(pre, triplet=u["triplet"], multiple=u["alternating"], proximity=u["near_pressure"])
    put("balanced", p)
    put("temporal", dict(p, inner=u["core"]))
    put("tight", dict(p, inner=u["inside"], multiple=u["series"]))
    put("uniform", dict(p, proximity=u["feed"]))
    put("energy", dict(p, inner=u["core"], proximity=u["feed"], multiple=u["series"]))
    put("strict_force", dict(p, inner=u["all"], proximity=u["feed"]))
    for k in ("balanced", "temporal", "tight", "uniform", "energy"):
        if (d.masks[k] & ~d.masks["selected"]).any() and k not in ("energy", "uniform"):
            raise ValueError("new flag admitted a previously blocked sample")
    return d
