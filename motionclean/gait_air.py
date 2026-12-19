"""Independent finite-difference envelopes for intervals with a measured lift.

When both feet are clear, only gravity is allowed. This is more restrictive
than arbitrary impulses in the friction cone. Geometry and force are kept as
separate observations; no proof of actual contact follows from either.
"""

from __future__ import annotations

import numpy as np

from .core import ranges
from .dynamics import G
from .gait_dynamics import norm


def flight_bound(t, tracks, *, max_time=0.16):
    """Certify disagreement for every convex mixture under a common direction.

    Record the largest guaranteed component of error in metres for any of
    three sampled positions. Clear and nominal use only triples inside a
    consecutive interval high enough for the given set of foot models.
    Anchor permits one neighbouring sample on each side for comparison.
    """
    n = len(t.keep)
    dt = t.f["dt"]
    if tracks.shape != (6, n, 3) or not 0 < dt < np.inf or not 0 < max_time < np.inf:
        raise ValueError("six source-aligned centroid tracks and a positive clock required")
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(tracks).all((0, 2))
    free = valid & ~t.contact & np.isfinite(t.z).all(1)
    masks = dict(
        clear=free & (t.low_min > 0.010),
        visible=free & (t.low_min > 0.002),
        nominal=free & (t.low > 0.010),
        off=free & (t.low > 0.001),
    )
    marks = {key: np.full(n, np.nan) for key in (*masks, "anchor", "prior")}
    # Number of unavailable frames in [i-s,i+s].
    sums = {key: np.r_[0, np.cumsum(~x)] for key, x in masks.items()}
    for a, b in ranges(valid, cut_edges=t.cuts):
        for s in range(1, min(int(max_time / (2 * dt) + 1e-9), (b - a - 1) // 2) + 1):
            sl = slice(a + s, b - s)
            ids = np.arange(a + s, b - s)
            mid = tracks[:, sl]
            # g*τ²/4 times a dimensionless demand. Use distance directly
            # to avoid turning high-rate round-off into large accelerations.
            value = ((tracks[:, a : b - 2 * s] - mid) + (tracks[:, a + 2 * s : b] - mid)) / 4
            value[..., 2] += G * (dt * s) ** 2 / 4
            mag = norm(value[0])
            direction = value[0] / np.maximum(mag[:, None], 1.0e-25)
            minimum = np.maximum(np.einsum("mij,ij->mi", value, direction).min(0), 0.0)
            for key, c in sums.items():
                inside = c[ids + s + 1] == c[ids - s]
                marks[key][sl] = np.fmax(marks[key][sl], np.where(inside, minimum, np.nan))
                if key == "clear":
                    marks["prior"][sl] = np.fmax(marks["prior"][sl], np.where(inside, mag, np.nan))
                    adjacent = c[ids + s] == c[ids - s + 1]
                    marks["anchor"][sl] = np.fmax(
                        marks["anchor"][sl], np.where(adjacent, minimum, np.nan)
                    )
    marks["observed"] = valid
    return marks


ARMS = (
    "original",
    "phase",
    "selected",
    "bounded",
    "middle",
    "air",
    "inside",
    "visible",
    "nominal",
    "grid",
    "boundary",
    "pressure",
    "timed",
    "inner",
    "audit",
    "evidence",
)


def evidence_spans(t, marks, key, radius):
    """Keep the entire suspect free interval out, without touching its neighbours."""
    free = t.f["valid"] & (t.f["quality"] == 0) & ~t.contact & np.isfinite(t.z).all(1)
    high = {"clear": t.low_min > 0.010, "visible": t.low_min > 0.002, "nominal": t.low > 0.010}
    held = np.zeros_like(free)
    for a, b in ranges(free & high[key] & marks["observed"], cut_edges=t.cuts):
        if (marks[key][a:b] > radius).any():
            held[a:b] = True
    return held


def evaluate(t, s, w, d, tracks):
    """Compare removal, trigger strength, and timing hypotheses separately."""
    from .gait_admission import classify
    from .gait_resolution import Closures, combined

    classify(t, s, w, d, tracks)
    f = flight_bound(t, tracks)
    d.scores["flight_bound"] = f
    pre, late = d.diagnostic["bounded"]
    n = len(t.keep)
    join = Closures(s.masks["base"], t.cuts)

    def record(name, guards, after=late):
        d.diagnostic[name] = (dict(guards), dict(after))
        d.masks[name] = join(combined(guards, n), combined(after, n))

    def drop(p, *remove):
        return {k: x for k, x in p.items() if k not in remove}

    elevated = evidence_spans(t, f, "clear", 0.00125)
    # A gap in even one model splits the evidence window. Do not
    # grant an extra free-motion extension through an unobserved point.
    blind = t.f["valid"] & (t.f["quality"] == 0) & ~f["observed"]
    if blind.any():
        pre = dict(pre, track_unavailable=blind)
    clear = dict(pre, free_motion=elevated)
    alternate = (f["visible"] > 0.0015) | (f["nominal"] > 0.0015)
    record("middle", dict(pre, free_motion=f["clear"] > 0.0015))
    record("inside", dict(pre, free_motion=evidence_spans(t, f, "clear", 0.0015)))
    record("air", clear)
    record("visible", dict(clear, visible=evidence_spans(t, f, "visible", 0.0015)))
    record("nominal", dict(clear, nominal=evidence_spans(t, f, "nominal", 0.0015)))
    record("grid", dict(clear, adjacent=f["anchor"] > 0.0015))
    record("boundary", dict(drop(clear, "phase"), flight_shape=alternate))
    record("pressure", dict(clear, flight_shape=alternate))
    record(
        "timed",
        dict(drop(clear, "phase"), flight_shape=alternate),
        dict(late, fit=late["fit"] | ~w["fit"]),
    )
    record("inner", dict(clear, free_motion=evidence_spans(t, f, "clear", 0.001)))
    record("audit", clear, {k: late[k] for k in ("outside", "missing")})
    record("evidence", clear, dict(late, model=s.flags["rejected"]))
    for key in ARMS:
        y = d.masks[key]
        if (y & (~t.f["valid"] | (t.f["quality"] != 0))).any() or (
            y & ~s.masks["base"] & ~s.flags["seen"]
        ).any():
            raise ValueError("eligibility changed")
    for key, parent in (
        ("air", "inside"),
        ("inside", "middle"),
        ("middle", "bounded"),
        ("air", "audit"),
        ("inner", "air"),
        ("visible", "air"),
        ("nominal", "air"),
        ("grid", "air"),
        ("evidence", "air"),
    ):
        if (d.masks[key] & ~d.masks[parent]).any():
            raise ValueError("non-monotone")
    return d
