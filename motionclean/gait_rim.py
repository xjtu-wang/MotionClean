"""Relative landing heights under bounded sideways foot tilt.

All corrections are counterfactual geometric evidence. A guessed lateral
axis or width cannot unflag a transition in the primary audit. The pure
correction and known-geometry arms isolate the cost of this restriction.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np

from .core import ranges
from .dynamics import G
from .gait_air import evidence_spans
from .gait_dynamics import norm
from .gait_levels import differences, relative
from .gait_resolution import Closures, combined
from .gait_transition import evaluate as review
from .gait_transition import without_anchors


@dataclass(frozen=True)
class Orientation:
    offset: np.ndarray
    up: np.ndarray
    toe: np.ndarray


def axes(m):
    """Vectors in each ankle's local coordinates. Root translation cancels."""
    v = []
    u = []
    for side in ("Left", "Right"):
        k = m.names.index(side + ("Foot" if side + "Foot" in m.names else "Ankle"))
        j = m.names.index(side + ("ToeBase" if side + "ToeBase" in m.names else "Ankle_tip"))
        u.append(m.world[:, k, 2, :])
        v.append(np.einsum("ni,nij->nj", m.xyz[:, j] - m.xyz[:, k], m.world[:, k]))
    return Orientation(relative(m), np.stack(u, 1), np.stack(v, 1))


def tilt(t, observations):
    """Estimate transverse axes separately on each intact plane and each foot.

    At least three stable points are required. Missing orientation has
    no vote and must not be treated as evidence that a shoe is level.
    """
    u = observations.up
    v = observations.toe
    n = len(t.keep)
    if u.shape != (n, 2, 3) or v.shape != u.shape or observations.offset.shape != (n, 2):
        raise ValueError("one aligned pair of local frames per sample required")
    usable = t.f["valid"] & (t.f["quality"] == 0)
    result = np.full((n, 2), np.nan)
    for a, b in ranges(usable, cut_edges=t.cuts):
        for k in range(2):
            normal = u[a:b, k]
            tip = v[a:b, k]
            good = np.isfinite(normal).all(1) & np.isfinite(tip).all(1)
            fit = good & (t.speed[a:b, k] <= 0.18)
            if fit.sum() < max(3, round(0.10 / t.f["dt"])):
                continue
            axis = np.cross(np.median(normal[fit], 0), np.median(tip[fit], 0))
            length = np.linalg.norm(axis)
            if length < 1e-5:
                continue
            result[a:b, k][good] = np.minimum(np.abs(normal[good] @ (axis / length)), 1.0)
    return result


def orient(t, obs, rho, *, half=0.055, height=0.08, level=0.016, tip=0.002):
    """Change only the tested height. Keep the original speed samples."""
    if not (0 < half < 0.20 and 0 < height < 0.30) or rho.shape != obs.offset.shape:
        raise ValueError("invalid sole assumptions")
    if (np.abs(rho[np.isfinite(rho)]) > 1).any():
        raise ValueError("invalid orientation")
    proxy = copy(t)
    proxy.z = t.z.copy()
    proxy.z[:, :2] -= half * rho
    offset = obs.offset + height * (1 - np.sqrt(1 - rho**2))
    return differences(proxy, offset, limit=level, toe_limit=tip)["confirmed"]


ARMS = (
    "original",
    "air",
    "landing",
    "anchor16",
    "anchored",
    "anchor1",
    "tilt_only",
    "rim16",
    "rim12",
    "rim_vote",
    "rim_any",
    "rim_all",
    "rim_narrow",
    "rim_wide",
    "rim_middle",
    "inner16",
    "centroid",
    "centroid25",
    "floor_risk",
    "rim_guard",
    "rim_strict",
    "known_time",
)


def unloaded(t, tracks, *, clearance=0.010):
    """A uniform acceleration tolerance only for visible flight interiors.

    The same cadence-independent lower bound is checked with a stencil
    semi-width of at least 1/30 s. Shorter spans are tested separately
    against a position error budget. All samples must have clearance.
    """
    n = len(t.keep)
    dt = float(t.f["dt"])
    if tracks.shape != (6, n, 3) or not 0 < dt < np.inf:
        raise ValueError("unmatched trajectories")
    known = (
        t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(t.z).all(1) & np.isfinite(tracks).all((0, 2))
    )
    if not 0 <= clearance < np.inf:
        raise ValueError("invalid minimum height")
    high = known & ~t.contact & (t.low_min > clearance)
    low = np.full(n, np.nan)
    for a, b in ranges(high, cut_edges=t.cuts):
        width = max(1, int(np.ceil((0.033332 / dt))))
        for s in range(width, min(int(0.08 / dt + 1e-9), (b - a - 1) // 2) + 1):
            ix = slice(a + s, b - s)
            mu = tracks[:, ix]
            q = ((tracks[:, a : b - 2 * s] - mu) + (tracks[:, a + 2 * s : b] - mu)) / (
                G * (s * dt) ** 2
            ) + [0, 0, 1]
            direction = q[0] / np.maximum(norm(q[0])[:, None], 1e-20)
            estimate = np.einsum("mij,ij->mi", q, direction).min(axis=0)
            low[ix] = np.fmax(low[ix], np.maximum(estimate, 0))
    return low


def apply(t, s, d, obs, tracks=None):
    rho = tilt(t, obs)
    steps = {}
    for mm in (35, 45, 55, 65, 75):
        steps[mm] = orient(t, obs, rho, half=mm / 1000)
    marks = np.stack([steps[k] for k in (45, 55, 65)])
    wide = orient(t, obs, rho, half=0.055, level=0.012)
    d.scores["tilt"] = rho
    d.scores["rim"] = steps
    use = Closures(s.masks["base"], t.cuts)
    n = len(t.keep)

    def emit(arm, parent, guard):
        pre, after = d.diagnostic[parent]
        before = dict(pre, lateral_height=guard)
        mask = use(combined(before, n), combined(after, n))
        no = without_anchors(t, mask)
        d.diagnostic[arm] = (dict(before, unanchored=no), dict(after))
        d.masks[arm] = mask & ~no

    emit("tilt_only", "air", steps[55])
    emit("rim16", "pair16", steps[55])
    emit("rim12", "pair12", wide)
    emit("rim_vote", "pair16", marks.sum(0) >= 2)
    emit("rim_any", "pair16", marks.any(0))
    emit("rim_all", "pair16", marks.all(0))
    emit("rim_narrow", "pair16", steps[35])
    emit("rim_wide", "pair16", steps[75])
    emit("rim_middle", "pair16", wide)
    if tracks is None:
        tracks = d.scores["tracks"]
    force = unloaded(t, tracks)
    d.scores["unsupported"] = force
    marks = d.scores["flight_bound"]
    review = evidence_spans(t, marks, "clear", 0.001)
    q14 = evidence_spans(t, dict(clear=force, observed=marks["observed"]), "clear", 0.14)
    q25 = evidence_spans(t, dict(clear=force, observed=marks["observed"]), "clear", 0.25)

    def additional(arm, parent, flag):
        pre, late = d.diagnostic[parent]
        # No anchor is ever constructed by a new veto.
        guards = dict(pre, unsupported_force=flag)
        y = use(combined(guards, n), combined(late, n))
        detached = without_anchors(t, y)
        d.diagnostic[arm] = (
            dict(guards, unanchored=pre.get("unanchored", np.zeros(n, bool)) | detached),
            dict(late),
        )
        d.masks[arm] = y & ~detached
        if np.any(d.masks[arm] & ~d.masks[parent]):
            raise ValueError("added a sample during review")

    additional("inner16", "rim16", review)
    additional("centroid", "rim16", q14)
    additional("centroid25", "rim16", q25)
    additional("floor_risk", "anchor16", review | q14)
    additional("rim_guard", "rim16", review | q14)
    additional("rim_strict", "rim12", review | q14)
    additional("known_time", "rim16", marks["anchor"] > 0.00125)
    for k, parent in (
        ("rim16", "anchor16"),
        ("rim12", "anchored"),
        ("rim12", "rim_middle"),
        ("rim_strict", "rim_guard"),
        ("rim_guard", "floor_risk"),
        ("rim_any", "rim_vote"),
        ("rim_vote", "rim_all"),
        ("rim_middle", "rim16"),
    ):
        if (d.masks[k] & ~d.masks[parent]).any():
            raise ValueError("a review rule granted access")
    return d


def evaluate(t, s, w, d, tracks, obs):
    review(t, s, w, d, tracks, obs.offset)
    return apply(t, s, d, obs, tracks)
