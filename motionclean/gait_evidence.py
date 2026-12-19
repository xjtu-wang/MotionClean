"""Keep local evidence separate from agreement with a complete stride."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import ranges
from .gait_dynamics import norm
from .run_confidence import timing
from .run_mechanics import DEFAULT, landmarks
from .run_phase import intervals, roll


def bounds(t):
    """Observed stance, rolling candidate and uncertain contact near a landing.

    A possible load in a transition cell is an upper bound in the diagnostic
    fit only. In particular it does not define which points to test as high.
    """
    cap = t.contact.astype(float) * DEFAULT.load_cap
    feet = landmarks(t)
    rolling = np.zeros(len(cap), bool)
    for e in intervals(t):
        side, _ = roll(t, feet, e, DEFAULT)
        _, strict, _, _ = timing(feet, e, side, float(t.f["dt"]))
        rolling[e.a : e.b] = strict != 0
    near = (t.low <= 0.010) & (t.low >= -0.020)
    for a, b in ranges(~t.contact, cut_edges=t.cuts):
        if not a or b == len(t.contact) or t.cuts[a] or t.cuts[b]:
            continue
        # Only contiguous support extended from either anchor. An isolated
        # dip in mid-air has no capacity, even when close to the ground.
        low = near[a:b]
        tail = np.logical_and.accumulate(low)
        head = np.logical_and.accumulate(low[::-1])[::-1]
        cap[a:b] = np.where(tail | head, 2.0, 0.0)
    cap[rolling & near] = DEFAULT.load_cap
    return cap, rolling


@dataclass(frozen=True)
class Air:
    a: int
    b: int
    high: int
    interior: int
    free: int
    vertical: np.ndarray
    horizontal: np.ndarray
    sustained: np.ndarray
    inner: np.ndarray
    peak: np.ndarray
    alternating: np.ndarray
    unloaded: np.ndarray
    load: np.ndarray
    lift: np.ndarray
    corner: np.ndarray
    reversal: np.ndarray

    @property
    def clear(self):
        return ~(self.load | self.lift | self.corner | self.reversal)


def flight(a, b, q, height, cap):
    """Unsmoothed, signed force checks. A missing subset supplies no vote.

    Each model evaluates the same samples. Report peak and consecutive
    opposite residuals in addition to the average over the airborne phase.
    """
    if (
        not 0 < a < b < len(height)
        or q.ndim != 3
        or q.shape[1:] != (b - a, 3)
        or not np.isfinite(q).all()
    ):
        raise ValueError("incomplete flight record")
    h = height[a:b]
    if not np.isfinite(h).all():
        raise ValueError("missing floor")
    high = h > 0.010
    inner = high & np.r_[False, high[:-1]] & np.r_[high[1:], False]
    unassigned = cap[a:b] == 0
    if np.any(high & ~unassigned):
        raise ValueError("a high sample cannot provide support")
    zero = np.zeros(len(q))
    no = np.zeros(len(q), bool)
    missing = np.full(len(q), np.nan)
    if high.any():
        u = q[:, high]
        z = u[:, :, 2]
        horizontal = norm(u[:, :, :2].mean(1))
        sustained = norm(u[:, :, :2]).min(1)
        vertical = z.mean(1)
        peak = norm(u).max(1)
        load = (vertical > 0.62) | (np.abs(z).max(1) > 0.80)
        # Persistent horizontal bias cannot be judged on the cycle average.
        lift = (sustained > 0.15) & (horizontal > 0.18)
        middle = high.copy()
        middle[[0, -1]] = False
        if middle.any():
            load |= q[:, middle, 2].mean(1) > 0.60
        pairs = high[1:] & high[:-1]
        alternating = zero.copy()
        if pairs.any():
            x = q[:, 1:][:, pairs]
            y = q[:, :-1][:, pairs]
            parallel = np.sum(x * y, axis=2)
            reverse = parallel < -0.5 * norm(x) * norm(y)
            alternating = np.where(reverse, np.minimum(norm(x), norm(y)), 0.0).max(1)
        reversal = alternating > 0.24
    else:
        vertical = horizontal = sustained = peak = alternating = missing
        load = lift = reversal = no
    if inner.any():
        v = q[:, inner]
        high_peak = norm(v).max(1)
        corner = (high_peak > 0.50) | (norm(v[:, :, :2].mean(1)) > 0.20)
    else:
        high_peak = missing
        corner = no
    unloaded = norm(q[:, unassigned]).max(1) if unassigned.any() else missing
    return Air(
        a,
        b,
        int(high.sum()),
        int(inner.sum()),
        int(unassigned.sum()),
        vertical,
        horizontal,
        sustained,
        high_peak,
        peak,
        alternating,
        unloaded,
        load,
        lift,
        corner,
        reversal,
    )
