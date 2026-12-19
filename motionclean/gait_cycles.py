"""Observed unilateral contacts and their recurrence, independent of gap survival.

A stride is half open from an observed contact onset to the next onset of
the same side. Its last anchor is evidence only. No decision here assumes
that the lifted foot was loaded or that the floor is necessarily level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import ranges
from .run_mechanics import DEFAULT
from .virtual_foot import foot_ids


@dataclass(frozen=True)
class Stance:
    start: int
    end: int
    side: int  # 1 left, 2 right
    height: float = np.nan
    samples: int = 0
    drift: float = np.nan

    def __post_init__(self):
        if self.start < 0 or self.end <= self.start or self.side not in (1, 2):
            raise ValueError("invalid unilateral support")


@dataclass(frozen=True)
class Stride:
    first: Stance
    middle: Stance
    last: Stance

    @property
    def start(self):
        return self.first.start

    @property
    def end(self):
        return self.last.start

    @property
    def steps(self):
        return ((self.first, self.middle), (self.middle, self.last))

    @property
    def landings(self):
        return self.first, self.middle, self.last


def observed(t):
    """Keep even short anchors. Never fuse a pair across an unobserved sample."""
    side = t.side
    cut = t.cuts | np.r_[False, side[1:] != side[:-1]]
    ids = foot_ids(t.f)
    for a, b in ranges((side == 1) | (side == 2), cut_edges=cut):
        j = int(side[a]) - 1
        p = t.f["sites"][a:b, ids[j]]
        active = (t.speed[a:b, j] <= DEFAULT.tangent) & np.isfinite(p).all(1)
        slow = p[active]
        z = drift = np.nan
        if len(slow) >= 2:
            z = float(np.median(slow[:, 2]))
            drift = float(np.linalg.norm(np.ptp(slow[:, :2], axis=0)))
        yield Stance(a, b, j + 1, z, len(slow), drift)


def gate(t, parent):
    return (
        t.schedule.gate
        & t.x["eligible"]
        & ~parent.flags["all"]
        & np.isfinite(t.z).all(1)
        & np.isfinite(t.com).all(1)
        & np.isfinite(t.low)
        & np.isfinite(t.low_min)
        & np.isfinite(t.low_max)
    )


def strides(t, permitted, anchors):
    """Require a left-right-left or right-left-right sequence.

    A third stance starts at the last sample of the checked interval.
    The decision never includes that sample. Height measurements on
    each stance are independent of the fitted plane.
    """
    dt = float(t.f["dt"])
    viable = [u for u in anchors if u.end - u.start >= 2]
    for x, y, z in zip(viable, viable[1:], viable[2:]):
        if x.side != z.side or x.side == y.side or not 0.42 <= (z.start - x.start) * dt <= 1.25:
            continue
        if max(y.start - x.end, z.start - y.end) * dt > 0.34:
            continue
        if t.contact[x.end : y.start].any() or t.contact[y.end : z.start].any():
            continue
        if t.cuts[x.start + 1 : z.start + 1].any() or not permitted[x.start : z.start + 1].all():
            continue
        yield Stride(x, y, z)


def streaks(cycles, ok):
    """Count *successive complete cycles*, not overlapping left/right triples."""
    if len(ok) != len(cycles):
        raise ValueError("cycle mask")
    group = np.zeros(len(ok), int)
    index = {c.start: i for i, c in enumerate(cycles)}
    for i, c in enumerate(cycles):
        if not ok[i] or group[i]:
            continue
        ids = [i]
        while (j := index.get(cycles[ids[-1]].end)) is not None and ok[j]:
            if j <= ids[-1]:
                raise ValueError("unordered cycles")
            ids.append(j)
        group[ids] = len(ids)
    return group


def surface(t, anchors, *, limit=0.020, reach=0.80):
    """Height breaks on successive opposite feet, plus monotone bilateral drift.

    A high or low middle step can be invisible in a same-foot difference.
    A same-height landing pair does not certify an unobserved landing.
    The brackets protect a transition and the elevated intermediate stance,
    without changing the plane or widening a contact threshold.
    """
    dt = float(t.f["dt"])
    change = np.zeros(len(t.side), bool)
    trend = change.copy()
    mismatch = change.copy()
    unstable = change.copy()
    last = None
    chain = []
    for cur in anchors:
        if cur.samples < 2 or not np.isfinite([cur.height, cur.drift]).all():
            continue
        if cur.drift > 0.055 + 1e-9:
            unstable[cur.start : cur.end] = True
        if last is not None and (
            last.side == cur.side
            or (cur.start - last.end) * dt > reach
            or t.cuts[last.end : cur.start + 1].any()
            or not np.all(t.f["valid"][last.end : cur.start + 1])
        ):
            chain = []
        if chain:
            prev = chain[-1]
            # A constant wrong plane inside a long low platform is also a risk.
            x = prev.height - np.median(t.f["plane"][prev.start : prev.end])
            y = cur.height - np.median(t.f["plane"][cur.start : cur.end])
            if x * y > 0 and min(abs(x), abs(y)) > limit + 1e-9:
                mismatch[prev.start : cur.end] = True
            if abs(prev.height - cur.height) > limit + 1e-9:
                change[prev.end - 1 : cur.start + 1] = True
            if len(chain) >= 2:
                prev2 = chain[-2]
                if change[prev2.end - 1] and change[prev.end - 1]:
                    change[prev.start : prev.end] = True
        chain.append(cur)
        if len(chain) >= 4:
            a, b, c, d = chain[-4:]
            u = c.height - a.height
            v = d.height - b.height
            if min(abs(u), abs(v)) > limit + 1e-9 and u * v > 0:
                trend[a.end - 1 : d.start + 1] = True
        last = cur
    return dict(change=change, trend=trend, unstable=unstable, mismatch=mismatch)


def impulse_ok(q, contact, mu=DEFAULT.mu, cap=DEFAULT.load_cap):
    """Necessary aggregate force bounds only. An intentionally weak control."""
    q = np.asarray(q, float)
    active = np.asarray(contact)
    if (
        q.ndim != 2
        or q.shape != (len(active), 3)
        or not len(q)
        or active.dtype != bool
        or not np.isfinite(q).all()
    ):
        raise ValueError("full finite force ledger required")
    x, y, z = q.sum(0)
    return bool(-1e-9 <= z <= cap * active.sum() + 1e-9 and np.hypot(x, y) <= mu * z + 1e-9)
