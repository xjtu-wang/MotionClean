"""Offline whole-gap sensitivity to small errors in locomotion references.

All decisions are on native, unmodified samples. These candidates never
override quality, terrain, prop policy, slope or measured foot motion
contradictions. Each newly connected gap needs both of its previous
flanks. Nothing in this file is imported by the production cleaner.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .dynamics import G
from .gait_resolution import Closures, combined
from .wrench_report import split

# All other initial flags are retained by default. Unknown flags fail closed.
DYNAMIC = frozenset(
    """low_load pair spin bias phase coherent constant cone impulse triplet alternating
    proximity tensile common echo flat free_motion unsupported_force low_clearance""".split()
)
LOCAL = frozenset(("risk", "single", "weight", "unassigned", "fit"))
ANCHOR = "incomplete"


@dataclass(frozen=True)
class Budget:
    """Independent COM lower-bound (mm), near-surface band (mm), force (mg) and duration."""

    position: float
    foot: float
    peak: float
    duration: float = 0.0

    def __post_init__(self):
        numbers = self.position, self.foot, self.peak, self.duration
        if not np.isfinite(numbers).all() or min(numbers) < 0:
            raise ValueError("budgets must be finite and nonnegative")

    @property
    def name(self):
        return f"p{self.position:g}_h{self.foot:g}_f{self.peak:g}_t{self.duration:g}"


def grid():
    for args in product(
        (1, 2, 3, 5, 8, 12), (3, 5, 8, 10, 15), (0.14, 0.28, 0.45, 0.65, 0.85, 1.2), (0, 50, 100)
    ):
        yield Budget(*args)


def contiguous(cuts, valid):
    """Integer component id per sample. Invalid poses split both adjacent cells."""
    return np.cumsum(cuts | ~valid | np.r_[True, ~valid[:-1]])


def cone_distance(q, cap, mu=0.60):
    """Euclidean distance in units of body weight to a truncated circular cone."""
    if not np.isfinite(mu) or mu < 0 or not (np.isfinite(cap) & (cap >= 0)).all():
        raise ValueError("nonnegative loads and friction required")
    z = q[..., 2]
    r = np.hypot(q[..., 0], q[..., 1])
    normal = np.clip(np.where(r <= mu * z, z, (mu * r + z) / (1 + mu**2)), 0, cap)
    return np.hypot(z - normal, np.maximum(0, r - mu * normal))


def complete_contact(mask, contact, cuts):
    """Require at least one observed support point per connected component."""
    a, b = split(mask, cuts)
    count = np.r_[0, contact.cumsum()]
    valid = count[b] > count[a]
    return intervals(len(mask), a[valid], b[valid])


def intervals(n, a, b):
    marks = np.zeros(n + 1, dtype=int)
    np.add.at(marks, a, 1)
    np.add.at(marks, b, -1)
    return marks[:-1].cumsum() > 0


def exposure(x, ids, width):
    """Worst sum on any interval of up to width samples containing each point.

    Each value is nonnegative. Both time directions are equivalent, including
    beside a cut. Invalid samples neither contribute nor bridge two windows.
    """
    if width < 1 or len(ids) != len(x) or not np.all(np.isfinite(x) & (x >= 0)):
        raise ValueError("expected a nonnegative dose and positive width")
    end = np.arange(len(x)) + 1
    first = np.maximum.accumulate(np.where(np.r_[True, ids[1:] != ids[:-1]], end - 1, 0))
    prefix = np.r_[0.0, np.cumsum(x)]
    total = prefix[end] - prefix[np.maximum(first, end - width)]
    result = total.copy()
    for shift in range(1, min(width, len(x))):
        result[:-shift] = np.maximum(
            result[:-shift], np.where(ids[shift:] == ids[:-shift], total[shift:], 0)
        )
    return result


def persist(mask, cuts, minimum):
    a, b = split(mask, cuts)
    enough = b - a >= minimum
    return intervals(len(mask), a[enough], b[enough])


@dataclass
class Field:
    centre_mm: np.ndarray
    residual: np.ndarray
    excess: np.ndarray
    elevated: np.ndarray
    cap: np.ndarray
    q: np.ndarray
    ids: np.ndarray


def measures(t, foot, *, support="adjacent", extra_near=None):
    """Bound the position change needed to remove a local force conflict.

    For samples with separation s*dt, the second difference is a triangular
    average of acceleration. If all samples admit a displacement of norm
    at most epsilon, its change has norm at most 4 epsilon / (s*dt)^2.
    Only triples wholly inside the same observed high phase are compared
    with gravity alone. Other triples use necessary ground-force conditions.
    Local admission uses the observed track, not a per-frame model search.
    """
    if support not in ("adjacent", "sample", "observed"):
        raise ValueError("invalid timing")
    n = len(t.keep)
    dt = float(t.f["dt"])
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(foot) or foot < 0:
        raise ValueError("invalid sampling or height")
    z = t.low
    plane = t.f["plane"]
    valid = (
        t.f["valid"]
        & (t.f["quality"] == 0)
        & np.isfinite(t.com).all(axis=1)
        & np.isfinite(t.z).all(1)
        & np.isfinite(z)
        & np.isfinite(plane)
    )
    cuts = t.cuts | np.r_[True, np.abs(np.diff(plane)) > 1e-9]
    ids = contiguous(cuts, valid)
    # A nearby sole is an uncertain load opportunity only in this counterfactual.
    near = valid & (z <= foot * 0.001 + 1e-9) & (z >= -0.020 - 1e-9)
    if extra_near is not None:
        near |= valid & extra_near
    if support == "observed":
        near &= t.contact
    elevated = valid & ~near
    cap = 4.0 * near
    if support == "adjacent":
        share = ids[1:] == ids[:-1]
        cap = np.minimum(
            4.0, cap + 2.0 * np.r_[share & near[1:], False] + 2.0 * np.r_[False, share & near[:-1]]
        )
    q = np.full((n, 3), np.nan)
    residual = np.full(n, np.inf)
    lower = residual.copy()
    intact = np.r_[0, near.cumsum()]
    # Wider intervals use the original COM once, including at higher sampling rates.
    for s in range(1, min((n - 1) // 2, max(1, round(0.10 / dt))) + 1):
        a = np.flatnonzero((ids[2 * s :] == ids[: -2 * s]) & valid[: -2 * s])
        j = a + s
        b = a + 2 * s
        dv = ((t.com[b] - t.com[j]) - (t.com[j] - t.com[a])) / (G * (s * dt) ** 2) + [0, 0, 1]
        if s == 1:
            q[j] = dv
            residual[j] = cone_distance(dv, cap[j])
            lower[j] = 0.0
            error = residual[j]
        else:
            any_support = intact[b + 1] > intact[a]
            error = cone_distance(dv, 4.0 * any_support)
        lower[j] = np.maximum(lower[j], 250.0 * G * (s * dt) ** 2 * error)
    # Worst local sum above 0.14 mg, in seconds of body weight. Neither opposite
    # directions nor quiet intervals can subtract a previous contribution.
    exc = np.where(np.isfinite(residual), np.maximum(residual - 0.14, 0), 0.0)
    width = max(1, round(0.12 / dt))
    dose = exposure(exc, ids, width) * dt
    return Field(lower, residual, dose, elevated, cap, q, ids)


class Review:
    """Reopen only a whole gap in the frozen review mask, never a partial island."""

    def __init__(self, t, d):
        self.t = t
        self.dt = float(t.f["dt"])
        self.current = d.masks[ANCHOR].copy()
        self.cjh = d.masks["original"].copy()
        self.pre, self.fresh = d.diagnostic[ANCHOR]
        self.n = len(self.cjh)
        self.refit = Closures(self.cjh, t.cuts)
        self.connect = Closures(self.current, t.cuts)
        self.fixed = combined(self.pre, self.n, DYNAMIC | {"unanchored"})
        self.late = combined(self.fresh, self.n, LOCAL)
        self.unrestricted = self.refit(self.fixed, self.late)
        self.cache = {}
        if (self.current & ~self.unrestricted).any():
            raise ValueError("inconsistent protected mask")
        self.safety = (
            t.f["valid"]
            & (t.f["quality"] == 0)
            & np.isfinite(t.f["plane"])
            & np.isfinite(t.z).all(1)
            & np.isfinite(t.low)
            & np.isfinite(t.com).all(1)
        )

    def field(self, foot, support="adjacent"):
        key = (foot, support)
        if key not in self.cache:
            self.cache[key] = measures(self.t, foot, support=support)
        return self.cache[key]

    def reopen(self, blocked):
        # Existing segments survive. Blocks are exclusions for new samples only.
        # A current gap may consist of old, newly challenged frames, or may
        # have been absent from CJH. Only the latter require seen-cycle coverage.
        denied = blocked | ~self.safety | ~self.unrestricted
        return self.connect(np.zeros(self.n, bool), denied)

    def detect(self, budget, *, support="adjacent"):
        f = self.field(budget.foot, support)
        conflict = (f.centre_mm > budget.position + 1e-8) | (f.residual > budget.peak + 1e-9)
        if budget.duration:
            conflict |= f.excess > max(0, budget.peak - 0.14) * budget.duration / 1000 + 1e-9
        return conflict

    def test(self, budget, *, support="adjacent"):
        return self.reopen(self.detect(budget, support=support))


# Preserve the former checks for implausible sustained loads, opposing
# impulses, changes in direction and inconsistent vertical demand in flight.
# The unprotected curve is a negative control. Its endpoint is not a score.
LOW = frozenset(("low_load", "flat", "constant", "tensile"))
REPEATED = frozenset(("pair", "triplet", "alternating", "proximity", "echo"))
VECTOR = frozenset(("spin", "bias", "coherent", "phase"))
LAYERS = {
    "none": frozenset(),
    "hover": LOW,
    "repeat": LOW | REPEATED,
    "duration": LOW | REPEATED | {"bias", "coherent", "cone"},
    "practical": LOW | REPEATED | {"bias", "cone"},
    "direction": LOW | REPEATED | VECTOR,
    "guard": LOW | REPEATED | VECTOR | {"cone"},
    "impulse": LOW | REPEATED | VECTOR | {"cone", "impulse"},
}

MAIN = Budget(5, 10, 0.85, 50)


def envelope(review, level):
    """Apply shape evidence to proposed additions. Never erase a source label."""
    if level == "none":
        return np.zeros(review.n, bool)
    flags = LAYERS[level]
    deny = np.logical_or.reduce([review.pre[k] for k in sorted(flags)])
    if level in {"guard", "impulse", "duration", "practical"}:
        field = review.field(MAIN.foot)
        mag = np.linalg.norm(field.q, axis=-1)
        t = review.t
        high = (t.low > 0.003 + 1e-9) & ~t.contact
        # Also challenge a large pulse next to ballistic samples, even if
        # the takeoff or landing time would permit an inferred force.
        quiet = (high & (mag <= 0.14 + 1e-10)).astype(float)
        width = max(2, round(0.12 / review.dt))
        deny |= high & (mag > 0.45 + 1e-10) & (exposure(quiet, field.ids, width) > 0)
        if level in {"duration", "practical"}:
            # A brief horizontal estimate can come from the phase boundary.
            # Keep bursts persisting in the same direction, turning repeatedly
            # or maintaining similar magnitude. The vertical rule also applies
            # outside the centre of the phase, without averaging the signs.
            count = max(2, int(np.ceil(0.04999 / review.dt)))
            if level == "practical":
                count = max(3, round(0.09 / review.dt))
                high &= t.low > 0.010 + 1e-9
            cuts = np.r_[True, field.ids[1:] != field.ids[:-1]]
            elevated = (t.low > 0.003 + 1e-9) & np.isfinite(mag)
            z = field.q[:, 2]
            shear = np.hypot(*field.q[:, :2].T)
            soft = elevated & (abs(z) < 0.14) & (shear > 0.14)
            deny |= persist(soft, cuts, max(3, count))
            # Adjacent vectors can turn without cancelling in a sum.
            pair = ~cuts[1:] & soft[1:] & soft[:-1] & (np.abs(np.diff(shear)) <= 0.06)
            deny |= np.r_[False, pair] | np.r_[pair, False]
            for sign in (-1, 1):
                deny |= persist(high & (sign * z > 0.18), cuts, count)
    return deny


def variants(review):
    """Fixed research variants. Baselines are from the same source replay."""
    block = review.detect(MAIN)
    core = envelope(review, "guard")
    result = dict(original=review.cjh, incomplete=review.current)
    for level in LAYERS:
        result[level] = review.reopen(block | envelope(review, level))
    for support in ("sample", "observed"):
        result[support] = review.reopen(core | review.detect(MAIN, support=support))
    for name, b in (
        ("short", Budget(3, 8, 0.65, 50)),
        ("wide", Budget(8, 15, 1.2, 100)),
        ("no_dose", Budget(5, 10, 0.85, 0)),
        ("loose", Budget(8, 15, 1.2, 0)),
    ):
        result[name] = review.reopen(core | review.detect(b))
    for tier in ("guard", "duration", "practical"):
        result[tier + "_relaxed"] = review.reopen(
            envelope(review, tier) | review.detect(Budget(5, 10, 1.0, 70))
        )
    result["practical_short"] = review.reopen(
        envelope(review, "practical") | review.detect(Budget(3, 8, 0.65, 50))
    )
    result["practical_wide"] = review.reopen(
        envelope(review, "practical") | review.detect(Budget(8, 15, 1.2, 100))
    )
    result["ceiling"] = review.reopen(np.zeros(review.n, bool))
    return result
