"""Reference-independent changes of foot roll at successive landings.

Absolute roll is unidentifiable when every apparent standing pose is tilted.
Use changes in relative roll between two visits of the same foot. A sudden
change can also be genuine flat-ground banking. Only propose review.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .core import ranges
from .gait_levels import Landing, fresh, visits
from .gait_resolution import Closures, combined
from .gait_rim import apply, axes
from .gait_sole import calibrated, corners, run_roll
from .gait_transition import decide, without_anchors
from .lafan_report import grouped
from .run_gait_report import long_mask


def roll_delta(p, q):
    """Signed roll between gravity directions in one ankle coordinate frame."""
    first, toe1 = p
    last, toe2 = q
    across = np.cross(first + last, toe1 + toe2)
    length = np.linalg.norm(across)
    if not np.isfinite(length) or length < 1e-6:
        return np.nan
    sine = np.dot(first - last, across) / (2 * length)
    return np.rad2deg(2 * np.arcsin(np.clip(sine, -1, 1)))


def stable(t, obs, *, speed_limit=0.18):
    """One representative per continuous slow interval on one surface.

    A foot can start to roll before the toe starts moving. Narrow the
    visit for this orientation check alone, keeping the parent guards.
    """
    dt = t.f["dt"]
    width = max(2, int(np.ceil((0.065 - 1e-8) / dt)))
    valid = t.f["valid"] & (t.f["quality"] == 0)
    output = []
    for side in (0, 1):
        toe = t.z[:, side] + t.f["plane"]
        z = toe + obs.offset[:, side]
        speed = t.speed[:, side]
        use = valid & np.isfinite(z) & np.isfinite(toe) & (speed <= speed_limit)
        for a, b in ranges(use, cut_edges=t.cuts):
            if b - a < width:
                continue

            def flat(start, end):
                return np.ptp(toe[start:end]) <= 0.008 and np.ptp(z[start:end]) <= 0.010

            if flat(a, b):
                left, right = a, b
            else:
                left = min(
                    (j for j in range(a, b - width + 1) if flat(j, j + width)),
                    key=lambda j: (speed[j : j + width].max(), j),
                    default=None,
                )
                if left is None:
                    continue
                right = left + width
                while left > a and flat(left - 1, right):
                    left -= 1
                while right < b and flat(left, right + 1):
                    right += 1
            output.append(
                Landing(
                    left,
                    right,
                    side,
                    float(np.median(toe[left:right])),
                    float(np.median(z[left:right])),
                    np.nan,
                    True,
                )
            )
    return sorted(output, key=lambda v: (v.a, v.b, v.foot))


def pairs(t, obs, landings=None):
    """Each row is a trip from one foot's stable visit to the other foot's.

    Two witnesses can be on consecutive legs or an excursion and return of
    one foot. The point order within each valid span is fixed before scoring.
    """
    dt = t.f["dt"]
    pad = max(1, round(0.065 / dt))
    valid = t.f["valid"] & (t.f["quality"] == 0)
    p = visits(t, obs.offset) if landings is None else landings
    samples = []
    for step in p:
        ix = slice(step.a, step.b)
        up = np.median(obs.up[ix, step.foot], axis=0)
        tip = np.median(obs.toe[ix, step.foot], axis=0)
        samples.append((up / max(np.linalg.norm(up), 1e-9), tip))
    edges = np.zeros(len(p), bool)
    delta = np.full(len(p), np.nan)
    for j in range(1, len(p)):
        a, b = p[j - 1], p[j]
        edges[j] = (
            a.foot != b.foot
            and 0 <= dt * (b.a - a.b) <= 0.65
            and not t.cuts[a.a + 1 : b.b].any()
            and valid[a.a : b.b].all()
        )
        if edges[j - 1] and edges[j]:
            delta[j] = roll_delta(samples[j - 2], samples[j])
    returned = np.full(len(p), np.nan)
    for j in range(2, len(p) - 2):
        x, y = delta[j], delta[j + 2]
        if x * y < 0 and abs(x + y) <= 5:
            returned[j] = min(abs(x), abs(y))
    results = []
    for j in np.flatnonzero(edges):
        a, b = p[j - 1], p[j]
        score = 0.0
        if j + 1 < len(p):
            score = (
                float(np.fmin(abs(delta[j]), abs(delta[j + 1])))
                if np.isfinite(delta[j : j + 2]).all()
                else 0.0
            )
        rebound = float(np.nanmax([0.0, returned[j - 1], returned[j]]))
        results.append((max(a.b - pad, a.a), min(b.a + pad, b.b), score, rebound))
    return results


def review(t, s, d, obs):
    """Hold all other decisions fixed, including original low-step evidence."""
    source = visits(t, obs.offset)
    narrow = stable(t, obs)
    witness = pairs(t, obs, source)
    focus = pairs(t, obs, narrow)
    use = Closures(s.masks["base"], t.cuts)
    n = len(t.keep)
    for key, angle, mode, parent in (
        ("both", 10, "next", "rim_guard"),
        ("return_only", 10, "return", "rim_guard"),
        ("roll8", 8, "either", "rim_guard"),
        ("roll10", 10, "either", "rim_guard"),
        ("roll12", 12, "either", "rim_guard"),
        ("roll15", 15, "either", "rim_guard"),
        ("roll_strict", 10, "either", "rim_strict"),
        ("roll_height", 10, "either", "rim16"),
        ("local", 10, "either", "rim_guard"),
        ("relative", 10, "either", "roll10"),
        ("relative12", 12, "either", "roll12"),
        ("relative8", 8, "either", "roll8"),
        ("uncalibrated", 10, "either", "roll_strict"),
    ):
        marks = np.zeros(n, bool)
        for a, b, step, bounce in (
            focus if key.startswith("relative") or key in ("uncalibrated", "local") else witness
        ):
            if (mode != "return" and step >= angle) or (mode != "next" and bounce >= angle):
                marks[a:b] = True
        primary, secondary = d.diagnostic[parent]
        pre = dict(primary, **{("stable_roll" if "roll_change" in primary else "roll_change"): marks})
        y = use(combined(pre, n), combined(secondary, n))
        no = without_anchors(t, y)
        d.masks[key] = y & ~no
        d.diagnostic[key] = (dict(pre, unanchored=pre["unanchored"] | no), dict(secondary))
        if (d.masks[key] & ~d.masks[parent]).any():
            raise AssertionError("relative roll granted new access")
    d.scores["roll_pairs"] = witness
    d.scores["stable_pairs"] = focus
    d.scores["counts"] = (len(source), len(narrow), len(witness), len(focus))
    return d


def trials():
    for hz, w, angle, count, phase, outside in product(
        (30, 60, 120), (47, 59, 66), (17, 23, 29), (1, 3), (0.0, 0.36), (False, True)
    ):
        for extra in (-1, 0, 4):
            yield (hz, w, angle, count, phase, outside, extra)


def fixed(spec):
    hz, w, angle, count, phase, outside, extra = spec
    height = (
        0.0 if extra < 0 else (1 if outside else -1) * (w * np.sin(np.deg2rad(angle)) + extra) * 0.001
    )
    c = run_roll(
        fps=hz,
        half=w / 1000,
        degrees=angle,
        count=count,
        phase=phase,
        rise=height,
        first=5,
        outside=outside,
        speed=1.0,
    )
    xyz = corners(c.motion, w / 1000)
    y = xyz[..., 1]
    reference = height * ((y >= 1.8) & (y < (4.5 + count) * 0.4))
    if (xyz[..., 2] < reference - 2e-9).any():
        raise AssertionError("a corner intersects the fixed surface")
    return c, height


ARMS = (
    "original",
    "landing",
    "anchor16",
    "anchored",
    "anchor1",
    "rim16",
    "rim12",
    "rim_guard",
    "rim_strict",
    "both",
    "return_only",
    "roll8",
    "roll10",
    "roll12",
    "roll15",
    "roll_strict",
    "roll_height",
    "local",
    "relative",
    "relative12",
    "relative8",
    "uncalibrated",
    "known",
    "known_change",
    "width45",
    "width55",
    "width65",
)


METHODS = ARMS[: ARMS.index("known")]


def measure(spec):
    hz, w, angle, count, phase, outside, extra = spec
    c, h = fixed(spec)
    t, s, d = fresh(c.motion)
    obs = axes(c.motion)
    decide(t, s, d, obs.offset)
    apply(t, s, d, obs)
    review(t, s, d, obs)
    n = len(t.keep)
    close = Closures(s.masks["base"], t.cuts)
    # These four ablations alone receive calibrated axes. Only the
    # first also compares the corner to the earlier toe-based plane.
    pre, late = d.diagnostic["rim_guard"]
    for name, half in (
        ("known", w),
        ("known_change", w),
        ("width45", 45),
        ("width55", 55),
        ("width65", 65),
    ):
        change, wrong = calibrated(t, c.motion, half / 1000)
        guarded = combined(pre, n) | change
        if name == "known":
            guarded |= wrong
        y = close(guarded, combined(late, n))
        d.masks[name] = y & ~without_anchors(t, y)
    air = (c.phase > 1e-6) & (c.phase < 1 - 1e-6)
    core = air & np.isin(c.step, [4, 4 + count])
    support = c.phase < 1e-6
    middle = support & (c.step >= 5) & (c.step < 5 + count)
    wrong = support & (abs(t.f["plane"] - c.level) > 0.020 + 1e-9)
    ref = d.masks["anchor16"]
    base = long_mask(ref, t.cuts, c.motion.dt)
    out = []
    for key in ARMS:
        y = d.masks[key]
        large = long_mask(y, t.cuts, c.motion.dt)
        crossed = sum(
            int(y[a - 3 : b + 3].all() and not t.cuts[a - 2 : b + 3].any()) for a, b in ranges(core)
        )
        out.append(
            dict(
                hz=hz,
                width=w,
                angle=angle,
                count=count,
                phase=phase,
                outside=int(outside),
                extra=extra,
                kind=("flat" if not h else "up" if h > 0 else "down"),
                stratum=("flat" if not h else "small" if abs(h) < 0.02 else "step"),
                rise_mm=round(h * 1000, 6),
                arm=key,
                cases=1,
                kept=int(y.sum()),
                long=int(large.sum()),
                loss=int((ref & ~y).sum()),
                lost_long=int((base & ~large).sum()),
                added_long=int((large & ~base).sum()),
                move=int(core.sum()),
                moving_kept=int((core & y).sum()),
                moving_long=int((core & large).sum()),
                support=int(middle.sum()),
                support_long=int((middle & large).sum()),
                wrong_long=int((large & wrong).sum()),
                wrong_kept=int((y & wrong).sum()),
                both_crossings=int(crossed == 2),
                bridges=crossed,
                full=int(large[core].all()),
                same_long=int(
                    all(
                        large[a - 3 : b + 3].all() and not t.cuts[a - 2 : b + 3].any()
                        for a, b in ranges(core)
                    )
                ),
            )
        )
    return dict(cases=out)


def summarize(rows):
    fields = ("hz", "width", "angle", "count", "phase", "outside", "extra")
    if len(rows) != len(list(trials())) * len(ARMS):
        raise ValueError("incomplete physical pairs")
    for i, spec in enumerate(trials()):
        for row, k in zip(rows[i * len(ARMS) : (i + 1) * len(ARMS)], ARMS, strict=True):
            if tuple(row[x] for x in fields) != spec or row["arm"] != k:
                raise ValueError("mismatched axes or condition")
    skip = fields + ("rise_mm", "kind", "stratum")
    return dict(
        cases=rows,
        summary=grouped(rows, ("hz", "kind", "stratum", "arm"), skip=skip),
        by_angle=grouped(rows, ("hz", "kind", "angle", "arm"), skip=skip),
    )
