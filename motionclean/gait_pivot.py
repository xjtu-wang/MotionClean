"""Paired ground truth for moving ankle pitch and the same lateral edge.

Ground truth comes only from the four physical corners in the generator.
All observed-geometry arms run without the foot width or motion labels.
"""

from __future__ import annotations

import numpy as np

from .gait_levels import fresh
from .gait_resolution import Closures, combined
from .gait_rim import apply, axes
from .gait_sole import corners, run_roll
from .gait_tilt import pairs, review, stable
from .gait_transition import decide, without_anchors
from .lafan_report import grouped
from .run_gait_report import long_mask

ARMS = (
    "original",
    "anchor16",
    "anchored",
    "rim_guard",
    "roll10",
    "relative",
    "uncalibrated",
    "collapsed",
    "wider28",
    "wider32",
    "moving",
    "moving_strict",
)
FIELDS = ("hz", "seed", "kind")


def one_per_contact(t, stops):
    """For separated observations of the same foot, choose one exemplar.

    Two slow visits can describe a single stance with a raised toe in
    between. A short gap without a height, quality or recording break
    may supply a second comparison only. Keep the original votes too.
    """
    valid = t.f["valid"] & (t.f["quality"] == 0)
    out = []
    for v in stops:
        if out:
            p = out[-1]
            if (
                p.foot == v.foot
                and 0 <= (v.a - p.b) * t.f["dt"] <= 0.125
                and (v.b - p.a) * t.f["dt"] <= 0.45
                and abs(v.ankle - p.ankle) < 0.012
                and not t.cuts[p.a + 1 : v.b].any()
                and valid[p.a : v.b].all()
                and np.max(t.speed[p.a : v.b, p.foot]) <= 0.48
            ):
                if v.b - v.a > p.b - p.a:
                    out[-1] = v
                continue
        out.append(v)
    return out


def compare(t, s, d, obs):
    narrow = stable(t, obs)
    options = {
        "collapsed": one_per_contact(t, narrow),
        "wider28": stable(t, obs, speed_limit=0.28),
        "wider32": stable(t, obs, speed_limit=0.32),
    }
    use = Closures(s.masks["base"], t.cuts)
    n = len(t.keep)
    extra = {}
    for key, x in options.items():
        mask = np.zeros(n, bool)
        for a, b, step, rebound in pairs(t, obs, x):
            if max(step, rebound) >= 10:
                mask[a:b] = True
        extra[key] = mask
    both = combined(extra, n)
    for key, marks in (*extra.items(), ("moving", both), ("moving_strict", both)):
        parent = "uncalibrated" if key == "moving_strict" else "relative"
        pre, late = d.diagnostic[parent]
        guard = dict(pre, moving_roll=marks)
        raw = use(combined(guard, n), combined(late, n))
        no = without_anchors(t, raw)
        d.masks[key] = raw & ~no
        if (d.masks[key] & ~d.masks[parent]).any():
            raise AssertionError("adding a height veto granted new access")
        d.diagnostic[key] = (dict(guard, unanchored=guard["unanchored"] | no), dict(late))
    return d


def parameters(seed):
    if not seed:
        return dict(
            half=0.0569371,
            degrees=20.7170788,
            count=1,
            phase=0.3462624,
            speed=0.9004236,
            stride=11,
            airtime=4,
            clearance=0.106,
            pivot=(0.0043941, 0.065116, 2.878164, -0.8019992),
        ), 0.0396484
    rng = np.random.default_rng(91131 + seed)
    width = rng.uniform(0.047, 0.067)
    angle = rng.uniform(18.0, 31.0)
    rise = max(0.0201, width * np.sin(np.deg2rad(angle))) + rng.uniform(0, 0.008)
    return dict(
        half=width,
        degrees=angle,
        count=int(rng.integers(1, 5)),
        phase=rng.uniform(0.03, 0.96),
        speed=rng.uniform(0.90, 1.02),
        stride=int(rng.integers(11, 13)),
        airtime=4,
        clearance=rng.uniform(0.098, 0.109),
        pivot=(
            rng.uniform(0.003, 0.006),
            rng.uniform(0.025, 0.072),
            rng.uniform(1.2, 3.0),
            rng.uniform(-np.pi, np.pi),
        ),
    ), rise


def trials():
    for hz in (30, 60, 120):
        for seed in range(32):
            for kind in ("up", "down", "flat_out", "flat_in", "flat"):
                yield hz, seed, kind


def create(spec):
    hz, seed, kind = spec
    args, height = parameters(seed)
    rise = {"up": height, "down": -height, "flat_out": 0.0, "flat_in": 0.0, "flat": 0.0}[kind]
    if kind == "flat":
        args["degrees"] = 0.0
    c = run_roll(fps=hz, first=5, outside=kind in ("up", "flat_out"), rise=rise, **args)
    points = corners(c.motion, args["half"])
    dist = args["speed"] * args["stride"] / 30
    y = points[..., 1]
    ref = rise * ((y >= 4.5 * dist) & (y < (4.5 + args["count"]) * dist))
    if (points[..., 2] < ref - 2e-9).any():
        raise AssertionError("control intersects a higher surface")
    # A sample straddling a wall needs clearance over the higher side.
    for border in (4.5 * dist, (4.5 + args["count"]) * dist):
        between = (y.min(-1) < border) & (y.max(-1) >= border)
        if (points[..., 2].min(-1)[between] < max(rise, 0.0) - 2e-9).any():
            raise AssertionError("swing through vertical riser")
    return c, args["count"], rise


def measure(spec):
    c, count, rise = create(spec)
    hz, seed, kind = spec
    t, s, d = fresh(c.motion)
    obs = axes(c.motion)
    decide(t, s, d, obs.offset)
    apply(t, s, d, obs)
    review(t, s, d, obs)
    compare(t, s, d, obs)
    mask = (c.phase > 1e-6) & (c.phase < 1 - 1e-6) & np.isin(c.step, [4, 4 + count])
    support = c.phase < 1e-6
    wrong = support & (abs(t.f["plane"] - c.level) > 0.02 + 1e-9)
    base = d.masks["relative"]
    old = long_mask(base, t.cuts, c.motion.dt)
    out = []
    for arm in ARMS:
        y = d.masks[arm]
        full = long_mask(y, t.cuts, c.motion.dt)
        out.append(
            dict(
                hz=hz,
                seed=seed,
                kind=kind,
                rise_um=round(rise * 1e6),
                arm=arm,
                cases=1,
                kept=int(y.sum()),
                long=int(full.sum()),
                move=int(mask.sum()),
                moving_kept=int(y[mask].sum()),
                moving_long=int(full[mask].sum()),
                entire=int(full[mask].all()),
                wrong_kept=int(y[wrong].sum()),
                wrong_long=int(full[wrong].sum()),
                gain=int((y & ~base).sum()),
                loss=int((base & ~y).sum()),
                added_long=int((full & ~old).sum()),
                lost_long=int((old & ~full).sum()),
            )
        )
    return dict(cases=out)


def summarize(rows):
    if len(rows) != len(ARMS) * len(list(trials())):
        raise ValueError("missing roll controls")
    for n, spec in enumerate(trials()):
        for r, k in zip(rows[n * len(ARMS) : (n + 1) * len(ARMS)], ARMS, strict=True):
            if tuple(r[x] for x in FIELDS) != spec or r["arm"] != k:
                raise ValueError("misaligned roll controls")
    return dict(cases=rows, summary=grouped(rows, ("hz", "kind", "arm"), skip=("seed", "rise_um")))
