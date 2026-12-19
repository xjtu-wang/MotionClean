"""Diagnostic for cumulative height drift over several footfalls.

Compare same-side heights against net displacement. Straight, slow changes
can come from a tilted surface, the capture frame or changing foot posture.
This study intentionally does not change any retained interval.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product
from types import SimpleNamespace

import numpy as np

from .core import ranges
from .gait_anchor import pose
from .gait_controls import sequence
from .gait_incline import score
from .gait_rigid import axes
from .gait_truncation import evaluate
from .lafan_report import grouped
from .run_gait_report import long_mask
from .scene_controls import _motion

ARMS = ("toe", "sole8", "sole14", "sole14_wide", "both14")
FIELDS = ("kind", "hz", "speed", "phase", "grade_per_mille_or_toe_mm", "repeat", "noise_um")


def coherent(xy, z, *, min_rise=0.004, residual=0.0015):
    """Fit a common slope with an independent intercept for each foot."""
    if not np.isfinite(xy).all() or not np.isfinite(z).all():
        return False
    path = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
    span = np.linalg.norm(xy[-1] - xy[0])
    if span < 1.5 or span < 0.86 * path:
        return False
    u = (xy - xy[0]) @ (xy[-1] - xy[0]) / span
    if np.any(np.diff(u) <= 0):
        return False
    direction = np.sign(z[-2:].sum() - z[:2].sum())
    x = u.copy()
    y = z.copy()
    for j in (0, 1):
        step = direction * z[j::2]
        if step[-1] - step[0] < min_rise or np.min(np.diff(step)) < -1e-8:
            return False
        x[j::2] -= x[j::2].mean()
        y[j::2] -= y[j::2].mean()
    slope = (x @ y) / (x @ x)
    return abs(y - x * slope).max() <= residual


def signals(t):
    dt = t.f["dt"]
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(t.f["plane"])
    n = len(valid)
    flags = {k: np.zeros(n, bool) for k in ARMS}
    mono = valid & ((t.side == 1) | (t.side == 2))
    cuts = t.cuts | np.r_[False, np.diff(t.side) != 0]
    points = []
    for a, b in ranges(mono, cut_edges=cuts):
        side = int(t.side[a]) - 1
        speed = t.speed[a:b, side]
        loc = np.flatnonzero(speed <= 0.25) + a
        if len(loc) < 2:
            continue
        toe = t.z[loc, side]
        lower = np.minimum(toe, t.z[loc, side + 2])
        plane = t.f["plane"][loc]
        points.append(
            (
                a,
                b,
                side,
                np.median(t.com[loc, :2], axis=0),
                float(np.median(toe + plane)),
                float(np.median(lower + plane)),
                float(np.median(t.z[loc, side + 2] + plane)),
            )
        )
    windows = defaultdict(int)
    for count in (8, 14):
        for i in range(len(points) - count + 1):
            part = points[i : i + count]
            a, b = part[0][0], part[-1][1]
            if not valid[a:b].all() or t.cuts[a + 1 : b].any():
                continue
            if any(
                left[2] == right[2] or (right[0] - left[1]) * dt > 0.45
                for left, right in zip(part, part[1:])
            ):
                continue
            windows[count] += 1
            x = np.array([p[3] for p in part])
            sole = np.array([p[5] for p in part])
            if count == 8:
                if coherent(x, sole, min_rise=0.005):
                    flags["sole8"][a:b] = True
            else:
                front = np.array([p[4] for p in part])
                rear = np.array([p[6] for p in part])
                if coherent(x, front):
                    flags["toe"][a:b] = True
                    if coherent(x, rear) and (front[-2] - front[0]) * (rear[-2] - rear[0]) > 0:
                        flags["both14"][a:b] = True
                if coherent(x, sole):
                    flags["sole14"][a:b] = True
                if coherent(x, sole, residual=0.003):
                    flags["sole14_wide"][a:b] = True
    return flags, len(points), windows


def collect(t, y):
    flags, stops, count = signals(t)
    lng = long_mask(y, t.cuts, t.f["dt"])
    return [
        dict(
            arm=k,
            cases=1,
            frames=len(y),
            kept=int(y.sum()),
            long_frames=int(lng.sum()),
            stops=stops,
            windows8=count[8],
            windows14=count[14],
            marked=int(flag.sum()),
            overlaps=int((y & flag).sum()),
            long_hits=int((lng & flag).sum()),
            any_hit=int((y & flag).any()),
            long_case=int(lng.any()),
            long_alert=int((lng & flag).any()),
        )
        for k, flag in flags.items()
    ]


def trials():
    for speed, phase, rep in product((1.15, 2.15), (0.0, 0.57), (1, 2)):
        for hz in (30, 60):
            yield ("flat", hz, speed, phase, 0.0, rep, 0)
            for sign, u in product((-1.0, 1.0), (1.0, 2.5, 5.0, 10.0, 20.0, 50.0, 100.0)):
                yield ("grade", hz, speed, phase, u * sign, rep, 0)
                if u <= 5:
                    yield ("grade", hz, speed, phase, u * sign, rep, 1000)
                    yield ("drift", hz, speed, phase, u * sign, rep, 0)
            for rise in (5.0, 10.0, 20.0):
                yield ("toe", hz, speed, phase, rise, rep, 0)


def measure(spec):
    kind, hz, speed, phase, u, rep, noise = spec
    slope = u / 1000 if kind == "grade" else 0.0
    c = sequence(
        "ramp",
        0.4 * speed * slope,
        fps=hz,
        speed=speed,
        stride=12,
        airtime=4,
        steep=True,
        clearance=0.14,
        com_height=0.795,
        phase=phase,
        repeats=rep,
        running_slope=True,
        toe_progress_mm=u if kind == "toe" else 0.0,
    )
    m = c.motion
    for points in (c.toe, c.heel):
        error = points[:, :, 1] - slope * (points[:, :, 0] + 0.09)
        if error.min() < -2e-8:
            raise ArithmeticError("foot penetrated the known slope")
        idx = np.flatnonzero(c.phase < 1e-7)
        if points is c.heel or kind != "toe":
            np.testing.assert_allclose(error[idx, c.step[idx] % 2], 0, atol=2e-8)
    if kind == "drift" or noise:
        raw = m.raw.copy()
        if kind == "drift":
            raw[:, 2] += speed * u * 0.001 * m.dt * np.arange(len(raw))
        if noise:
            raw[:, 2] += (
                np.random.default_rng(7140 + hz + round(phase * 100) + rep).uniform(-1, 1, len(raw))
                * noise
                * 1e-6
            )
        m = _motion(m, m.nodes, raw, hz)
    t, d = score(m)
    s = SimpleNamespace(masks={"base": d.masks["original"]})
    evaluate(t, s, d, axes(m), d.scores["tracks"], pose(m))
    row = dict(zip(FIELDS, spec, strict=True))
    return dict(cases=[dict(**row, **r) for r in collect(t, d.masks["incomplete"])])


def summarize(rows):
    order = list(trials())
    if len(rows) != len(order) * len(ARMS):
        raise ValueError("missing slope cases")
    for i, r in enumerate(rows):
        k, j = divmod(i, len(ARMS))
        if r["arm"] != ARMS[j] or tuple(r[f] for f in FIELDS) != order[k]:
            raise ValueError("incorrect trial")
    return dict(
        cases=rows,
        summary=grouped(rows, ("kind", "grade_per_mille_or_toe_mm", "noise_um", "arm"), skip=FIELDS),
    )


def run(job):
    from .gait_replay import reconstruct

    archive, _, folder, row = job
    info = row["info"][0]
    t, _, d, _, _ = reconstruct((archive, folder, "raw", row, "end"))
    y = d.masks["incomplete"]
    return dict(by_take=[dict(take=info["take"], family=info["family"], **r) for r in collect(t, y)])


def raw_summary(pack):
    rows = pack["by_take"]
    if len(rows) != len(ARMS) * 21:
        raise ValueError("missing raw recording")
    return dict(by_take=rows, summary=grouped(rows, ("family", "arm"), skip=("take", "family", "arm")))
