"""Cycle-wise normal load, exact support controls, and phase ambiguity.

No load estimate here is an admission rule. Evidence is conditional on
normal force alone and on the specified or inferred contact windows.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product

import numpy as np

from .dynamics import G
from .gait_change import evaluate as edge
from .gait_contrasts import retarget
from .gait_controls import sequence
from .gait_dynamics import required
from .gait_mass_controls import detect
from .gait_reach import evaluate as reach
from .gait_rigid import axes
from .gait_rigid import evaluate as rigid
from .gait_timing import (
    brackets,
    double_integral,
    necessary,
    phase_windows,
    possible,
    witness,
)
from .lafan_report import grouped
from .run_gait_report import long_mask

ARMS = ("observed", "continuous")
FIELDS = ("hz", "phase30", "delay30", "shape")
SCHEDULES = ("point", "half", "possible", "near", "unrestricted")


def trials():
    for hz, phase in product((30, 60, 120), (0.0, 0.12, 0.37, 0.5, 0.72, 0.84, 0.88, 0.94)):
        for delay in (-0.4, -0.25, -0.15, 0.0, 0.15, 0.25, 0.4):
            yield hz, phase, delay, "uniform"
        yield hz, phase, 0.0, "push_off"


def position(x, h, span, dt, push):
    """Twice-integrated known force, with a periodic height and velocity."""
    edge = span - 0.6 * h / 8 if push else span
    peak = 3.9 if push else h / span
    body = (h - peak * (span - edge)) / edge

    def path(t):
        a = np.minimum(t, edge)
        b = np.clip(t - edge, 0.0, span - edge)
        return body * a * (t - 0.5 * a) + peak * b * (t - edge - 0.5 * b) - 0.5 * t * t

    y = np.remainder(x, h)
    return (path(y) - y * path(h) / h) * G * dt**2


def motion(spec):
    hz, phase30, delay30, shape = spec
    m = hz // 30
    phase = (phase30 * m) % 1
    stride = 8 * m
    span = 4 * m
    dt = 1 / hz
    c = sequence(
        "gravity",
        fps=hz,
        stride=8,
        airtime=4,
        speed=3.1,
        phase=phase,
        steep=True,
        clearance=0.22,
        com_height=0.795,
    )
    clock = np.arange(len(c.motion.frames)) - phase
    delayed = clock - delay30 * m
    target = c.target.copy()
    target[:, 1] = 0.795 + position(delayed, stride, span, dt, shape == "push_off")
    shifted = retarget(c, target)
    # Define the true support separately from what the supplied COM
    # would require. No assertion of feasible link torques is made.
    y = np.remainder(clock, stride)
    free = (y > span + 1e-8) & (y < stride - 1e-8)
    active = np.remainder(delayed, stride) < span - 1e-8
    misplaced = free & active
    if not delay30 and misplaced.any():
        raise AssertionError("timing reference")
    return shifted, phase, stride, span, free, misplaced


def measure(spec):
    scene, p, H, S, free, misplaced = motion(spec)
    m = scene.motion
    z = scene.target[:, 1]
    q = required(np.column_stack((np.zeros((len(z), 2)), z)), m.dt)[:, 2]
    window = phase_windows(len(q) + 1, H, S, p)
    original = possible(q, window)
    bound = necessary(q, window, m.dt)
    example = witness(z[:H], m.dt, S, p, subdivisions=48)
    fitted = z[:H] + example.error
    answer = double_integral(example.knots, example.force, np.arange(H), H, m.dt)
    residual = fitted - answer
    if np.ptp(residual) > 2e-9:
        raise ArithmeticError("trajectory integration mismatch")
    extent = float(max(abs(example.error)))
    if bound > extent + 1e-8:
        raise ArithmeticError("lower bound exceeds feasible witness")
    t, s, d = detect(m)
    obs = axes(m)
    tracks = d.scores["tracks"]
    rigid(t, s, d, obs, tracks)
    reach(t, s, d, obs, tracks)
    edge(t, s, d)
    parent = d.masks["settled"]
    long = long_mask(parent, t.cuts, m.dt)
    measured = np.flatnonzero(free[1:-1]) + 1
    airpeak = max(abs(q[measured - 1]))
    scene_z = scene.heel[:, :, 1].min(1)
    fields = dict(zip(FIELDS, spec, strict=True))
    shared = dict(
        **fields,
        cases=1,
        samples=len(z),
        shift_us=round(abs(spec[2]) * 1e6 / 30),
        miss=int(misplaced.sum()),
        air=int(free.sum()),
        minimum_height_um=round(1e6 * scene_z[free].min()),
        high_miss=int((misplaced & (scene_z > 0.003 + 1e-9)).sum()),
        shifted_long=int((misplaced & long).sum()),
        observed_long=int(long.sum()),
        observed_kept=int(parent.sum()),
        peak_mg=round(1000 * airpeak),
        possible=int(original),
        necessary_nm=round(1e9 * float(bound)),
        witness_nm=round(1e9 * extent),
        peak_witness_mg=round(1000 * max(example.force)),
        reconstruction_pm=round(1e12 * np.ptp(residual)),
        exact_witness=int(extent < 1e-9),
        below_half_mm=int(extent <= 0.0005 + 1e-9),
        support_unknown=int((~np.isfinite(t.f["plane"])).sum()),
    )
    # The first column is the old peak sensitivity. The second tests only
    # whether a vertical load exists at the known times. Neither edits a mask.
    return dict(
        cases=[
            dict(**shared, arm=k, consistent=int(ok))
            for k, ok in zip(ARMS, (airpeak <= 0.14, original), strict=True)
        ]
    )


def summarize(rows):
    cases = list(trials())
    if len(rows) != len(cases) * len(ARMS):
        raise ValueError("incomplete clock controls")
    for i, spec in enumerate(cases):
        for arm, r in zip(ARMS, rows[len(ARMS) * i : len(ARMS) * (i + 1)], strict=True):
            if tuple(r[k] for k in FIELDS) != spec or arm != r["arm"]:
                raise ValueError("alignment")
    skip = (
        *FIELDS,
        "peak_mg",
        "peak_witness_mg",
        "necessary_nm",
        "witness_nm",
        "reconstruction_pm",
        "minimum_height_um",
        "shift_us",
    )
    return dict(cases=rows, summary=grouped(rows, ("hz", "shape", "delay30", "arm"), skip=skip))


def clocks(active, height, q, dt):
    """A lower bound at each tested stride. Do not join incompatible phases."""
    if q.ndim != 3 or q.shape[1] != 6 or q.shape[0] != len(active):
        raise ValueError("one group of six priors per visit")

    def branch(x, tail):
        return np.repeat(brackets(x, tail)[:, None, :, :], 6, axis=1)

    stat = np.where(active[:, None, 1:-1], np.maximum(-q, q - 4), abs(q))
    bounds = {"point": np.maximum(0, stat.max(axis=2)) * G * dt**2 / 4}
    for key, on, tail in [
        ("half", active, 0.5),
        ("possible", active, 1.0),
        ("near", active | (height <= 0.010), 1.0),
        ("unrestricted", np.ones_like(active), 1.0),
    ]:
        bounds[key] = necessary(q, branch(on, tail), dt)
    for a, b in (("half", "possible"), ("possible", "near"), ("near", "unrestricted")):
        if (bounds[a] + 1e-9 < bounds[b]).any():
            raise AssertionError("nonmonotone normal-force sets")
    return bounds


def run(job):
    from .gait_register import raw_views
    from .gait_speed import speed
    from .inventory import load_arrays
    from .run_flight import trace
    from .run_gait import plan

    archive, root, _, _ = job
    m, t, s, d, tracks, _ = raw_views(*job)
    y = d.masks["bounded_foot"]
    old = s.masks["base"]
    study = plan(m, trace(m, load_arrays(root / "bridge-r1" / "masks" / (m.take + ".npz"))))
    twice = long_mask(y, t.cuts, m.dt)
    velocity = speed(
        m.xyz[:, m.names.index("Hips"), :2], t.f["valid"] & (t.f["quality"] == 0), t.cuts, m.dt
    )
    episodes = defaultdict(list)
    for item in study.periods:
        a, b = item["start"], item["end"]
        if a < 1 or t.cuts[a : b + 1].any() or not np.isfinite(t.low[a - 1 : b + 1]).all():
            raise ValueError("changed cycle")
        episodes[b - a].append((a, b))
    rows = []
    for size, pairs in sorted(episodes.items()):
        ids = np.array([a for a, b in pairs])[:, None] + np.arange(-1, size + 1)
        position = np.moveaxis(tracks[:, ids, :], 1, 0)
        q = required(position, m.dt)[..., 2]
        bounds = clocks(t.contact[ids], t.low[ids], q, m.dt)
        for i, (a, b) in enumerate(pairs):
            high = int((velocity[a:b] >= 2).all())
            for key, value in bounds.items():
                vals = np.rint(value[i] * 1e6).astype(int)
                rows.append(
                    dict(
                        take=m.take,
                        start=a,
                        end=b,
                        arm=key,
                        fast=high,
                        source=int(old[a:b].all()),
                        accepted=int(y[a:b].all()),
                        long=int(twice[a:b].all()),
                        peak=int(round(abs(q[i, 0]).max() * 1000)),
                        reference=int(vals[0]),
                        minimum=int(vals.min()),
                        maximum=int(vals.max()),
                        **{"mu" + str(j): int(v) for j, v in enumerate(vals)},
                    )
                )
    return dict(cycles=rows)


def raw_summary(pack):
    rows = pack["cycles"]
    if len(rows) != 1555 * len(SCHEDULES):
        raise ValueError("incomplete timing study")
    result = []
    for key, scope in product(SCHEDULES, ("all", "fast", "long", "short")):
        part = [
            r
            for r in rows
            if r["arm"] == key
            and (
                scope == "all"
                or scope == "fast"
                and r["fast"]
                or scope == "long"
                and r["long"]
                or scope == "short"
                and not r["long"]
            )
        ]
        for tolerance in (0, 250, 500, 1000, 2000, 3000, 5000):
            result.append(
                dict(
                    arm=key,
                    scope=scope,
                    tolerance_um=tolerance,
                    cycles=len(part),
                    reference=sum(r["reference"] <= tolerance for r in part),
                    some=sum(r["minimum"] <= tolerance for r in part),
                    all_six=sum(r["maximum"] <= tolerance for r in part),
                    none=sum(r["minimum"] > tolerance for r in part),
                )
            )
    return dict(cycles=rows, summary=result)
