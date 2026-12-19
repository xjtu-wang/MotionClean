"""Detect a false support hypothesis using a different stance of the same foot.

Every comparison is within a single surface and an intact source span.
Clearance is a lower bound conditional on a nonpenetrating rigid foot.
It is not a force measurement. All masks here are subtractive ablations.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .core import ranges
from .gait_controls import sequence
from .gait_dynamics import norm, required
from .gait_mass_controls import detect
from .gait_rigid import axes, diagnose, lower
from .gait_rigid import evaluate as assess
from .gait_stance import experiment
from .gait_transition import without_anchors
from .kinematics import com_prior
from .lafan_report import grouped
from .run_gait_report import long_mask
from .scene_controls import _motion, _ramp, control_motion

ARMS = (
    "original",
    "joint_strict",
    "bounded_foot",
    "flanks80",
    "flanks100",
    "override28",
    "override40",
    "propagate",
    "narrow",
    "wide",
)
FIELDS = ("case", "hz", "stride", "airtime", "speed", "phase", "steep", "mm", "hold", "refit")


def spread(t, obs, h, radius=0.40, threshold=0.003):
    """Transport a valid lower bound to a stationary interior from both ends.

    A pair of bounds above threshold is required. A change of pose
    consumes margin, so even a perfectly stationary pair of toes cannot
    on its own extend this certificate.
    """
    if h.shape != (len(t.keep),) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("need one height per frame and a positive radius")
    out = h.copy()
    z = t.z[:, :2] + obs.offset
    u = obs.up
    ok = (
        t.f["valid"]
        & (t.f["quality"] == 0)
        & (t.side != 4)
        & np.isfinite(t.f["plane"])
        & np.isfinite(z).all(1)
        & (abs(norm(u) - 1) < 1e-6).all(1)
        & (t.speed[:, :2] <= 0.12).all(1)
        & (t.low > threshold + 1e-9)
    )
    cuts = t.cuts | np.r_[True, abs(np.diff(t.f["plane"])) > 1e-9]
    dt = t.f["dt"]
    neighborhood = int(np.ceil(0.2 / dt))
    for a, b in ranges(ok, cut_edges=cuts):
        if (b - a) * dt < 0.12:
            continue
        ids = np.flatnonzero(np.isfinite(h[a:b]) & (h[a:b] > threshold + 1e-9)) + a
        if len(ids) < 2 or ids[0] > a + neighborhood or ids[-1] < b - 1 - neighborhood:
            continue
        left, right = ids[0], ids[-1]
        sl = slice(left, right + 1)
        for k in (left, right):
            lift = z[sl] - z[k] - radius * norm(u[sl] - u[k])
            out[sl] = np.fmax(out[sl], h[k] + lift.min(axis=1))
    return out


def evaluate(t, s, d, obs, tracks):
    # No opportunity to rescue a frame already rejected by bounded_foot.
    reference = d.masks["bounded_foot"]
    local = lower(t, obs, seconds=0.8, radii=(0.28,))[0.28]
    longer = lower(t, obs, seconds=1.0)
    translated = spread(t, obs, longer[0.4])

    def strict(h):
        return diagnose(t, tracks, h, 0.003, overrule=True)

    checks = {
        "flanks80": diagnose(t, tracks, local, 0.003, flanks=True),
        "flanks100": diagnose(t, tracks, longer[0.28], 0.003, flanks=True),
        "override28": strict(longer[0.28]),
        "override40": strict(longer[0.4]),
        "narrow": strict(spread(t, obs, longer[0.28], radius=0.28)),
        "wide": strict(lower(t, obs, radii=(0.4,), seconds=5.0)[0.4]),
    }
    checks["propagate"] = checks["override40"] | strict(translated)
    pre, late = d.diagnostic["bounded_foot"]
    for key, flag in checks.items():
        y = reference & ~flag
        missing = without_anchors(t, y)
        d.masks[key] = y & ~missing
        d.diagnostic[key] = (
            dict(pre, support_distance=flag, unanchored=pre["unanchored"] | missing),
            dict(late),
        )
    d.scores["reach"] = dict(original=longer[0.40], spread=translated)
    return d


def trials():
    for (v, h, steep), phase, mm, refit in product(
        ((3.1, 8, True), (3.1, 8, False), (2.1, 10, False), (1.5, 12, False)),
        (0.0, 0.37, 0.72),
        (0, 2.95, 3.0, 3.1, 5.0, 8.0, 12.0, 30.0),
        (0, 1),
    ):
        yield ("stance", 30, h, 4, v, phase, int(steep), mm, 0, refit)
    for hz, mm, hold in product(
        (30, 60, 120),
        (0.0, 2.95, 3.0, 3.1, 4.0, 5.0, 8.0, 12.0, 24.0, 40.0, 50.0, 80.0),
        (0.5, 2.0, 5.0),
    ):
        yield ("still", hz, 0, 0, 0.0, 0.0, 0, mm, hold, 0)


def create(spec):
    case, hz, stride, air, v, phase, steep, mm, hold, _ = spec
    if case == "still":
        m = control_motion("static", hz)
        x = np.tile(m.raw, (3, 1))
        time = np.arange(len(x)) / hz
        u = _ramp(time, 4.0, 0.35) - _ramp(time, 4.35 + hold, 0.35)
        x[:, 2] += mm * u / 1000
        m = _motion(m, m.nodes, x, hz)
        zone = u > 0.999999
        elevated = u * mm > 3.0 + 1e-6
        np.testing.assert_allclose(
            m.xyz[:, m.names.index("LeftAnkle_tip"), 2], u * mm / 1000, atol=1e-9, rtol=0
        )
        q = required(com_prior(m), m.dt)
        inner = zone[1:-1] & zone[2:] & zone[:-2]
        np.testing.assert_allclose(q[inner, 2], 1.0, atol=1e-8, rtol=0)
        return m, zone, elevated
    c = sequence(
        "gravity",
        fps=hz,
        stride=stride,
        airtime=air,
        speed=v,
        phase=phase,
        steep=bool(steep),
        clearance=0.22 if steep else 0.14,
        com_height=0.795,
        missed_stance=mm / 1000,
    )
    zone = (c.step == 6) & (c.phase < 1e-8)
    m = c.motion
    np.testing.assert_allclose(c.heel[zone, 0, 1], mm / 1000, rtol=0, atol=1e-9)
    if not (c.heel[zone, 1, 1] > mm / 1000).all():
        raise ValueError("other foot lower than prescribed")
    q = required(com_prior(m), m.dt)
    inner = zone[1:-1] & zone[2:] & zone[:-2]
    np.testing.assert_allclose(q[inner, 2], 1 + air / (stride - air), atol=1e-6, rtol=0)
    if not inner.any():
        raise ValueError("short stance")
    return m, zone, zone & (mm > 3.0 + 1e-6)


def measure(spec):
    from functools import partial

    m, zone, elevated = create(spec)
    hook = partial(experiment, refit=True) if spec[-1] else None
    t, s, d = detect(m, scene_probe=hook)
    tracks = d.scores["tracks"]
    obs = axes(m)
    assess(t, s, d, obs, tracks)
    evaluate(t, s, d, obs, tracks)
    parent = d.masks["bounded_foot"]
    old = long_mask(parent, t.cuts, m.dt)
    fields = dict(zip(FIELDS, spec, strict=True))
    clearance = d.scores["reach"]
    result = []
    for key in ARMS:
        y = d.masks[key]
        long = long_mask(y, t.cuts, m.dt)
        result.append(
            dict(
                **fields,
                arm=key,
                cases=1,
                frames=len(y),
                kept=int(y.sum()),
                two_seconds=int(long.sum()),
                new=int((long & ~old).sum()),
                lost=int((old & ~long).sum()),
                unknown=int((~np.isfinite(t.f["plane"])).sum()),
                changed=int((~np.isclose(t.f["plane"], 0, atol=0.001)).sum()),
                zone=int(zone.sum()),
                accepted=int(y[zone].sum()),
                long=int(long[zone].sum()),
                complete=int(y[zone].all()),
                entire_long=int(long[zone].all()),
                above3=int(elevated.sum()),
                above3_kept=int(y[elevated].sum()),
                above3_long=int(long[elevated].sum()),
                contact=int(t.contact[zone].sum()),
                direct=int((clearance["original"][zone] > 0.003 + 1e-9).sum()),
                extended=int((clearance["spread"][zone] > 0.003 + 1e-9).sum()),
            )
        )
    return dict(cases=result)


def summarize(rows):
    spec = list(trials())
    if len(rows) != len(spec) * len(ARMS):
        raise ValueError("incomplete support pairs")
    for i, vals in enumerate(spec):
        for row, arm in zip(rows[i * len(ARMS) : (i + 1) * len(ARMS)], ARMS, strict=True):
            if tuple(row[k] for k in FIELDS) != vals or arm != row["arm"]:
                raise ValueError("misaligned input")
    return dict(
        cases=rows,
        summary=grouped(rows, ("case", "mm", "refit", "arm"), skip=FIELDS),
        by_duration=grouped(rows, ("case", "hz", "mm", "hold", "refit", "arm"), skip=FIELDS),
    )
