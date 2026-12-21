"""Matched pitched-foot controls. Score true stance, not the detector's contacts."""

from __future__ import annotations

from itertools import product

import numpy as np
from scipy.optimize import brentq

from .gait_anchor import ARMS, evaluate, pose
from .gait_change import evaluate as change
from .gait_controls import sequence, wave
from .gait_dynamics import required
from .gait_mass_controls import detect
from .gait_reach import evaluate as reach
from .gait_rigid import axes
from .gait_rigid import evaluate as rigid
from .kinematics import com_prior
from .lafan_report import grouped
from .run_gait_report import long_mask
from .scene_controls import _motion, control_motion

FIELDS = ("kind", "hz", "stride", "speed", "phase", "mm", "pitch_mm", "extra_mm")


def trials():
    for hz, p, mm in product((30, 60, 120), (-40, -20, -10, -5, 0, 5, 10, 20, 40), (0, 3, 5, 9, 14)):
        yield ("still", hz, 0, 0.0, 0.0, float(mm), p, 0)
    for hz, p, e in product((30, 60, 120), (15, 20, 30, 40), (20, 30, 40, 50, 60)):
        if p * e / 200.0 <= 3.0:
            continue
        for kind in ("upright", "long_toe"):
            yield (kind, hz, 0, 0.0, 0.0, p * e / 200.0, p, e)
    for hz, (v, h), phase, p, mm in product(
        (30, 60),
        ((0.9, 12), (1.1, 12), (2.3, 9), (3.1, 8)),
        (0.0, 0.37, 0.72),
        (0, 2, 4, 6, 10, 12),
        (0.0, 3.0, 3.5, 5.0, 7.0),
    ):
        yield ("run", hz, h, v, phase, mm, p, 0)


def still(hz, mm, pitch_mm, extra_mm=0, balanced=False):
    template = control_motion("static", hz)
    raw = template.raw.copy()
    t = template.time
    u = wave((t - 2 + 0.45) / 0.45) - wave((t - 3) / 0.45)
    zone = (t > 2) & (t < 3)
    # Rigid sole defined relative to the ankle, from -.04 to +.16m.
    p = pitch_mm * 0.001
    angle = -np.arcsin(p * u / 0.20)
    ca = np.cos(angle)
    sa = np.sin(angle)
    raw[:, 2] += (0.001 * mm + max(p, 0)) * u + 0.04 * sa + 0.08 * (ca - 1)
    raw[:, 1] += 0.04 * (ca - 1) - 0.08 * sa
    channels = [(v.name, k) for v in template.nodes for k in v.channels]
    h = channels.index(("Hips", "Xrotation"))
    ankles = [channels.index((side + "Ankle", "Xrotation")) for side in ("Left", "Right")]

    def at(lean):
        # Rigid tilt of the body about the line between the ankles;
        # same ankle trajectories, orientations and sole points in both arms.
        beta = lean * u
        arr = raw.copy()
        arr[:, h] += np.rad2deg(beta)
        arr[:, 1] -= 0.86 * np.sin(beta)
        arr[:, 2] += 0.86 * (np.cos(beta) - 1)
        arr[:, ankles] += np.rad2deg(angle - beta)[:, None]
        return _motion(template, template.nodes, arr, hz)

    sole_end = -0.04 + (0.20 + 0.001 * extra_mm) * ca
    lean = 0.0
    if balanced:
        if extra_mm <= 0 or pitch_mm <= 0:
            raise ValueError("need a longer toe")
        j = np.flatnonzero(zone)[0]
        lean = brentq(lambda x: com_prior(at(x))[j, 1] - sole_end[j], -0.60, 0.05)
    m = at(lean)
    for side in ("Left", "Right"):
        a = m.names.index(side + "Ankle")
        end = m.xyz[:, a] + m.world[:, a] @ np.array([0.0, 0.16 + 0.001 * extra_mm, -0.08])
        heel = m.xyz[:, a] + m.world[:, a] @ np.array([0.0, -0.04, -0.08])
        np.testing.assert_allclose(heel[:, 1], -0.04, atol=1e-9, rtol=0)
        np.testing.assert_allclose(end[:, 1], sole_end, atol=1e-9, rtol=0)
        bound = np.minimum(end[:, 2], heel[:, 2])
        if extra_mm:
            np.testing.assert_allclose(bound, 0, atol=2e-9, rtol=0)
        else:
            np.testing.assert_allclose(bound, 0.001 * mm * u, atol=2e-9, rtol=0)
    c = com_prior(m)
    if balanced:
        np.testing.assert_allclose(c[zone, 0], 0, atol=1e-9)
        np.testing.assert_allclose(c[zone, 1], sole_end[zone], atol=1e-9, rtol=0)
    elif extra_mm:
        if np.min(sole_end[zone] - c[zone, 1]) < 0.10:
            raise ValueError("upright posture accidentally balanced")
    np.testing.assert_allclose(required(c, m.dt)[zone[1:-1], 2], 1.0, atol=1e-7, rtol=0)
    return m, zone


def create(spec):
    kind, hz, stride, speed, phase, mm, pitch, extra = spec
    if kind != "run":
        return still(hz, mm, pitch, extra, kind == "long_toe")
    c = sequence(
        fps=hz,
        stride=stride,
        airtime=4,
        speed=speed,
        phase=phase,
        steep=stride <= 9,
        clearance=0.22 if stride <= 9 else 0.14,
        com_height=0.795,
        # The lowest point is the heel for negative pitch and toe otherwise.
        missed_stance=(mm - min(pitch, 0)) / 1000.0,
        pitch_heel=pitch / 1000.0,
    )
    index = (c.step == 6) & (c.phase < 1e-8)
    minimum = np.minimum(c.heel[:, :, 1], c.toe[:, :, 1]).min(1)
    np.testing.assert_allclose(minimum[index], mm / 1000.0, rtol=0, atol=2.0e-9)
    interior = index[1:-1] & index[2:] & index[:-2]
    if not interior.any():
        raise ValueError("no internal support targets")
    np.testing.assert_allclose(
        required(com_prior(c.motion), c.motion.dt)[interior, 2], 1 + 4 / (stride - 4), atol=2e-6, rtol=0
    )
    return c.motion, index


def score(m, *, scene_probe=None):
    t, s, d = detect(m, scene_probe=scene_probe)
    tracks = d.scores["tracks"]
    obs = axes(m)
    rigid(t, s, d, obs, tracks)
    reach(t, s, d, obs, tracks)
    change(t, s, d)
    evaluate(t, s, d, obs, tracks, pose(m))
    d.masks["original"] = s.masks["base"]
    return t, d


def measure(spec):
    m, index = create(spec)
    t, d = score(m)
    phase = np.flatnonzero(index)
    inner = index.copy()
    inner[phase[[0, -1]]] = False
    old = d.masks["settled"]
    previous = long_mask(old, t.cuts, m.dt)
    rows = []
    for key in ARMS:
        y = d.masks[key]
        long = long_mask(y, t.cuts, m.dt)
        rows.append(
            dict(
                **dict(zip(FIELDS, spec, strict=True)),
                arm=key,
                cases=1,
                frames=len(index),
                target=int(index.sum()),
                interior=int(inner.sum()),
                no_plane=int((index & ~np.isfinite(t.f["plane"])).sum()),
                contact=int((index & t.contact).sum()),
                retained=int(y.sum()),
                long_frames=int(long.sum()),
                hit=int(y[index].sum()),
                long_hit=int(long[index].sum()),
                inside=int(y[inner].sum()),
                long_inside=int(long[inner].sum()),
                outside_loss=int((old & ~y & ~index).sum()),
                exposure=int(long[index].any()),
                entire=int(long[index].all()),
                lost_from_long=int((previous & ~long).sum()),
            )
        )
    return dict(cases=rows)


def summarize(rows):
    ordered = list(trials())
    if len(rows) != len(ordered) * len(ARMS):
        raise ValueError("incomplete incline grid")
    for i, spec in enumerate(ordered):
        for r, arm in zip(rows[i * len(ARMS) : (i + 1) * len(ARMS)], ARMS, strict=True):
            if arm != r["arm"] or tuple(r[k] for k in FIELDS) != spec:
                raise ValueError("incline control order")
    return dict(
        cases=rows,
        summary=grouped(rows, ("kind", "hz", "arm"), skip=FIELDS),
        by_height=grouped(rows, ("kind", "mm", "arm"), skip=FIELDS),
    )
