"""Fresh geometric and load challenges for the offline tolerance experiment.

All generated poses go back through FK and all gates. A prescribed force is
the three-point demand of a known centre of mass, not measured ground truth
for a real human. The edited indices are used only after classification.
"""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import numpy as np

from .gait_anchor import pose
from .gait_controls import sequence
from .gait_incline import create as pitched
from .gait_incline import score
from .gait_probes import prescribe
from .gait_reach import create as still
from .gait_rigid import axes, diagnose
from .gait_sole import run_roll
from .gait_tolerance import DYNAMIC, MAIN, Review, combined, envelope, variants
from .gait_truncation import evaluate
from .kinematics import com_prior
from .scene_controls import _motion, control_motion
from .tolerance_study import event, rates, stat, validate

HZ = (30, 60, 120)


def replay(m, *, scene_probe=None):
    t, d = score(m, scene_probe=scene_probe)
    s = SimpleNamespace(masks={"base": d.masks["original"]})
    evaluate(t, s, d, axes(m), d.scores["tracks"], pose(m))
    return t, d


def relative_review(r, d, mode):
    """Isolate the 3 mm *relative* support distance check on original/edited clips.

    The observational branch requires an absolute conflict or more than
    twice the apparent one-frame displacement between two different poses.
    Do not change the scene model or remove other rigid-body constraints.
    """
    if mode not in ("double", "both", "frozen"):
        raise ValueError("relative height control")
    t = r.t

    def check(h, flanks=False):
        if mode == "both":
            # An especially high difference remains evidence even with
            # an uncertain absolute elevation at a contact transition.
            h = np.where((h > 0.006 + 1e-9) | (t.low > 0.003 + 1e-9), h, 0)
        threshold = 0.006 if mode == "double" else 0.003
        return diagnose(t, d.scores["tracks"], h, threshold, flanks=flanks, overrule=not flanks)

    pre = dict(r.pre)
    extra = check(d.scores["rigid"][0.28], True)
    pre["rigid"] = d.diagnostic["paired"][0]["rigid"] | extra
    reach = d.scores["reach"]
    pre["support_distance"] = check(reach["original"]) | check(reach["spread"])
    for key in ("rigid", "support_distance"):
        if mode == "frozen":
            np.testing.assert_array_equal(pre[key], r.pre[key])
        pre[key] &= r.pre[key]
    fixed = combined(pre, r.n, DYNAMIC | {"unanchored"})
    proposed = r.refit(fixed, r.late)
    blocked = envelope(r, "practical") | r.detect(MAIN)
    return r.connect(np.zeros(r.n, bool), blocked | ~r.safety | ~proposed)


def cases():
    for hz, kind, mm in product(
        HZ, ("offset", "smooth", "ripple", "uniform"), (0, 1.5, 1.6, 2, 3, 5, 10)
    ):
        yield ("drift", kind, hz, mm)
    for hz, gap, hold in product(
        HZ, (0, 2.95, 3, 3.5, 5, 6, 8, 10, 15, 30, 50, 150), (0.15, 0.5, 2.0, 5.0)
    ):
        yield ("hold", "still", hz, gap, hold)
    for hz, pitch, gap in product((30, 60), (-20, 0, 4, 12, 20), (0, 3, 3.5, 5, 7, 12, 30)):
        yield ("pitch", "still", hz, gap, pitch)
        if pitch >= 0:
            for speed, h in ((1.1, 12), (3.1, 8)):
                yield ("pitch", "run", hz, gap, pitch, speed, h)
    for hz, kind in product(
        HZ,
        (
            "wall",
            "table_hands",
            "push",
            "pull",
            "rear_seat",
            "ground_hands",
            "braking",
            "squat",
            "hover",
            "static",
            "jump_up",
            "ballistic",
            "carry",
            "slide",
            "stairs",
            "stairs_no_return",
        ),
    ):
        yield ("scene", kind, hz)
    for hz, phase, rise in product(HZ, (0.0, 0.36), (-0.03, 0.0, 0.03)):
        for mode in ("rise", "drop"):
            yield ("roll", mode, hz, phase, rise)
    for hz, phase, speed in product(HZ, (0.0, 0.37, 0.72), (1.15, 2.15)):
        for kind, rise in product(("box", "stair", "curb"), (-0.17, -0.08, -0.03, 0.03, 0.08, 0.17)):
            yield ("height", kind, hz, phase, speed, rise)
    # Unseen, reproducible waveform and amplitude combinations. For each
    # group the true sagittal foot paths and the COM endpoints are unchanged.
    rng = np.random.default_rng(861417)
    for i in range(48):
        hz = (30, 60, 120)[i % 3]
        phase = float(rng.uniform(0.02, 0.98))
        gap = (0.005, 0.012, 0.021, 0.035)[(i // 3) % 4]
        airtime = 3 + i // 12
        for kind in (
            "zero",
            "constant",
            "lateral",
            "reversal",
            "turn",
            "edges",
            "tilt",
            "pulse",
            "negative",
        ):
            yield ("forces", kind, hz, phase, gap, airtime, i)


def forces(k, n, i):
    q = np.zeros((n, 3))
    height = (0.35, 0.65, 1.0, 1.6)[i // 12]
    if k == "constant":
        q[:, 2] = 1
    elif k == "lateral":
        q[:, 1] = 0.30
    elif k == "reversal":
        q[:, 0] = height * (-1.0) ** np.arange(n)
    elif k == "turn":
        a = np.arange(n) * (1.13 + 0.07 * (i % 4))
        q[:, 0] = 0.35 * np.cos(a)
        q[:, 1] = 0.35 * np.sin(a)
    elif k == "edges":
        q[[0, -1], 2] = 2.35
    elif k == "tilt":
        q[:, 2] = 0.18 + 0.55 * np.linspace(0, 1, n)
        q[:, 1] = 0.44 - 0.30 * np.linspace(0, 1, n)
    elif k == "pulse":
        q[:, 2] = 0.15
        q[n // 2, 2] = 0.65
    elif k == "negative":
        q[:, 2] = 0.17
        q[:: max(2, n // 2), 2] = -0.65
    elif k != "zero":
        raise ValueError(k)
    return q


def control(spec):
    panel, kind, hz, *args = spec
    if panel == "drift":
        (mm,) = args
        m = sequence(
            "gravity", fps=hz, phase=0.21, speed=2.35, stride=9, airtime=4, com_height=0.8
        ).motion
        u = dict(
            offset=np.ones(len(m.time)),
            smooth=np.sin(2 * np.pi * m.time),
            ripple=np.sin(6 * np.pi * m.time),
            uniform=np.random.default_rng(921 + hz).uniform(-1, 1, len(m.time)),
        )[kind]
        raw = m.raw.copy()
        raw[:, 2] += u * mm / 1000
        return _motion(m, m.nodes, raw, hz), np.ones(len(m.frames), bool), dict(mm=mm)
    if panel == "hold":
        mm, duration = args
        m, zone, _ = still(("still", hz, 0, 0, 0.0, 0.0, 0, mm, duration, 0))
        return m, zone, dict(mm=mm, duration=duration)
    if panel == "pitch":
        mm, pitch, *run = args
        v, h = run if run else (0.0, 0)
        m, zone = pitched((kind, hz, h, v, 0.0, mm, pitch, 0))
        return m, zone, dict(mm=mm, pitch=pitch, v=v)
    if panel == "scene":
        m = control_motion(kind, hz)
        a, b = {
            "wall": (2.8, 3.7),
            "hover": (2.16, 2.34),
            "ballistic": (2.05, 2.46),
            "jump_up": (2.05, 2.46),
            "push": (1.8, 2.4),
            "pull": (1.8, 2.4),
            "braking": (2.15, 2.9),
            "stairs": (2.0, 4.0),
            "stairs_no_return": (2.0, 4.0),
        }.get(kind, (2.6, 3.4))
        return m, (m.time >= a) & (m.time < b), {}
    if panel == "height":
        p, v, rise = args
        h = 10 if v > 2 else 12
        c = sequence(
            kind,
            rise,
            hz,
            phase=p,
            speed=v,
            airtime=4,
            stride=h,
            clearance=0.23,
            steep=True,
            com_height=0.795,
            running_slope=True,
        )
        steps = np.flatnonzero(np.abs(np.diff(c.level)) > 1e-8)
        mask = (c.phase > 1e-6) & np.isin(c.step, c.step[steps])
        return c.motion, mask, dict(mm=round(rise * 1000), v=v, phase=p)
    if panel == "roll":
        p, rise = args
        c = run_roll(
            fps=hz, phase=p, first=5, rise=rise, half=0.06, degrees=25, count=3, outside=kind == "rise"
        )
        mask = (c.phase > 1e-6) & np.isin(c.step, [4, 7])
        return c.motion, mask, dict(mm=round(rise * 1000), phase=p)
    if panel != "forces":
        raise ValueError(panel)
    p, gap, airtime, i = args
    c = sequence(
        "gravity", fps=hz, phase=p, speed=1.07, stride=12, airtime=airtime, low_gap=gap, clearance=0.105
    )
    q = forces(kind, int(c.air.sum()), i)
    new = prescribe(c, q)
    minimum = np.minimum(c.toe[:, :, 1], c.heel[:, :, 1]).min(1)
    peak = np.linalg.norm(q, axis=-1)
    delta = com_prior(new.motion) - com_prior(c.motion)
    return (
        new.motion,
        c.air,
        dict(
            mm=round(gap * 1e3),
            phase=p,
            airtime=airtime,
            group=i,
            com_mm=float(np.linalg.norm(delta, axis=1).max() * 1000),
            min_mm=(minimum[c.air] * 1000).tolist(),
            peak=peak.tolist(),
        ),
    )


def measure(spec):
    panel, kind, hz, *_ = spec
    m, zone, details = control(spec)
    t, d = replay(m)
    r = Review(t, d)
    masks = variants(r)
    include_relative = panel in {"drift", "pitch", "hold"}
    if include_relative:
        np.testing.assert_array_equal(relative_review(r, d, "frozen"), masks["practical"])
        for mode in ("double", "both"):
            masks[mode] = relative_review(r, d, mode)
    validate(t, masks)
    views = rates(masks, t.cuts, r.dt)
    stats = {k: stat(y, t.cuts, r.dt, np.zeros_like(y), r.current) for k, y in masks.items()}
    out = dict(
        panel=panel,
        kind=kind,
        hz=hz,
        frames=int(zone.sum()),
        n=len(zone),
        quality=int((t.f["quality"] != 0).sum()),
        cuts=int(t.f["cut_edges"][1:].sum()),
        score=event(zone, views),
        stats=stats,
        **details,
    )
    if panel == "forces":
        out["admit"] = {k: np.packbits(y[zone]).tobytes().hex() for k, (y, lo) in views.items()}
        out["long"] = {k: np.packbits(lo[zone]).tobytes().hex() for k, (y, lo) in views.items()}
    return [out]
