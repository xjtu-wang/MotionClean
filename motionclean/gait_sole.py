"""Paired geometric controls with side-to-side roll and an explicit sole.

The motion carries no width labels. A separate four-corner control receives
the actual ankle-frame geometry, as might be supplied by a calibrated rig.
Only the support positions and translational COM are specified here.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np

from .core import ranges
from .gait_boundary import measured_height
from .gait_controls import sequence, wave
from .gait_levels import fresh, relative
from .gait_resolution import Closures, combined
from .gait_transition import decide, without_anchors
from .kinematics import com_prior
from .lafan_report import grouped
from .run_gait_report import long_mask
from .run_ik import _body, pelvis
from .scene_controls import _motion


def corners(m, half):
    """Rigid rectangular sole, with specified ankle-frame origin and axes."""
    if not 0 < half < 0.2:
        raise ValueError("positive half-width in metres required")
    idx = [m.names.index(k + "Ankle") for k in ("Left", "Right")]
    points = np.array(list(product((-half, half), (-0.04, 0.16), (-0.08,))))
    return m.xyz[:, idx, None, :] + np.einsum("nsij,kj->nski", m.world[:, idx], points)


def run_roll(
    *,
    fps=30,
    half=0.055,
    degrees=20,
    count=3,
    phase=0.0,
    rise=0.0,
    speed=0.97,
    first=6,
    outside=False,
    stride=12,
    airtime=4,
    clearance=0.087,
    pivot=None,
):
    """Roll during the designated steps, or outside them for reverse tests.

    Moving ankles rotate before landing and after liftoff. The foot edge
    touching a platform must have a stationary world coordinate in stance.
    """
    if not (0 <= degrees <= 45 and 0 < half < 0.2 and 1 <= count <= 5):
        raise ValueError("invalid control settings")
    if rise and first != 5:
        raise ValueError("the reference box begins at step 5")
    c = sequence(
        "box" if rise else "gravity",
        rise,
        fps=fps,
        phase=phase,
        count=count,
        speed=speed,
        stride=stride,
        airtime=airtime,
        clearance=clearance,
    )
    m = c.motion
    _, mass, fixed = _body(fps)
    names = ("Left", "Right")
    ankles = m.xyz[:, [m.names.index(x + "Ankle") for x in names], 1:].copy()
    s = np.arange(len(ankles)) / fps - phase / fps
    angle = np.empty((len(s), 2))
    for side in range(2):
        k = c.step - (c.step - side) % 2
        u = wave((s - k * stride / 30 - (stride - airtime) / 30) / ((stride + airtime) / 30))
        a = ((k >= first) & (k < first + count)).astype(float)
        b = ((k + 2 >= first) & (k + 2 < first + count)).astype(float)
        weight = a + (b - a) * u
        if outside:
            weight = 1 - weight
        angle[:, side] = (-1 if side == 0 else 1) * np.deg2rad(degrees) * weight
    dz = half * np.abs(np.sin(angle)) + 0.08 * (np.cos(angle) - 1)
    ankles[:, :, 1] += dz
    pitch = 0.04 * mass[4] * (1 - np.cos(angle)).sum(1)
    target = c.target.copy()
    target[:, 1] -= pitch
    swing = np.zeros_like(angle)
    if pivot is not None:
        base, amplitude, rate, offset = pivot
        if not (base >= 0 and amplitude >= 0 and base + 2 * amplitude < np.pi / 2 and rate > 0):
            raise ValueError("a planted rear corner needs a nonnegative pitch")
        # Roll followed by forward pitch about the lowest rear corner.
        # Solve for the ankle that leaves that material point stationary.
        swing = base + amplitude * (
            1 + np.sin(2 * np.pi * rate * s[:, None] + offset + 1.87 * np.arange(2))
        )
        sa, ca = np.sin(swing), np.cos(swing)
        depth = 0.08 + dz
        ankles[:, :, 0] += 0.04 * (ca - 1) - depth * sa
        ankles[:, :, 1] += 0.04 * sa + depth * (ca - 1)
        # pelvis() assumes the ankle-to-toe vector [0, .16, -.08].
        # Apply its rotated midpoint before recovering the knee and hip.
        height = 0.04 * np.cos(angle)
        target[:, 0] -= mass[4] * (0.08 * (ca - 1) + height * sa).sum(1)
        target[:, 1] -= mass[4] * (0.08 * sa + height * (1 - ca)).sum(1)
    p = pelvis(target, ankles, mass, fixed)
    raw = m.raw.copy()
    raw[:, 1:3] = p
    channels = [(node.name, key) for node in m.nodes for key in node.channels]
    for side, key in enumerate(names):
        dy, dz = (ankles[:, side] - p).T
        theta = np.arctan2(dy, -dz)
        phi = np.arccos(np.clip(np.hypot(dy, dz) / 0.86, 0, 1))
        for joint, x in (
            ("Hip", theta + phi),
            ("Knee", -2 * phi),
            ("Ankle", phi - theta + swing[:, side]),
        ):
            raw[:, channels.index((key + joint, "Xrotation"))] = np.rad2deg(x)
        raw[:, channels.index((key + "Ankle", "Yrotation"))] = np.rad2deg(angle[:, side])
    new = _motion(m, m.nodes, raw, fps)
    xyz = corners(new, half)
    idx = np.flatnonzero(c.phase < 1e-6)
    contact = xyz[idx, c.step[idx] % 2]
    np.testing.assert_allclose(contact[:, :, 2].min(axis=1), c.level[idx], atol=2e-9, rtol=0)
    for k in np.unique(c.step[idx]):
        f = contact[c.step[idx] == k]
        if pivot is not None:
            # The toe may move. The same rear corner must stay planted.
            rear = [0, 2][int(f[0, 2, 2] < f[0, 0, 2])]
            f = f[:, rear]
        if np.ptp(f, axis=0).max() > 2e-9:
            raise ArithmeticError("sliding during stationary support")
    ankle = [new.names.index(k + "Ankle") for k in names]
    np.testing.assert_allclose(new.xyz[:, ankle, 1:], ankles, atol=2e-9, rtol=0)
    np.testing.assert_allclose(com_prior(new)[:, 1:], c.target, atol=2e-9, rtol=0)
    heels = xyz[:, :, [0, 2], 1:].mean(axis=2)
    toes = xyz[:, :, [1, 3], 1:].mean(axis=2)
    return replace(c, motion=new, heel=heels, toe=toes)


def calibrated(t, m, width):
    """Matched comparisons require separate calibration, not a fitted width."""
    pos = corners(m, width)
    # Select the lower side of each foot. Its forward direction is
    # horizontal for these controlled roll pairs.
    chosen = np.where((pos[:, :, 0:1, 2] <= pos[:, :, 2:3, 2]), pos[:, :, 0, :], pos[:, :, 2, :])
    return measured_height(t, chosen)


def trials():
    for fps in (30, 60, 120):
        for w, a, count, phase in product((45, 55, 65), (0, 12, 16, 20, 24, 28), (1, 3), (0.0, 0.36)):
            yield (fps, w, a, count, phase, 0)
    for w, a, count, phase, rise in product(
        (45, 65), (0, 16, 24), (1, 3), (0.0, 0.36), (-40, -21, 21, 40)
    ):
        yield (30, w, a, count, phase, rise)


ARMS = (
    "original",
    "landing",
    "pair16",
    "pair12",
    "anchor16",
    "anchored",
    "anchor1",
    "known",
    "assume45",
    "assume65",
    "early",
)


def measure(spec):
    fps, w, angle, count, phase, rise = spec
    first = 5 if rise else 6
    c = run_roll(
        fps=fps, half=w / 1000, degrees=angle, count=count, phase=phase, rise=rise / 1000, first=first
    )
    t, s, d = fresh(c.motion)
    decide(t, s, d, relative(c.motion))
    pre, late = d.diagnostic["air"]
    n = len(t.keep)
    masks = {k: d.masks[k] for k in ARMS if k in d.masks}
    close = Closures(s.masks["base"], t.cuts)
    for name, size in (("known", w), ("assume45", 45), ("assume65", 65)):
        transition, mismatch = calibrated(t, c.motion, size / 1000)
        y = close(combined(pre, n) | transition | mismatch, combined(late, n))
        masks[name] = y & ~without_anchors(t, y)
    # Only support and height guards are changed in this comparison. The
    # early case retains all non-surface checks but drops pose-only vetoes.
    pose = ("heel", "step", "pitch", "posture", "ankle", "landing_delta")
    tr, wrong = calibrated(t, c.motion, w / 1000)
    mask = close(combined(pre, n, pose) | tr | wrong, combined(late, n))
    masks["early"] = mask & ~without_anchors(t, mask)
    phase_air = (c.phase > 1e-6) & (c.phase < 1 - 1e-6)
    transition = phase_air & np.isin(c.step, [first - 1, first + count - 1])
    stance = (c.phase < 1e-6) & (c.step >= first) & (c.step < first + count)
    upright = masks["landing"]
    reference = long_mask(upright, t.cuts, c.motion.dt)
    result = []
    for k in ARMS:
        y = masks[k]
        large = long_mask(y, t.cuts, c.motion.dt)
        result.append(
            dict(
                hz=fps,
                width=w,
                angle=angle,
                count=count,
                phase=phase,
                rise=rise,
                arm=k,
                cases=1,
                kept=int(y.sum()),
                long=int(large.sum()),
                loss=int((upright & ~y).sum()),
                lost_long=int((reference & ~large).sum()),
                added_long=int((large & ~reference).sum()),
                changes=int((reference != large).any()),
                move=int(transition.sum()),
                moving_kept=int((transition & y).sum()),
                moving_long=int((transition & large).sum()),
                stance=int(stance.sum()),
                standing_kept=int((stance & y).sum()),
                standing_long=int((stance & large).sum()),
                full=sum(
                    int(y[a:b].all() and not t.cuts[a + 1 : b].any()) for a, b in ranges(transition)
                ),
            )
        )
    return dict(cases=result)


def summarize(rows):
    if len(rows) != len(list(trials())) * len(ARMS):
        raise ValueError("incomplete paired profiles")
    fields = ("hz", "width", "angle", "count", "phase", "rise")
    for i, record in enumerate(trials()):
        for row, k in zip(rows[i * len(ARMS) : (i + 1) * len(ARMS)], ARMS, strict=True):
            if tuple(row[x] for x in fields) != record or row["arm"] != k:
                raise ValueError("different arms or geometry")
    return dict(
        cases=rows,
        summary=grouped(rows, ("hz", "rise", "arm"), skip=fields),
        by_angle=grouped(rows, ("hz", "rise", "angle", "arm"), skip=fields),
    )
