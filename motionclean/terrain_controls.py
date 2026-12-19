"""Controlled support sequences with IK and known contact schedule, independent of the scanner."""

from __future__ import annotations

from itertools import product

import numpy as np

from .build_views import flat_mask
from .scene_controls import _motion, _ramp, control_motion
from .scene_scan import SceneConfig, classify, scene_scan
from .training import center_mask


def staircase(
    fps=30, *, levels=2, rise=0.17, down=False, step_s=1.13, swing_s=0.50, clearance=0.0, incline=False
):
    """Alternate feet. Only one side ever occupies each intermediate tread."""
    if not (levels >= 1 and rise >= 0 and 0 < swing_s < step_s):
        raise ValueError("invalid construction")
    m = control_motion("static", fps)
    stop = 2 + levels * step_s + swing_s
    t = np.arange(round((stop + 2) * fps)) / fps
    progress = np.zeros((len(t), 2))
    arc = np.zeros_like(progress)
    mixed = np.zeros(len(t), bool)
    for i in range(levels + 1):
        foot = i % 2
        target = min(i + 1, levels)
        a = 2 + i * step_s
        u = _ramp(t, a, swing_s)
        progress[:, foot] += (target - max(0, i - 1)) * u
        arc[:, foot] += 4 * clearance * u * (1 - u)
        if i < levels and rise > 0:
            mixed |= (t >= a + swing_s) & (t < 2 + (i + 1) * step_s)
    transfer = (t >= 2) & (t < stop)
    y = 0.238 * progress
    support = rise * (levels - progress if down else progress)
    pitch = np.arctan(rise / 0.238) * (-1 if down else 1) if incline else 0.0
    z = support + arc
    raw = np.repeat(m.raw[:1], len(t), axis=0)
    raw[:, 1] = y.mean(1)
    raw[:, 2] = 0.85 + support.min(1)
    ch = [(n.name, c) for n in m.nodes for c in n.channels]
    for col, side in enumerate(("Left", "Right")):
        height = raw[:, 2] - z[:, col] - 0.08 / np.cos(pitch)
        delta = y[:, col] - raw[:, 1]
        theta = np.rad2deg(np.arctan2(delta, height))
        phi = np.rad2deg(np.arccos(np.hypot(height, delta) / 0.86))
        if not np.isfinite(phi).all():
            raise ValueError("unreachable IK")
        for kind, angle in (
            ("Hip", theta + phi),
            ("Knee", -2 * phi),
            ("Ankle", phi - theta + np.rad2deg(pitch)),
        ):
            raw[:, ch.index((side + kind, "Xrotation"))] = angle
    result = _motion(m, m.nodes, raw, fps)
    feet = result.xyz[:, [result.names.index(side + "Ankle_tip") for side in ("Left", "Right")]]
    projected = z + (feet[:, :, 1] - y) * np.tan(pitch)
    if not np.allclose(feet[:, :, 2], projected, rtol=0, atol=1e-10):
        raise ValueError("IK endpoint differs from control")
    return result, transfer, mixed


def slope_path(fps=30, rise=0.02, reverse=True):
    """Straight graded surface, feet tangent. Reverse the route without a second FK fit."""
    m, _, _ = staircase(fps, levels=8, rise=rise, incline=True)
    raw = m.raw if not reverse else np.concatenate((m.raw, m.raw[::-1]))
    path = _motion(m, m.nodes, raw, fps)
    toes = path.xyz[:, [path.names.index(side + "Ankle_tip") for side in ("Left", "Right")]]
    if not np.allclose(toes[:, :, 2], toes[:, :, 1] * rise / 0.238, atol=1e-10, rtol=0):
        raise AssertionError("control foot does not lie on grade")
    y = path.xyz[:, path.root, 1]
    return path, (y > 0.035) & (y < 8 * 0.238 - 0.035)


def control_rows():
    for fps, down, rise, fast in product((30, 60, 120), (False, True), (0.0, 0.08, 0.17), (False, True)):
        params = dict(levels=4, step_s=0.59, swing_s=0.31, clearance=0.035) if fast else {}
        m, transfer, mixed = staircase(fps, rise=rise, down=down, **params)
        for mode in ("global", "local"):
            cfg = SceneConfig(terrain_mode=mode)
            f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8), cfg)
            for arm in ("G", "fusion-no-D", "fusion"):
                z = {**f, **classify(f, cfg, arm)}
                flat = flat_mask(z)
                centers = center_mask(f, flat, constant_plane=True)
                yield dict(
                    fps=fps,
                    direction="down" if down else "up",
                    rise_m=rise,
                    cadence="fast_four" if fast else "slow_two",
                    terrain=mode,
                    arm=arm,
                    frames=len(flat),
                    transfer=int(transfer.sum()),
                    mixed=int(mixed.sum()),
                    in_transfer=int((transfer & flat).sum()),
                    in_mixed=int((mixed & flat).sum()),
                    transfer_centers=int((transfer & centers).sum()),
                    outside=int((~transfer & flat).sum()),
                )
