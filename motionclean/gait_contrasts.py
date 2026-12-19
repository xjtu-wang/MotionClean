"""Controls for local violations hidden by a plausible full running cycle."""

from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np

from .dynamics import G
from .gait_controls import sequence
from .gait_dynamics import norm, required
from .gait_study import ik_grid
from .kinematics import com_prior
from .run_ik import _body, pelvis
from .scene_controls import _motion


def retarget(c, target, x=None):
    """Adjust the hips and knees to prescribe the COM with the same sagittal feet.

    X, if supplied, translates the entire skeleton during flight. In particular
    it leaves the positions and clock of every support point unchanged.
    """
    m = c.motion
    fps = round(1 / m.dt)
    _, mass, fixed = _body(fps)
    raw = m.raw.copy()
    sides = ("Left", "Right")
    sites = [m.names.index(label + "Ankle") for label in sides]
    ankles = m.xyz[:, sites, 1:]
    channels = [(node.name, key) for node in m.nodes for key in node.channels]
    angles = []
    for side in sides:
        idx = [channels.index((side + label, "Xrotation")) for label in ("Hip", "Knee", "Ankle")]
        angles.append((idx, np.deg2rad(raw[:, idx].sum(1))))
    pitch = mass[4] * np.sum(
        [
            np.column_stack(
                (0.08 * (np.cos(a) - 1) + 0.04 * np.sin(a), 0.08 * np.sin(a) + 0.04 * (1 - np.cos(a)))
            )
            for _, a in angles
        ],
        axis=0,
    )
    pos = pelvis(target - pitch, ankles, mass, fixed)
    raw[:, 1:3] = pos
    if x is not None:
        if np.any(x[~c.air]):
            raise ValueError("lateral displacement outside flight")
        raw[:, 0] += x
    for j, (idx, p) in enumerate(angles):
        y, z = (ankles[:, j] - pos).T
        theta = np.arctan2(y, -z)
        phi = np.arccos(np.clip(np.hypot(y, z) / 0.86, 0, 1))
        raw[:, idx] = np.rad2deg(np.column_stack((theta + phi, -2 * phi, phi - theta + p)))
    new = _motion(m, m.nodes, raw, fps)
    body = com_prior(new)
    np.testing.assert_allclose(body[:, 1:], target, atol=2e-9, rtol=0)
    if x is not None:
        np.testing.assert_allclose(body[:, 0] - com_prior(m)[:, 0], x, atol=2e-9, rtol=0)
    for label in sides:
        for joint in ("Ankle", "Ankle_tip"):
            j = m.names.index(label + joint)
            np.testing.assert_allclose(new.xyz[:, j, 1:], m.xyz[:, j, 1:], atol=2e-9, rtol=0)
    loaded = norm(required(body, m.dt)) > 0.5
    return replace(c, motion=new, target=target, loaded=np.r_[False, loaded, False])


def generate(job):
    panel, kind, value, hz, p, kw = job
    if panel == "scale":
        g = sequence("gravity", fps=hz, phase=p, **kw)
        stall = sequence("stall", fps=hz, phase=p, **kw)
        # Both horizontal and vertical speeds match on the flanks.
        return retarget(g, stall.target + value * (g.target - stall.target))
    if panel in ("rotate", "vary"):
        g = sequence("gravity", fps=hz, phase=p, **kw)
        j = np.flatnonzero(g.air)
        phi = np.arange(len(j)) * 2 * np.pi / 3
        q = np.zeros((len(j), 3))
        if panel == "rotate":
            q[:, :2] = value * np.column_stack((np.sin(phi), np.cos(phi)))
        else:
            index = np.arange(len(j))
            q[:, 2] = 0.35 + 0.095 * (-1.0) ** index
            if kind == "bow":
                q[:, 2] = value * np.sin(np.pi * (index + 1) / (len(j) + 1))
            if kind == "tilt":
                q[:, :2] = value * np.column_stack([np.cos(index * 0.8), np.sin(index * 0.8)])
        D = np.diff(np.eye(len(j) + 2), n=2, axis=0)[:, 1:-1]
        delta = np.linalg.solve(D, q * G / hz**2)
        target = g.target.copy()
        target[j] += delta[:, 1:]
        x = np.zeros(len(target))
        x[j] = delta[:, 0]
        return retarget(g, target, x)
    if panel == "squat":
        c = sequence(kind, value, hz, phase=p, **kw)
        return retarget(c, sequence("gravity", fps=hz, phase=p).target)
    return sequence(kind, value, hz, phase=p, **kw)


def grid():
    for n, low in product((3, 4, 5, 6), (0.021, 0.045)):
        for kind, value in (("alternating", 0.35), ("bow", 0.45), ("tilt", 0.22)):
            yield "vary", kind, value, 30, 0.0, dict(stride=11, airtime=n, low_gap=low)
    yield from ik_grid()
    for hz, p in product((30, 60, 120), (0.0, 0.24, 0.5, 0.8)):
        opts = dict(stride=11, airtime=5, low_gap=0.021, clearance=0.09)
        for factor in (0.0, 0.35, 0.40, 0.5, 0.60, 0.7, 0.8, 0.9, 1.0, 1.2, 1.4):
            yield "scale", "ballistic", factor, hz, p, opts
        for value in (0.15, 0.20, 0.30):
            yield "rotate", "rotation", value, hz, p, dict(low_gap=0.045)
        for rise in (0.021, 0.030, 0.040, 0.050):
            yield "tiptoe", "gravity", 0.0, hz, p, dict(pitch_heel=rise)
        for rise, mode in product(
            (-0.05, -0.04, -0.03, -0.021, 0.021, 0.03, 0.04, 0.05), ("curb", "box")
        ):
            yield "aligned", mode, rise, hz, p, dict(align_toes=True)
            if abs(rise) <= 0.04:
                yield "squat", mode, rise, hz, p, dict(align_toes=True)
        if p in (0.0, 0.24):
            for rise, count in product((-0.03, 0.03), (1, 2, 3, 4, 5, 6, 8, 12)):
                yield "steps", "box", rise, hz, p, dict(align_toes=True, count=count, repeats=2)
        if hz == 30:
            for airtime, span, rise in product(
                (3, 4, 5), (4, 5, 6), (-0.08, -0.05, -0.03, 0.03, 0.05, 0.08)
            ):
                yield "short", "curb", rise, hz, p, dict(stride=airtime + span, airtime=airtime)


def targets(c, panel, kind):
    shifted = np.zeros_like(c.air)
    if panel in ("toe", "tiptoe"):
        return ((c.step == 5) & (c.phase > 1e-6)) | (c.step == 6), shifted
    if panel not in ("terrain", "plateau", "slope", "short", "aligned", "steps", "squat"):
        return c.air, shifted
    diff = np.flatnonzero(np.abs(np.diff(c.level)) > 1e-8)
    core = (c.phase > 1e-6) & np.isin(c.step, c.step[diff])
    if kind == "ramp":
        core &= c.transition
    return core, c.support & (np.abs(c.level) > 0.001)
