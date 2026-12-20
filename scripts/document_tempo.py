"""Audit a pelvis-motion hint without changing the effective cleanup mask."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import erf

from motionclean.document_cross import quality_pair
from motionclean.dynamics import G, human_segments
from motionclean.kinematics import com_prior
from motionclean.lafan import load, members
from motionclean.scene_controls import _motion, control_motion
from motionclean.tempo import pose_channels, survey
from scripts.document_stress import sites_for


def hint(m, skip):
    """j is the first frame on the right after skipping 0 or 1 samples."""
    if skip not in (0, 1):
        raise ValueError("unexpected skip")
    survey_result = survey(*pose_channels(m), skip=skip)
    if survey_result is None:
        raise ValueError("insufficient context")
    j = survey_result["j"]
    p = m.xyz[:, m.root]
    left = p[j - 1] - p[j - 2]
    step = p[j + skip] - p[j - 1]
    right = p[j + skip + 1] - p[j + skip]
    delta = np.stack([left, step, right], axis=1)
    mag = np.linalg.norm(delta, axis=2)
    direction = delta / np.maximum(mag[:, :, None], 1e-12)
    cosine = (direction[:, [0, 2]] * direction[:, 1, None]).sum(2).min(1)
    ratio = mag[:, 1] / np.maximum(mag[:, [0, 2]].mean(1), 1e-12)
    minimum = mag[:, [0, 2]].min(1)
    maximum = mag[:, [0, 2]].max(1)
    extra = (
        (minimum >= 0.005)
        & (minimum >= 0.60 * maximum)
        & (cosine > 0.95)
        & (ratio >= 1.70)
        & (ratio <= 2.35)
        & (survey_result["votes"] >= 4)
    )
    return dict(
        j=j,
        extra=extra,
        votes=survey_result["votes"],
        original=survey_result["simple"],
        root_ratio=ratio,
        root_mm=1000 * mag,
        cos=cosine,
    )


def live(frame, k):
    return dict(
        simple=int(frame["original"][k]),
        signal=int(frame["extra"][k]),
        votes=int(frame["votes"][k]),
        cosine=round(float(frame["cos"][k]), 6),
        ratio=round(float(frame["root_ratio"][k]), 6),
        mm=np.round(frame["root_mm"][k], 6).tolist(),
    )


def rising(fps, profile="tanh"):
    """A continuous vertical acceleration with both feet planted, sampled without loss."""
    m = control_motion("static", fps)
    raw = m.raw.copy()
    channels = [(n.name, c) for n in m.nodes for c in n.channels]
    t = m.time - 3 + 1 / 60
    if profile == "tanh":
        raw[:, 2] = 0.77 + 0.145 * 0.25 * np.tanh(t / 0.25) + 0.0029 * np.tanh(t / 0.016)
    elif profile == "erf":
        raw[:, 2] = 0.79 + 0.12 / 1.45 * np.sin(1.45 * t) + 0.0048 * erf(t / 0.026)
    else:
        raise ValueError("invalid control profile")
    phi = np.rad2deg(np.arccos((raw[:, 2] - 0.08) / 0.86))
    for side in ("Left", "Right"):
        for joint, angle in (("Hip", phi), ("Knee", -2 * phi), ("Ankle", phi)):
            raw[:, channels.index((side + joint, "Xrotation"))] = angle
    raw[:, channels.index(("Head", "Zrotation"))] = 0.075 * np.sin(1.8 * m.time)
    if profile == "erf":
        raw[:, channels.index(("Head", "Zrotation"))] = 0.08 * np.sin(2.4 * t)
    return _motion(m, m.nodes, raw, fps)


def counterexample(profile="tanh"):
    m = rising(30, profile)
    fine = rising(1500, profile)
    np.testing.assert_allclose(m.xyz, fine.xyz[::50], atol=1e-12, rtol=0)
    for side in ("Left", "Right"):
        for label in ("Ankle", "Ankle_tip"):
            v = fine.xyz[:, fine.names.index(side + label)]
            if np.abs(v - v[0]).max() > 1.0e-10:
                raise ValueError("feet moved")
    values = hint(m, 0)
    i = 90
    k = np.flatnonzero(values["j"] == i)[0]
    q = np.diff(com_prior(fine), n=2, axis=0) / G / fine.dt**2 + [0, 0, 1]
    centers, mass = human_segments(fine, slice(None))
    point_load = (np.diff(centers, n=2, axis=0) / (G * fine.dt**2) + [0, 0, 1]) * mass[None, :, None]
    np.testing.assert_allclose(point_load.sum(1), q, rtol=0, atol=2e-9)
    # Sagittal center of pressure of point masses. No segment spin or joint limits.
    cop = np.cross(centers[1:-1], point_load).sum(1)[:, 0] / q[:, 2]
    masks, _, _ = quality_pair(m)
    blocked = {k: int(masks[k + "_cut"][i] or not masks[k][i - 1 : i + 1].all()) for k in ("doc", "now")}
    return dict(
        take="smooth",
        profile=profile,
        cop_min_mm=float(cop.min() * 1000),
        cop_max_mm=float(cop.max() * 1000),
        at=i,
        **live(values, k),
        **blocked,
        min_normal=float(q[:, 2].min()),
        max_normal=float(q[:, 2].max()),
        friction=float(np.max(np.linalg.norm(q[:, :2], axis=1) / q[:, 2])),
    )


def replay(archive):
    for index, member in enumerate(members(archive).values()):
        m, _ = load(archive, member)
        if not (m.valid.all() and m.clock_valid.all()):
            raise ValueError("incomplete clock")
        ref = hint(m, 0)
        omitted = hint(m, 1)
        positions = sites_for(len(m.frames), index)
        yield dict(
            take=m.take,
            source=m.sha256,
            edges=len(ref["j"]),
            original=int(ref["original"].sum()),
            suggested=int((ref["extra"] & ~ref["original"]).sum()),
            cases=[dict(at=int(i), **live(omitted, int(i) - 2)) for i in positions],
        )
    yield counterexample()
    yield counterexample("erf")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    for record in replay(args.archive):
        print(json.dumps(record, allow_nan=False), flush=True)
