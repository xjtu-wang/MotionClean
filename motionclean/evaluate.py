"""Blind labels and injection keys belong to a separate evaluator, never the scanners."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .core import count, union
from .ingest import Motion, basis

FAULTS = (
    "pulse",
    "step",
    "drop1",
    "drop3",
    "drop6",
    "freeze100",
    "freeze300",
    "local_freeze",
    "drift",
    "wrist",
    "knee",
)
HIDDEN = tuple(f"{kind}{n}" for kind in ("hidden", "fill") for n in (1, 3, 6))


def interpolate_pose(out, start, end):
    """Interpolate local translations and shortest-arc rotations, then rerun FK."""
    from scipy.spatial.transform import Slerp

    ids = [start - 1, end]
    alpha = np.arange(1, end - start + 1) / (end - start + 1)
    for i, node in enumerate(out.nodes):
        p = node.parent
        vel = out.xyz[ids, i]
        base = basis(out.up)
        pos = 0.0
        if p >= 0:
            vel = np.einsum("nij,ni->nj", out.world[ids, p], vel - out.xyz[ids, p])
            base = out.world[start:end, p]
            pos = out.xyz[start:end, p]
        else:
            vel = vel @ base
        local = Slerp([0, 1], Rotation.from_quat(out.local[ids, i]))(alpha)
        out.local[start:end, i] = local.as_quat()
        out.world[start:end, i] = base @ local.as_matrix()
        x = vel[0] + alpha[:, None] * (vel[1] - vel[0])
        out.xyz[start:end, i] = pos + (base @ x[..., None])[..., 0]


def inject(m: Motion, kind: str, seed: int, start=None, severity=1.0):
    """Exactly one perturbation on a new trajectory. Ground truth stays outside Motion."""
    if kind not in FAULTS + HIDDEN or not 0 < severity <= 2:
        raise ValueError("invalid fault")
    if not m.valid.all() or (np.diff(m.frames) != 1).any():
        raise ValueError("injections require contiguous, readable originals")
    rng = np.random.default_rng(seed)
    margin = max(2, round(0.15 / m.dt))
    fault_len = 1
    if kind.startswith("freeze") or kind == "local_freeze":
        fault_len = max(2, round((0.3 if kind in ("freeze300", "local_freeze") else 0.1) / m.dt))
    if kind.startswith(("drop", "hidden", "fill")):
        fault_len = int(kind[-1])
    if kind == "drift":
        fault_len = min(len(m.frames) - max(margin, start or margin) - margin - 1, round(3 / m.dt))
    if fault_len < 1 or len(m.frames) <= fault_len + margin * 2:
        raise ValueError("too short for fault and context")
    j = int(start if start is not None else rng.integers(margin, len(m.frames) - margin - fault_len))
    b = j + fault_len
    if j < 1 or b >= len(m.frames):
        raise ValueError("injection outside available context")
    out = m.select(slice(None))
    human = m.human
    part = "all"
    amplitude = None
    unit = None
    if kind.startswith(("drop", "hidden")):
        out = m.select(np.r_[0:j, b : len(m.frames)])
        if kind.startswith("hidden"):
            # Neither frame IDs, timestamps nor a side channel reveal the deleted samples.
            size = len(out.frames)
            out = replace(
                out,
                frames=m.frames[:size].copy(),
                time=m.time[0] + np.arange(size) * m.dt,
                clock="nominal_frame_time",
            )
    elif kind.startswith("fill"):
        interpolate_pose(out, j, b)
    elif kind in ("step", "pulse"):
        end = j + 1 if kind == "pulse" else len(m.frames)
        amplitude, unit = 0.27 * severity, "m"
        out.xyz[j:end, human, 1] += amplitude
    elif kind in ("freeze100", "freeze300"):
        for key in ("xyz", "local", "world"):
            arr = getattr(out, key)
            arr[j:b, human] = arr[j - 1, human]
    elif kind == "drift":
        amplitude, unit = 0.24 * severity, "m"
        out.xyz[j:b, human, 2] += np.linspace(0, amplitude, fault_len)[:, None]
        out.xyz[b:, human, 2] += amplitude
    else:
        options = ["LeftHand"] if kind == "wrist" else ["LeftKnee", "LeftLeg"]
        part = next(k for k in options if k in m.names)
        i = m.names.index(part)
        parent = m.nodes[i].parent
        branch = m.subtree(i)
        prior = Rotation.from_quat(m.local[j:b, i])
        if kind == "local_freeze":
            new = Rotation.from_quat(np.broadcast_to(m.local[j - 1, i], (b - j, 4)))
        else:
            amplitude, unit = 2.2 * severity, "rad"
            new = prior * Rotation.from_rotvec([amplitude, 0, 0])
        out.local[j:b, i] = new.as_quat()
        R = m.world[j:b, parent] @ new.as_matrix() @ np.swapaxes(m.world[j:b, i], -1, -2)
        out.world[j:b, branch] = R[:, None] @ m.world[j:b, branch]
        center = m.xyz[j:b, i, None, :]
        out.xyz[j:b, branch] = center + (m.xyz[j:b, branch] - center) @ R.transpose(0, 2, 1)
    # A permanent step is scored at the discontinuity, not all subsequent translated samples.
    key = dict(
        kind=kind,
        source=m.source,
        parent_take=m.parent_take,
        sha256=m.sha256,
        seed=seed,
        severity=severity,
        part=part,
        amplitude=amplitude,
        unit=unit,
        start=int(m.frames[j]),
        end=int(m.frames[j] + 1 if kind.startswith("hidden") else m.frames[b]),
        deleted_source_interval=[int(m.frames[j]), int(m.frames[b])]
        if kind in HIDDEN or kind.startswith("drop")
        else None,
        peak=int(m.frames[j]),
        affected_end=int(m.frames[-1]) + 1 if kind in ("step", "drift") else int(m.frames[b]),
        samples=fault_len,
        start_s=float(m.time[j]),
        seconds=float(m.time[b] - m.time[j]),
        dt=m.dt,
        action="cut"
        if kind == "step" or kind.startswith("hidden")
        else ("missing" if kind.startswith("drop") else "invalidate"),
        matching="peak"
        if kind in ("pulse", "wrist", "knee", "step") or kind.startswith("hidden")
        else "iou",
    )
    return replace(out, raw=None), key


def match_events(truth, predicted, dt, tolerance=0.05, min_iou=0.5):
    """Maximise number of eligible matches first, overlap/proximity second."""
    if tolerance < 0 or not 0 < min_iou <= 1:
        raise ValueError("invalid matching thresholds")
    score = np.zeros((len(truth), len(predicted)))
    for i, t in enumerate(truth):
        for j, p in enumerate(predicted):
            if t.get("matching") == "peak":
                d = abs(t["peak"] - p["peak"]) * dt
                if d > tolerance + 1e-10:
                    continue
                s = 1 - d / max(1e-12, tolerance)
            else:
                shared = max(0, min(t["end"], p["end"]) - max(t["start"], p["start"]))
                s = shared / (max(t["end"], p["end"]) - min(t["start"], p["start"]))
                if s < min_iou:
                    continue
            score[i, j] = 1 + min(score.shape) + s
    ii, jj = linear_sum_assignment(-score)
    return [(int(i), int(j)) for i, j in zip(ii, jj) if score[i, j] > 0]


def overlap(a, b):
    return sum(max(0, min(j, v) - max(i, u)) for i, j in union(a) for u, v in union(b))


def unsafe_centers(events, limits, guard):
    """Center c uses [c-H-D,c+F+D]. Never count centers outside the original source."""
    before, after = guard
    lo, hi = limits[0] + after, limits[1] - before
    blocked = []
    for r in events:
        start = max(lo, r["start"] - before)
        end = min(hi, (r["start"] if r.get("action") == "cut" else r["end"]) + after)
        if start < end:
            blocked.append((start, end))
    return union(blocked)


def center_cost(truth, predicted, limits, guard):
    bad = unsafe_centers(truth, limits, guard)
    lost = unsafe_centers(predicted, limits, guard)
    common = overlap(bad, lost)
    n = max(0, limits[1] - limits[0] - sum(guard))
    return dict(
        base_centers=n,
        required_blocked=count(bad),
        usable_centers=n - count(lost),
        unsafe_centers=count(bad) - common,
        excess_lost_centers=count(lost) - common,
    )


def event_metrics(truth, predicted, limits, dt, guard=(0, 0), tolerance=0.05, min_iou=0.5):
    a, b = limits
    true = [(t["start"], t["end"]) for t in truth]
    est = [(max(a, r["start"] - guard[0]), min(b, r["end"] + guard[1])) for r in predicted]
    matched = match_events(truth, predicted, dt, tolerance, min_iou)
    normal = b - a - count(true)
    found = overlap(true, est)
    return dict(
        **center_cost(truth, predicted, limits, guard),
        event_count=len(truth),
        matches=len(matched),
        recall=len(matched) / len(truth) if truth else None,
        missed_s=(count(true) - found) * dt,
        normal_s=normal * dt,
        normal_lost_s=(count(est) - found) * dt,
        false_alarms=len(predicted) - len(matched),
        false_alarms_h=(len(predicted) - len(matched)) * 3600 / (normal * dt) if normal else None,
    )


def routing_metrics(truth, decisions, seconds):
    """None denotes missing labels. Unassessed inputs remain in totals."""
    truth = np.asarray(truth, object)
    d = np.asarray(decisions, object)
    w = np.broadcast_to(np.asarray(seconds, float), d.shape)
    if truth.shape != d.shape or (w < 0).any() or not np.isfinite(w).all():
        raise ValueError("unaligned durations")
    if not set(d).issubset({"flat", "reject", "review", "unassessed"}):
        raise ValueError("unknown decision")
    if not set(truth).issubset({"dependent", "flat", None}):
        raise ValueError("unknown ground truth")

    def ratio(num, den):
        return float(w[num & den].sum() / w[den].sum()) if w[den].sum() > 0 else None

    flat = truth == "flat"
    dep = truth == "dependent"
    return dict(
        R=ratio(d == "flat", dep),
        F=ratio(d == "reject", flat),
        U=ratio(np.isin(d, ["review", "unassessed"]), np.ones(len(w), bool)),
        pollution=ratio(dep, (d == "flat") & (flat | dep)),
        flat_confirmed_s=w[flat].sum(),
        dependent_confirmed_s=w[dep].sum(),
        missing_labels_s=w[~(flat | dep)].sum(),
        unlabeled_flat_output_s=w[(d == "flat") & ~(flat | dep)].sum(),
        durations_s={k: w[d == k].sum() for k in ("flat", "reject", "review", "unassessed")},
    )
