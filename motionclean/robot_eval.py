"""Independent downstream contract for source-aligned targets, actual robot FK and loads."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .core import digest, ranges, read, summary, write
from .inventory import load_arrays


@dataclass(frozen=True)
class RobotConfig:
    robot: str
    robot_sha256: str
    solver: str
    parameters_sha256: str
    initialization: str
    target_convention: str
    scale: float
    source_sha256: str
    policy: str | None = None

    def __post_init__(self):
        if (
            not np.isfinite(self.scale)
            or self.scale <= 0
            or any(not x for k, x in asdict(self).items() if k != "policy")
        ):
            raise ValueError("incomplete frozen configuration")


def align(times, source, tolerance):
    """One-to-one nearest timestamps only. Missing frames are gaps, never interpolated."""
    times = np.asarray(times)
    source = np.asarray(source)
    if tolerance < 0 or any(
        a.ndim != 1 or not len(a) or not np.isfinite(a).all() or np.any(np.diff(a) <= 0)
        for a in (times, source)
    ):
        raise ValueError("invalid clocks")
    idx = np.searchsorted(times, source).clip(0, len(times) - 1)
    before = np.maximum(0, idx - 1)
    idx = np.where(np.abs(times[before] - source) < np.abs(times[idx] - source), before, idx)
    ok = np.abs(times[idx] - source) <= tolerance + 1e-10
    if len(np.unique(idx[ok])) != ok.sum():
        raise ValueError("ambiguous many-to-one pairing")
    return idx, ok


def _orientation(q1, q2):
    if q1.shape != q2.shape or q1.shape[-1] != 4:
        raise ValueError("expected xyzw quaternion pairs")
    d = np.linalg.norm(q1, axis=-1) * np.linalg.norm(q2, axis=-1)
    if (d < 1e-9).any():
        raise ValueError("zero quaternion")
    return np.rad2deg(2 * np.arccos(np.clip(np.abs(np.sum(q1 * q2, axis=-1) / d), 0, 1)))


def _joint_violations(q, low, high):
    return np.maximum(np.maximum(np.asarray(low) - q, q - np.asarray(high)), 0.0)


def aligned(source, target, robot, tolerance):
    for key in ("frame", "time", "xyz"):
        if key not in source:
            raise ValueError("missing source track")
    t = source["time"]
    if np.any(np.diff(source["frame"]) <= 0) or len(source["frame"]) != len(t):
        raise ValueError("invalid source frames")
    if source["xyz"].ndim != 3 or source["xyz"].shape[0] != len(t) or source["xyz"].shape[-1] != 3:
        raise ValueError("invalid human source shape")
    ti, tok = align(target["time"], t, tolerance)
    ri, rok = align(robot["time"], t, tolerance)
    if not np.array_equal(target["names"], robot["names"]) or len(set(target["names"])) != len(
        target["names"]
    ):
        raise ValueError("different target definitions")
    if str(robot.get("kind", "")) != "robot_fk" or str(target.get("kind", "")) != "target":
        raise ValueError("require a target and actual FK stream")
    for data in (target, robot):
        if data["xyz"].shape != (len(data["time"]), len(data["names"]), 3):
            raise ValueError("end-effector dimensions disagree")
    return ti, ri, tok & rok


def evaluate_track(source, target, robot, config, tolerance=0.001, subset=None, *, point_mask=None):
    for data in (source, target, robot):
        if "source_sha256" in data and str(data["source_sha256"]) != config.source_sha256:
            raise ValueError("source reference mismatch")
    ti, ri, valid = aligned(source, target, robot, tolerance)
    if subset is not None:
        valid &= subset
    t = source["time"]
    indices = np.flatnonzero(valid)
    i, j = ti[valid], ri[valid]
    time = t[valid]
    target_xyz, robot_xyz = target["xyz"][i], robot["xyz"][j]
    visible = np.isfinite(target_xyz).all(2) & np.isfinite(robot_xyz).all(2)
    if point_mask is not None:
        visible &= point_mask[valid]
    target_xyz = np.where(visible[:, :, None], target_xyz, np.nan)
    robot_xyz = np.where(visible[:, :, None], robot_xyz, np.nan)
    error = np.linalg.norm(robot_xyz - target_xyz, axis=2)
    metrics = dict(position_m=summary(error, time))
    for key in (
        "orientation_deg",
        "stance_drift_m",
        "penetration_m",
        "collision_depth_m",
        "joint_limit_rad",
        "joint_speed_excess_rad_s",
        "joint_torque_excess_Nm",
        "contact_mismatch",
        "contact_switch_error_s",
        "target_mapping_error_m",
    ):
        metrics[key] = None
    if "quat" in target and "quat" in robot:
        metrics["orientation_deg"] = summary(
            np.where(visible, _orientation(target["quat"][i], robot["quat"][j]), np.nan), time
        )
    if "expected_target" in source:
        metrics["target_mapping_error_m"] = summary(
            np.linalg.norm(target_xyz - source["expected_target"][valid], axis=-1), time
        )
    if "stance" in target:
        stance = target["stance"][i].astype(bool)
        drift = np.full(stance.shape, np.nan)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
        switch = []
        for k in range(stance.shape[1]):
            for a, b in ranges(stance[:, k] & visible[:, k], source["frame"][valid], time, dt):
                drift[a:b, k] = np.linalg.norm(robot_xyz[a:b, k] - robot_xyz[a, k], axis=-1)
            if "contact" in robot:
                from scipy.optimize import linear_sum_assignment

                for lo, hi in ranges(visible[:, k], source["frame"][valid], time, dt):
                    for direction in (1, -1):
                        goal = time[lo + 1 : hi][np.diff(stance[lo:hi, k].astype(int)) == direction]
                        obs = time[lo + 1 : hi][
                            np.diff(robot["contact"][j[lo:hi], k].astype(int)) == direction
                        ]
                        cost = np.abs(goal[:, None] - obs[None, :])
                        r, c = linear_sum_assignment(cost)
                        switch.extend(zip(goal[r], cost[r, c]))
        metrics["stance_drift_m"] = summary(drift, time)
        if "contact" in robot:
            metrics["contact_mismatch"] = summary(
                np.where(visible, stance != robot["contact"][j].astype(bool), np.nan), time
            )
            metrics["contact_switch_error_s"] = summary([v for _, v in switch], [s for s, _ in switch])
    if "sole_z" in robot and "floor_z" in target:
        floor = target["floor_z"][i]
        sole = robot["sole_z"][j]
        if floor.ndim == 1 and sole.ndim == 2:
            floor = floor[:, None]
        metrics["penetration_m"] = summary(np.maximum(0.0, floor - sole), time)
    if "collision_depth" in robot:
        metrics["collision_depth_m"] = summary(robot["collision_depth"][j], time)
    if {"q", "qmin", "qmax"} <= robot.keys():
        metrics["joint_limit_rad"] = summary(
            _joint_violations(robot["q"][j], robot["qmin"], robot["qmax"]), time
        )
    for sig, limit, key in (
        ("qd", "vmax", "joint_speed_excess_rad_s"),
        ("tau", "taumax", "joint_torque_excess_Nm"),
    ):
        if sig in robot and limit in robot:
            metrics[key] = summary(np.maximum(0.0, np.abs(robot[sig][j]) - robot[limit]), time)
    return dict(
        config=asdict(config),
        source_n=len(t),
        paired_n=len(indices),
        paired_points=int(visible.sum()),
        missing_points=int((~visible).sum()),
        paired_source_frames=source["frame"][indices],
        missing_or_excluded_n=len(t) - len(indices),
        metrics=metrics,
        status="passed" if len(indices) and visible.all() else "insufficient_labels",
        notes="Metric computation only. No robot acceptance or policy success implied.",
    )


def common_interior(source, full, cut, config, other_config, guard_frames, tolerance=0.001):
    if config != other_config:
        raise ValueError("unmatched robot, scaling, initialization or target convention")
    if guard_frames < 0:
        raise ValueError("negative boundary guard")
    at, ar, a = aligned(source, *full, tolerance)
    bt, br, b = aligned(source, *cut, tolerance)
    if not np.array_equal(full[0]["names"], cut[0]["names"]):
        raise ValueError("unmatched target names across runs")
    common = a & b

    def points(pair, ti, ri):
        both = np.isfinite(pair[0]["xyz"][ti]).all(2) & np.isfinite(pair[1]["xyz"][ri]).all(2)
        for data, idx in zip(pair, (ti, ri)):
            if "quat" in data:
                both &= np.isfinite(data["quat"][idx]).all(2)
        return both

    pa, pb = points(full, at, ar), points(cut, bt, br)
    valid = pa & pb
    drift = np.linalg.norm(full[0]["xyz"][at] - cut[0]["xyz"][bt], axis=-1)
    if ("quat" in full[0]) != ("quat" in cut[0]):
        raise ValueError("different target orientation definitions")
    changed = drift > 1e-7
    if "quat" in full[0]:
        changed |= _orientation(full[0]["quat"][at], cut[0]["quat"][bt]) > 1e-4
    valid &= ~changed
    inside = np.zeros_like(common)
    dt = float(np.median(np.diff(source["time"]))) if len(common) > 1 else 1
    for i, j in ranges(common, source["frame"], source["time"], dt):
        if j - i > 2 * guard_frames:
            inside[i + guard_frames : j - guard_frames] = True
    result = dict(
        clock_coverage=dict(
            source_n=len(a),
            full_only=int((a & ~b).sum()),
            cut_only=int((b & ~a).sum()),
            both=int(common.sum()),
            neither=int((~a & ~b).sum()),
        )
    )
    for part, keep in (("common_interior", inside), ("boundary", common & ~inside)):
        result[part] = {
            run: evaluate_track(source, *tracks, config, tolerance, keep, point_mask=valid)
            for run, tracks in (("full", full), ("cut", cut))
        }
        result[part]["coverage"] = dict(
            target_drift_m=summary(drift[keep], source["time"][keep]),
            target_changed=int(changed[keep].sum()),
            full_only=int((pa & ~pb)[keep].sum()),
            cut_only=int((pb & ~pa)[keep].sum()),
            neither=int((~pb & ~pa)[keep].sum()),
            matched_points=int(valid[keep].sum()),
        )
    return result


def attribute(source_ok, target_ok, robot_ok, boundary_only=False, policy_ok=None):
    if source_ok is False:
        return "source_evidence_first"
    if source_ok is not True:
        return "unresolved"
    if boundary_only:
        return "initialization_or_future_reference"
    if target_ok is False:
        return "axis_or_scale"
    if target_ok is not True:
        return "unresolved"
    if robot_ok is False:
        return "morphology_or_solver"
    if robot_ok is True and policy_ok is False:
        return "controller_or_termination"
    return "no_localized_failure" if robot_ok is True else "unresolved"


def missing(meta):
    return dict(
        id=meta["id"],
        source_sha256=meta["sha256"],
        status="missing_data",
        robot=None,
        metrics=None,
        retarget_success=None,
        attribution="unresolved",
        reason="No project robot, FK or retargeting entry point",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "robot", "config", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--cut-target", type=Path)
    p.add_argument("--cut-robot", type=Path)
    p.add_argument("--cut-config", type=Path)
    p.add_argument("--guard-frames", type=int)
    p.add_argument("--replay", type=Path)
    p.add_argument("--diagnosis", type=Path, help="external factual flags for root cause attribution")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    cfg = RobotConfig(**read(a.config))
    track = load_arrays(a.source)
    if str(track["source_sha256"]) != cfg.source_sha256:
        p.error("source reference mismatch")
    full = load_arrays(a.target), load_arrays(a.robot)
    result = evaluate_track(track, *full, cfg)
    result["inputs"] = {k: digest(getattr(a, k)) for k in ("source", "target", "robot", "config")}
    if a.cut_target or a.cut_robot or a.cut_config or a.guard_frames is not None:
        if a.cut_target is None or a.cut_robot is None or a.cut_config is None or a.guard_frames is None:
            p.error("supply both cut tracks, their configuration and an explicit guard")
        cut = load_arrays(a.cut_target), load_arrays(a.cut_robot)
        cut_cfg = RobotConfig(**read(a.cut_config))
        result["paired"] = common_interior(track, full, cut, cfg, cut_cfg, a.guard_frames)
        result["inputs"].update(
            cut_target=digest(a.cut_target),
            cut_robot=digest(a.cut_robot),
            cut_config=digest(a.cut_config),
        )
    if a.replay:
        from .render import triplet

        triplet(track, *full, a.replay)
        result["replay_sha256"] = digest(a.replay)
    if a.diagnosis:
        result["attribution"] = attribute(**read(a.diagnosis))
        result["inputs"]["diagnosis"] = digest(a.diagnosis)
    else:
        result["attribution"] = "unresolved"
    write(a.out, result)
