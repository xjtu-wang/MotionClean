"""A uses only original human kinematics. No object, scene, policy or outcome inputs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from .core import edge_mask, interval, ranges
from .ingest import Motion

LABELS = ("pass", "uncertain", "corrupt")
MODES = ("A0", "A1", "A2", "A3", "A4", "A4sim")


@dataclass(frozen=True)
class Thresholds:
    # Diagnostic initial values in SI units, not acceptance targets.
    jump_m: float = 0.10
    speed_m_s: float = 8.0
    prediction_m: float = 0.064
    local_step_rad: float = 1.1
    local_speed_rad_s: float = 28.0
    freeze_s: float = 0.074
    catchup_m: float = 0.024
    catchup_rad: float = 0.07
    drift_m: float = 0.065
    drift_s: float = 1.5
    foot_high_hint_m: float = 0.15
    foot_low_hint_m: float = 0.065
    pelvis_low_hint_m: float = 0.43

    def __post_init__(self):
        if any(not np.isfinite(x) or x <= 0 for x in asdict(self).values()):
            raise ValueError("expected finite positive quality thresholds")


def angle_step(q):
    """Shortest SO(3) arc, invariant to quaternion sign and Euler wraps."""
    a = q[:-1] / np.linalg.norm(q[:-1], axis=-1, keepdims=True)
    b = q[1:] / np.linalg.norm(q[1:], axis=-1, keepdims=True)
    return 2 * np.arccos(np.clip(np.abs(np.sum(a * b, axis=-1)), 0.0, 1.0))


def rotation_increment(q):
    """Log of conjugate(q[t-1]) * q[t], shortest arc."""
    a, b = q[:-1], q[1:]
    v = a[..., 3:] * b[..., :3] - b[..., 3:] * a[..., :3] - np.cross(a[..., :3], b[..., :3])
    w = np.sum(a * b, axis=-1, keepdims=True)
    r = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.sign(np.where(w == 0, 1, w)) * v * (2 * np.arctan2(r, np.abs(w)) / np.maximum(r, 1e-14))


def group(source, dt, activity):
    return f"{source}/{round(1 / dt)}Hz/{'fast' if activity > 2.5 else 'active' if activity > 1 else 'slow'}"


def _distance(x):
    return np.linalg.norm(x, axis=-1)


def _limb_distance(m, a, b):
    # Coarse proximity of non-adjacent bone samples. It cannot establish skin penetration.
    names = m.names

    def sample(side, options):
        ids = [names.index(side + k) for k in options if side + k in names]
        if len(ids) < 2:
            return None
        p, q = m.xyz[a:b, ids[0]], m.xyz[a:b, ids[1]]
        return p[:, None] + np.linspace(0, 1, 5)[None, :, None] * (q - p)[:, None]

    values = np.full(b - a, np.inf)
    for s, t in (("Left", "Right"), ("Right", "Left")):
        arm = sample(s, ["ForeArm", "Elbow", "Hand"])
        leg = sample(t, ["UpLeg", "Hip", "Leg", "Knee"])
        if arm is not None and leg is not None:
            values = np.minimum(values, _distance(arm[:, :, None] - leg[:, None, :]).min((1, 2)))
    values[~np.isfinite(values)] = np.nan
    return values


def features(m: Motion):
    n = len(m.frames)
    articulated = [
        i
        for i in m.human
        if any(c.endswith("rotation") for c in m.nodes[i].channels) and "Estimated" not in m.names[i]
    ]
    if not articulated:
        raise ValueError("no human rotation channels")
    k = len(articulated)
    root = m.xyz[:, m.root]
    feet = [
        i for i in m.human if "SoleHeel_Estimated" in m.names[i] or "SoleToe_Estimated" in m.names[i]
    ]
    feet = feet or [i for i in m.human if m.names[i].endswith(("Ankle_tip", "ToeBase_tip"))]
    f = dict(
        frame=m.frames,
        time=m.time,
        valid=m.valid,
        dt=np.array(m.dt),
        source=np.array(m.source),
        joint=np.array([m.names[j] for j in articulated]),
        hip=root.copy(),
    )
    for key in (
        "dt_step",
        "jump",
        "residual",
        "body_step",
        "sync",
        "prox",
        "height",
        "drift",
        "repeat",
        "jerk",
    ):
        f[key] = np.full(n, np.nan)
    f["angle"] = np.full((n, k), np.nan)
    f["local_residual"] = np.full((n, k), np.nan)
    f["vector"] = np.full((n, 3), np.nan)
    f["repeat_lags"] = np.full((n, 3), np.nan)
    f["clock_valid"] = m.clock_valid
    f["human_valid"] = m.human_valid
    for a, b in m.pieces():
        p = root[a:b]
        sl = slice(a + 1, b)
        d = np.diff(p, axis=0)
        f["vector"][sl] = d
        f["dt_step"][sl] = np.diff(m.time[a:b])
        f["jump"][sl] = _distance(d)
        f["residual"][a + 2 : b] = _distance(np.diff(d, axis=0))
        f["jerk"][a + 3 : b] = _distance(np.diff(d, n=2, axis=0)) / m.dt**3
        dx = np.diff(m.xyz[a:b, articulated], axis=0)
        f["body_step"][sl] = np.median(_distance(dx), axis=1)
        f["sync"][sl] = np.mean(
            _distance(dx - d[:, None]) < (0.008 + 0.3 * _distance(d))[:, None], axis=1
        )
        dq = rotation_increment(m.local[a:b, articulated])
        f["angle"][sl] = _distance(dq)
        f["local_residual"][a + 2 : b] = _distance(np.diff(dq, axis=0))
        f["prox"][a:b] = _limb_distance(m, a, b)
        # Low envelope difference is a drift warning. Walking uphill is an alternative.
        if feet:
            h = m.xyz[a:b, feet, 2].min(1)
            f["height"][a:b] = h
            w = max(2, round(0.3 / m.dt))
            if len(h) > 2 * w:
                from scipy.ndimage import percentile_filter

                env = percentile_filter(h, percentile=15, size=w, mode="nearest")
                half = max(w, round(0.75 / m.dt))
                if len(h) > 2 * half:
                    f["drift"][a + half : b - half] = env[2 * half :] - env[: -2 * half]
        # Compare root-relative poses at lags. Exact repeats alone are never a defect.
        rel = m.xyz[a:b, articulated] - p[:, None]
        for i, lag in enumerate((round(0.5 / m.dt), round(1 / m.dt), round(2 / m.dt))):
            if 0 < lag < len(rel):
                r = np.sqrt(np.mean((rel[lag:] - rel[:-lag]) ** 2, axis=(1, 2)))
                f["repeat_lags"][a + lag : b, i] = r
                f["repeat"][a + lag : b] = np.fmin(f["repeat"][a + lag : b], r)
    v = f["jump"] / f["dt_step"]
    f["activity"] = np.array(np.nanquantile(v, 0.95) if np.isfinite(v).any() else 0.0)
    f["group"] = np.array(group(m.source, m.dt, float(f["activity"])))
    return f


def calibration_row(split, parent, f):
    if split != "calibration":
        raise ValueError("A2/A4 may only fit calibration takes")

    def q(k):
        v = f[k]
        if v.ndim == 2:
            v = v[np.isfinite(v).all(1)].max(1)
        v = v[np.isfinite(v)]
        return float(np.quantile(v, 0.999)) if v.size else None

    return dict(
        split=split, group=str(f["group"]), parent=parent, residual=q("residual"), angle=q("angle")
    )


def fit_calibration(records, min_takes=3):
    groups = defaultdict(dict)
    for row in records:
        if row["split"] != "calibration":
            raise ValueError("non-calibration take")
        if row["residual"] is not None and row["angle"] is not None:
            groups[row["group"]][row["parent"]] = row
    result = {}
    for key, rows in groups.items():
        if len(rows) < min_takes:
            continue
        result[key] = dict(
            takes=sorted(rows),
            residual=float(np.clip(np.median([v["residual"] for v in rows.values()]) * 4, 0.025, 0.15)),
            angle=float(np.clip(np.median([v["angle"] for v in rows.values()]) * 3, 0.45, 1.8)),
        )
    return result


def height_hints(f, mask, thresholds, cuts=None):
    """Report offsets from a local low envelope. No measured surface, no mask changes."""
    hints = []
    for a, b in ranges(f["valid"] & (mask != 2), f["frame"], f["time"], float(f["dt"]), cuts):
        h = f["height"][a:b]
        if np.isfinite(h).sum() < 5:
            continue
        base = float(np.nanquantile(h, 0.10))
        hip = f["hip"][a:b, 2] - base
        for part, kind, value, t in (
            ("feet", "high_feet_or_flight", h - base, thresholds.foot_high_hint_m),
            ("feet", "low_feet_or_level_change", base - h, thresholds.foot_low_hint_m),
            ("pelvis", "low_root_or_floor_motion", -hip, -thresholds.pelvis_low_hint_m),
        ):
            for i, j in ranges(value > t):
                peak = i + int(np.argmax(value[i:j]))
                start, end = interval(f["frame"], a + i, a + j)
                hints.append(
                    dict(
                        start=start,
                        end=end,
                        peak=int(f["frame"][a + peak]),
                        part=part,
                        reason=kind,
                        low_envelope_m=base,
                        offset_m=float(hip[peak] if part == "pelvis" else h[peak] - base),
                        evidence=interval(f["frame"], a, b),
                        measured_floor=False,
                        authority="record",
                    )
                )
    return sorted(hints, key=lambda r: r["start"])


def intact_features(f, mask, cut_edges):
    """Rebuild window-dependent evidence independently on each usable piece.

    Raw one- and two-step deltas survive only when every operand is in this piece.
    The old v3 cache contains minimum repeat scores only. For that cache abstain
    until the longest lag is in the piece rather than borrowing outside poses.
    """
    from scipy.ndimage import percentile_filter

    dt = float(f["dt"])
    out = dict(f)
    valid = f["valid"] & (mask != 2)
    widths = dict(
        dt_step=1, jump=1, body_step=1, sync=1, vector=1, angle=1, residual=2, local_residual=2, jerk=3
    )
    for name in (*widths, "drift", "repeat"):
        out[name] = np.full_like(f[name], np.nan)
    if "repeat_lags" in f:
        out["repeat_lags"] = np.full_like(f["repeat_lags"], np.nan)
    w = max(2, round(0.30 / dt))
    half = max(w, round(0.75 / dt))
    for a, b in ranges(valid, f["frame"], f["time"], dt, cut_edges):
        for name, k in widths.items():
            out[name][a + k : b] = f[name][a + k : b]
        if b - a > 2 * half:
            h = f["height"][a:b]
            if np.isfinite(h).all():
                env = percentile_filter(h, percentile=15, size=w, mode="nearest")
                out["drift"][a + half : b - half] = env[2 * half :] - env[: -2 * half]
        if "repeat_lags" in f:
            for i, s in enumerate((0.5, 1.0, 2.0)):
                start = a + round(s / dt)
                out["repeat_lags"][start:b, i] = f["repeat_lags"][start:b, i]
            out["repeat"][a:b] = np.fmin.reduce(out["repeat_lags"][a:b], axis=1)
        else:
            start = a + round(2 / dt)
            out["repeat"][start:b] = f["repeat"][start:b]
    return out


def quality_scan(
    f, mode="A1", thresholds=Thresholds(), calibration=None, *, cut_edges=None, confirm_restart=True
):
    if mode not in MODES:
        raise ValueError(mode)
    t = thresholds
    frame = f["frame"]
    n = len(frame)
    mask = np.zeros(n, np.int8)
    events = []
    dt = float(f["dt"])
    cuts = edge_mask(frame, cut_edges).copy()
    cuts[1:] |= (np.diff(frame) != 1) | (np.diff(f["time"]) > 1.5 * dt)
    adaptive = mode in {"A2", "A4", "A4sim"}
    learned = (calibration or {}).get(str(f["group"])) if adaptive else None
    pred = learned["residual"] if learned else t.prediction_m
    rad = learned["angle"] if learned else t.local_step_rad

    def add(a, b, level, kind, part, score, peak=None, context=1, *, edge=False):
        if a >= b:
            return
        if edge:
            cuts[a] = True
        else:
            mask[a:b] = np.maximum(mask[a:b], level)
        start, end = interval(frame, a, b)
        lo, hi = int(frame[a]), int(frame[b - 1]) + 1
        for _ in range(context):
            left = a - (start - lo) - 1
            right = b + (hi - end)
            if (
                left >= 0
                and frame[left] == lo - 1
                and f["valid"][left]
                and (not cuts[left + 1] or (edge and left + 1 == a))
            ):
                lo -= 1
            if right < n and frame[right] == hi and f["valid"][right] and not cuts[right]:
                hi += 1
        events.append(
            dict(
                start=start,
                end=end,
                peak=int(frame[a if peak is None else peak]),
                evidence=[lo, hi],
                status=LABELS[level],
                action="cut"
                if edge
                else ("invalidate" if level == 2 else "review" if level else "hint"),
                reason=kind,
                part=str(part),
                score=float(score),
            )
        )

    for a, b in ranges(~f["valid"], frame):
        add(a, b, 2, "invalid_frame", "channels", b - a)
    for j in np.flatnonzero(np.diff(frame) > 1):
        lo, hi = int(frame[j]) + 1, int(frame[j + 1])
        events.append(
            dict(
                start=lo,
                end=hi,
                peak=lo,
                evidence=[lo - 1, hi + 1],
                status="corrupt",
                reason="missing_frames",
                action="missing",
                part="all",
                score=hi - lo,
            )
        )
    for j in np.flatnonzero((np.diff(f["time"]) > 1.5 * dt) & (np.diff(frame) == 1)):
        add(j + 1, j + 2, 2, "clock_gap", "clock", (f["time"][j + 1] - f["time"][j]) / dt, edge=True)

    if mode != "A0":
        source_cuts = cuts.copy()
        original = f
        for a, b in ranges(f["valid"], frame, f["time"], dt, cuts.copy()):
            if b - a < 2:
                add(a, b, 1, "insufficient_context", "all", 1)
                continue
            jump = f["jump"]
            angle = f["angle"]
            residual = f["residual"]
            sync = f["sync"]
            step = f["dt_step"]
            # Two opposite discontinuities with immediate recovery identify a single sample.
            candidate = (jump > t.jump_m) & (jump > t.speed_m_s * step) & (sync >= 0.65)
            skip = -1
            for j in np.flatnonzero(candidate[a + 1 : b]) + a + 1:
                if j == skip:
                    continue
                impulse = (
                    j + 1 < b
                    and candidate[j + 1]
                    and _distance(f["vector"][j] + f["vector"][j + 1]) < max(0.045, 0.35 * jump[j])
                )
                sharp = impulse or (np.isfinite(residual[j]) and residual[j] > pred)
                if impulse:
                    skip = j + 1
                corroborated = sharp and (not adaptive or learned is not None)
                add(
                    j,
                    j + 1,
                    2 if corroborated else 1,
                    "synchronous_pulse" if impulse else "synchronous_step",
                    "whole_body",
                    jump[j] / t.jump_m,
                    context=2,
                    edge=not impulse,
                )
        # Isolate independent one-joint failures after removing whole-body discontinuities.
        for a, b in ranges(f["valid"] & (mask != 2), frame, f["time"], dt, cuts.copy()):
            angle, step = f["angle"], f["dt_step"]
            large = (angle[a + 1 : b] > rad) & (
                angle[a + 1 : b] > t.local_speed_rad_s * step[a + 1 : b, None]
            )
            for joint in np.flatnonzero(large.any(0)):
                for i, k in ranges(large[:, joint]):
                    j = a + 1 + i
                    peak = j + int(np.argmax(angle[j : a + 1 + k, joint]))
                    isolated = np.sum(angle[peak] > 0.4 * angle[peak, joint]) == 1
                    impulsive = (
                        k - i == 2
                        and isolated
                        and f["local_residual"][j + 1, joint] > 1.8 * angle[j, joint]
                    )
                    level = (
                        2 if impulsive and angle[peak, joint] > 1.35 and (not adaptive or learned) else 1
                    )
                    add(
                        j,
                        j + 1 if impulsive else a + 1 + k,
                        level,
                        "local_rotation",
                        f["joint"][joint],
                        angle[peak, joint] / rad,
                        j if impulsive else peak,
                        2,
                        edge=bool(k - i == 1 and isolated and angle[peak, joint] > 1.35),
                    )

        if cuts.any() or (mask == 2).any():
            f = intact_features(f, mask, cuts)
        for a, b in ranges(f["valid"] & (mask != 2), frame, f["time"], dt, cuts):
            angle = f["angle"]
            residual = f["residual"][a:b]
            suspicious = (residual > pred) & (f["jump"][a:b] > 0.025)
            for i, k in ranges(suspicious):
                j = i + int(np.argmax(residual[i:k]))
                add(a + i, a + k, 1, "prediction_residual", "root", residual[j] / pred, a + j, 2)
            # Exact repeats require a subsequent catch-up and independent prior motion.
            # A catch-up can itself cause a cut. Admit the raw release increment as
            # evidence about the preceding exact repeats, never in a derivative.
            release_at_cut = b < n and cuts[b] and not source_cuts[b] and mask[b] != 2 and f["valid"][b]
            stop = b + int(release_at_cut)
            moving = np.c_[original["body_step"][a + 1 : stop], original["angle"][a + 1 : stop]]
            duration = max(2, round(t.freeze_s / dt))
            for ch in np.flatnonzero((moving < 1e-7).sum(0) >= duration):
                if not len(moving) or (ch and np.max(moving[:, ch]) < t.catchup_rad):
                    continue
                for lo, hi in ranges(moving[:, ch] < 1e-7):
                    if hi - lo < duration or hi >= len(moving) or lo == 0:
                        continue
                    baseline = np.median(moving[max(0, lo - duration) : lo, ch])
                    release = moving[hi, ch]
                    limit = t.catchup_rad if ch else t.catchup_m
                    if baseline > 1e-6 and release > max(4 * baseline, limit):
                        # A held limb can simply start moving again. Verify that
                        # the release is also exceptional relative to the next
                        # intact one-sided motion. Do not fit across the release.
                        j = a + 1 + hi
                        last = j + 1
                        while (
                            last < min(n, j + 1 + max(3, round(0.04 / dt)))
                            and not cuts[last]
                            and mask[last] != 2
                            and original["valid"][last]
                        ):
                            last += 1
                        seq = (
                            original["angle"][j + 1 : last, ch - 1]
                            if ch
                            else original["body_step"][j + 1 : last]
                        )
                        after = (
                            float(np.median(seq)) if len(seq) >= 3 and np.isfinite(seq).all() else None
                        )
                        ordinary = bool(confirm_restart and after is not None and release <= 2.0 * after)
                        add(
                            a + 1 + lo,
                            a + 1 + hi,
                            0 if ordinary else 1,
                            "natural_restart_possible" if ordinary else "freeze_catchup",
                            f["joint"][ch - 1] if ch else "whole_body",
                            release / limit,
                            a + hi,
                        )
                        events[-1].update(
                            release_step=float(release),
                            following_median=after,
                            following_span=interval(frame, j, last),
                        )
                        if a + 1 + hi == b and release_at_cut:
                            events[-1]["evidence"][1] = int(frame[b]) + 1
            for i, k in ranges(f["prox"][a:b] < 0.022):
                add(
                    a + i,
                    a + k,
                    1,
                    "limb_proximity_no_mesh",
                    "arm_thigh",
                    0.022 / max(0.001, np.min(f["prox"][a + i : a + k])),
                )
            # Neither an estimated floor nor repetition can turn a pass into corrupt.
            if mode in ("A3", "A4", "A4sim"):
                for i, k in ranges(np.abs(f["drift"][a:b]) > t.drift_m):
                    if (k - i) * dt >= t.drift_s * 0.35:
                        add(
                            a + i,
                            a + k,
                            1,
                            "slow_drift_or_slope",
                            "height",
                            np.max(np.abs(f["drift"][a + i : a + k])) / t.drift_m,
                        )
            if mode == "A4sim":
                for i, k in ranges(f["repeat"][a:b] < 0.001):
                    if (k - i) * dt > 0.2:
                        add(a + i, a + k, 0, "repetition_only", "pose", (k - i) * dt)
    # Merge duplicate channels for the same freeze without deleting their names.
    unique = {}
    for e in events:
        k = (e["start"], e["end"], e["reason"])
        if e["reason"] == "freeze_catchup" and k in unique:
            first = unique[k]
            first["part"] += "," + e["part"]
            first["score"] = max(e["score"], first["score"])
        else:
            unique[k if e["reason"] == "freeze_catchup" else (*k, e["part"])] = e
    events = list(unique.values())
    events.sort(key=lambda e: (e["start"], e["end"], e["reason"]))
    records = []
    for code, label in enumerate(LABELS):
        for a, b in ranges(mask == code, frame, f["time"], dt, cuts):
            start, end = interval(frame, a, b)
            hits = [e for e in events if e["start"] < end and e["end"] > start and e["action"] != "cut"]
            records.append(
                dict(
                    start=start,
                    end=end,
                    status=label,
                    reasons=sorted({e["reason"] for e in hits}),
                    parts=sorted({e["part"] for e in hits}),
                    evidence=[e["evidence"] for e in hits],
                )
            )
    for e in events:
        if e["reason"] == "missing_frames":
            records.append(
                dict(
                    start=e["start"],
                    end=e["end"],
                    status="corrupt",
                    reasons=[e["reason"]],
                    parts=["all"],
                    evidence=[e["evidence"]],
                )
            )
    hints = height_hints(f, mask, t, cuts) if mode != "A0" else []
    return dict(
        mask=mask,
        invalid_frames=frame[mask == 2].tolist(),
        cut_edges=frame[cuts].tolist(),
        review_intervals=[(e["start"], e["end"]) for e in records if e["status"] == "uncertain"],
        quality_hints=hints + [e for e in events if e["action"] == "hint"],
        quality_intervals=sorted(records, key=lambda r: r["start"]),
        events=events,
        hints=hints,
        mode=mode,
        thresholds=asdict(t),
        calibration_group=str(f["group"]),
        adaptive_active=bool(learned),
        confirm_restart=confirm_restart,
        effective_pred_m=pred,
        effective_rad=rad,
    )
