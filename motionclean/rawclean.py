"""Reconstruction of the documented Rawclean BVH rules, with individually ablatable modules.

No historical executable, body meshes or dataset-specific fit logs are required
or implied. Controlled variants only propose candidate views.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

from .core import interval, ranges
from .kinematics import (
    ARMS,
    BONES,
    com_prior,
    cosine,
    landmark_ids,
    length_scale,
    norm,
    parabola,
    segment_distance,
    sole_pairs,
)
from .quality_extras import constant_rotation_run, pulse_residual, recurring_edge
from .quality_scan import LABELS, features, intact_features, quality_scan, rotation_increment
from .tempo import pose_channels, survey, tempo_run

MODULES = (
    "pulse",
    "jump",
    "repeat",
    "jitter",
    "twist",
    "bone",
    "sync",
    "pace",
    "proximity",
    "floor",
    "slip",
    "penetration",
    "hover",
)
SUPPLEMENT = ("vote", "scale3", "scale5")
SURFACE = ("floor", "slip", "penetration", "hover")
ACTIONS = {"invalidate": 2, "missing": 2, "review": 1, "cut": 0, "hint": 0}


@dataclass
class Ledger:
    motion: object
    events: list
    bounds: tuple[int, int] | None = None

    def emit(self, a, b, module, kind, action, part, score, peak=None, context=1, **diagnostics):
        frames = self.motion.frames
        if a >= b or not np.isfinite(score):
            return
        start, end = interval(frames, a, b)
        lo, hi = self.bounds or (0, len(frames))
        left, right = a, b
        for _ in range(context):
            if (
                left > lo
                and frames[left] - frames[left - 1] == 1
                and self.motion.time[left] - self.motion.time[left - 1] <= 1.5 * self.motion.dt
                and self.motion.valid[left - 1]
            ):
                left -= 1
            if (
                right < hi
                and frames[right] - frames[right - 1] == 1
                and self.motion.time[right] - self.motion.time[right - 1] <= 1.5 * self.motion.dt
                and self.motion.valid[right]
            ):
                right += 1
        self.events.append(
            dict(
                start=start,
                end=end,
                peak=int(frames[a if peak is None else peak]),
                module=module,
                reason=kind,
                action=action,
                part=str(part),
                score=float(score),
                status="corrupt" if action == "cut" else LABELS[ACTIONS[action]],
                evidence=interval(frames, left, right),
                **diagnostics,
            )
        )

    def runs(self, signal, start, module, kind, action, part, values, minimum=1, context=1, **extras):
        for a, b in ranges(signal):
            if b - a < minimum:
                continue
            j = a + int(np.argmax(values[a:b]))
            self.emit(
                a + start, b + start, module, kind, action, part, values[j], start + j, context, **extras
            )


def _parts(names, hits):
    return ",".join(names[hits].tolist())


def _steps(ledger, a, dx, names, unit, scale, threshold):
    dt = ledger.motion.dt
    v = norm(dx)
    distance = unit == "m"
    rate = 60 * dt
    size = scale if distance else np.pi / 180
    peak_floor = (0.01056 if distance else 13.86) * size * rate * threshold
    jump_floor = (0.02304 if distance else 20.16) * size * rate * threshold
    pulse = np.zeros_like(v, dtype=bool)
    # Pulse at pose j uses both adjacent edges and both outside increments.
    x, y = v[1:-2], v[2:-1]
    small = np.minimum(x, y)
    large = np.maximum(x, y)
    rest = np.maximum(v[:-3], v[3:])
    opposite = -cosine(dx[1:-2], dx[2:-1])
    recovery = norm(dx[1:-2] + dx[2:-1])
    hit = (
        (small >= peak_floor) & (opposite >= 0.83) & (recovery <= 0.55 * large) & (rest <= 0.55 * small)
    )
    pulse[1:-2] |= hit
    pulse[2:-1] |= hit
    for k in np.flatnonzero(hit.any(1)):
        j = a + k + 2
        ledger.emit(
            j,
            j + 1,
            "pulse",
            "return_" + unit,
            "invalidate",
            _parts(names, hit[k]),
            small[k, hit[k]].max() / peak_floor,
            context=2,
            reverse_cosine=float(opposite[k, hit[k]].min()),
        )
    neighbor = np.maximum(v[:-2], v[2:])
    bound = (
        2.376 * (neighbor + 0.002 * scale * rate)
        if distance
        else 0.72 * (np.deg2rad(5) * rate + 3 * neighbor)
    )
    required = np.maximum(jump_floor, bound)
    jumps = (v[1:-1] >= required) & ~pulse[1:-1]
    for k in np.flatnonzero(jumps.any(1)):
        j = a + k + 2
        ledger.emit(
            j,
            j + 1,
            "jump",
            "step_" + unit,
            "cut",
            _parts(names, jumps[k]),
            (v[k + 1, jumps[k]] / required[k, jumps[k]]).max(),
            context=2,
        )
    out = np.zeros(len(v) + 1)
    out[2:-1] = (v[1:-1] / required).max(1)
    return out


def _duplicates(ledger, a, b, xyz, scale):
    m = ledger.motion
    if m.raw is not None:
        cols = []
        k = 0
        human = set(m.human)
        for i, node in enumerate(m.nodes):
            if i in human or i == 0:
                cols.extend(range(k, k + len(node.channels)))
            k += len(node.channels)
        x = m.raw[a:b, cols]
        same = (x[1:] == x[:-1]).all(1)
        kind = "identical_channels"
    else:
        q = m.local[a:b, m.human]
        p = m.xyz[a:b, m.human]
        same = (p[1:] == p[:-1]).all((1, 2)) & (
            (q[1:] == q[:-1]).all(2) | (q[1:] == -q[:-1]).all(2)
        ).all(1)
        kind = "identical_human_pose"
    speed = norm(np.diff(xyz, axis=0)).max(1) / m.dt
    for i, j in ranges(same):
        if (j - i) * m.dt < 0.05 - 1e-10:
            continue
        sides = [speed[i - 1] if i > 0 else 0.0, speed[j] if j < len(speed) else 0.0]
        action = "invalidate" if min(sides) > 0.12 * scale and max(sides) > 0.4 * scale else "review"
        h = max(3, round(0.04 / m.dt))
        after = speed[j + 1 : j + 1 + h]
        ledger.emit(
            a + i + 1,
            a + j + 1,
            "repeat",
            kind,
            action,
            "whole_body",
            (j - i) * m.dt,
            context=2,
            border_speed=sides,
            restart_median=float(np.median(after)) if len(after) >= 3 else None,
        )


def _jitter(ledger, a, dx, names, scale, *, amplitude=1.0, min_fraction=0.4608):
    """The keyword overrides are used only by paired threshold replays."""
    if not np.isfinite(amplitude) or amplitude <= 0 or not 0 < min_fraction <= 1:
        raise ValueError("invalid jitter sensitivity")
    dt = ledger.motion.dt
    w = max(5, round(0.095 / dt))
    v = norm(dx)
    rev = (cosine(dx[:-1], dx[1:]) < -0.5) & (np.minimum(v[:-1], v[1:]) > 0.003 * scale * amplitude)
    if len(dx) < w - 1:
        return np.zeros(len(dx) + 1)
    count = uniform_filter1d(rev.astype(float), w - 2, axis=0, mode="constant")
    # RMS amplitude of the deviation from the midpoint of the two neighbors.
    amp = norm((dx[1:] - dx[:-1]) * 0.5)
    rms = np.sqrt(np.maximum(0, uniform_filter1d(amp**2, w - 2, axis=0, mode="constant")))
    score = np.minimum(count / min_fraction, rms / (0.00432 * scale * amplitude))
    near = maximum_filter1d(score, w - 2, axis=0, mode="constant")
    hit = rev & (near >= 1.0)
    for i in np.flatnonzero(hit.any(0)):
        ledger.runs(
            hit[:, i],
            a + 1,
            "jitter",
            "direction_reversals",
            "invalidate" if dt <= 1 / 45 else "review",
            names[i],
            near[:, i],
            context=w // 2 + 1,
        )
    return np.r_[0.0, score.max(1), 0.0]


def _twist(ledger, a, p, q, ids, scale):
    m = ledger.motion
    if m.dt > 1 / 45 or len(p) < 8:
        return
    for s, e, w in ARMS:
        if m.nodes[ids[w]].parent != ids[e] or m.nodes[ids[e]].parent != ids[s]:
            continue
        from scipy.spatial.transform import Rotation

        ds = rotation_increment(q[:, s])
        dw = rotation_increment(q[:, w])
        joint = Rotation.from_quat(q[:, s]) * Rotation.from_quat(q[:, e]) * Rotation.from_quat(q[:, w])
        composite = np.rad2deg(norm(rotation_increment(joint.as_quat())))
        disp = norm(np.diff(p[:, w] - p[:, s], axis=0))
        large = np.minimum(norm(ds), norm(dw)) >= np.deg2rad(4) * 60 * m.dt
        cancel = large & (composite < 1.2) & (disp < 0.008 * scale * 60 * m.dt)
        reverse = np.r_[False, cosine(ds[:-1], ds[1:]) < -0.5] & cancel
        # Merge cancellations separated by at most 40 ms.
        pad = max(1, round(0.02 / m.dt))
        for left, right in ranges(maximum_filter1d(cancel.astype(int), 2 * pad + 1) > 0):
            idx = np.flatnonzero(cancel[left:right]) + left
            if len(idx) < 4:
                continue
            lo, hi = int(idx[0]), int(idx[-1] + 1)
            reversals = int(reverse[lo:hi].sum())
            density = len(idx) / (hi - lo)
            residual = float(np.median(composite[idx]))
            strong = len(idx) >= 6 and reversals >= 3 and density >= 0.2 and residual < 0.6
            if strong or reversals >= 2:
                ledger.emit(
                    a + lo + 1,
                    a + hi + 1,
                    "twist",
                    "compensating_chain",
                    "invalidate" if strong else "review",
                    m.names[ids[s]],
                    len(idx),
                    reversals=reversals,
                    cancellation_density=density,
                    composite_deg=residual,
                )


def _bones(ledger, a, p, names):
    for i, j in BONES:
        distance = norm(p[:, i] - p[:, j])
        base = float(np.median(distance))
        if base < 0.04:
            ledger.emit(a, a + len(p), "bone", "degenerate_segment", "review", names[j], base, context=0)
        else:
            delta = np.abs(distance / base - 1)
            ledger.runs(delta >= 0.08, a, "bone", "length_change", "review", names[j], delta / 0.08)


def _proximity(ledger, a, p, scale):
    # Six named pair/threshold combinations can be recovered from the document.
    # The other six body-pair thresholds and skin surfaces are unavailable.
    torso = p[:, 0] + 0.22 * (p[:, 1] - p[:, 0]), p[:, 0] + 0.86 * (p[:, 1] - p[:, 0])
    pairs = [
        ("forearms", (p[:, 12], p[:, 13]), (p[:, 15], p[:, 16]), 0.023),
        ("shins", (p[:, 4], p[:, 5]), (p[:, 8], p[:, 9]), 0.032),
    ]
    for side, (s, e, w) in zip(("Left", "Right"), ARMS):
        pairs.extend(
            [
                (side + "ForeArm_torso", (p[:, e], p[:, w]), torso, 0.079),
                (side + "Arm_torso", (p[:, s], p[:, e]), torso, 0.065),
            ]
        )
    for name, u, v, threshold in pairs:
        dist = segment_distance(*u, *v) / (threshold * scale)
        for lo, hi in ranges(dist < 1):
            j = lo + np.argmin(dist[lo:hi])
            if (hi - lo) * ledger.motion.dt >= 0.035 or dist[j] < 0.38:
                ledger.emit(
                    a + lo,
                    a + hi,
                    "proximity",
                    "segment_distance_no_mesh",
                    "hint",
                    name,
                    1 / max(dist[j], 1e-6),
                    a + j,
                    ratio=float(dist[j]),
                )


def _timing(ledger, metrics, a, b, rel, q):
    m = ledger.motion
    if np.max(np.abs(np.diff(m.time[a:b]) / m.dt - 1)) > 1e-4:
        ledger.emit(a, b, "sync", "nonuniform_clock_abstain", "hint", "clock", 1.0, context=0)
        return
    for width, key in ((1, "vote"), (3, "scale3"), (5, "scale5")):
        diag = survey(rel[a:b], q[a:b], width)
        if diag is None:
            continue
        targets = a + diag["j"]
        metrics["votes" + str(width)][targets] = diag["votes"]
        metrics["quorum" + str(width)][targets] = diag["region_quorum"]
        if width == 1:
            metrics["dual_support"][targets] = diag["support"]
            for i in np.flatnonzero(diag["strict"]):
                j = targets[i]
                ledger.emit(
                    j,
                    j + 1,
                    "sync",
                    "cross_region_rate_change",
                    "cut",
                    "whole_body",
                    diag["votes"][i],
                    context=2,
                    dual_support=float(diag["support"][i]),
                )
        for i in np.flatnonzero(diag["simple"]):
            j = targets[i]
            ledger.emit(
                j,
                j + 1,
                key,
                "suspected_skip",
                "cut",
                "whole_body",
                diag["votes"][i],
                context=width + 1,
                reference_steps=width,
            )


def _pace(ledger, a, b, rel, q):
    m = ledger.motion
    if np.any(np.abs(np.diff(m.time[a:b]) / m.dt - 1) > 1e-4):
        return
    for i, j, ratio in tempo_run(rel[a:b], q[a:b], m.dt):
        ledger.emit(
            a + i, a + j, "pace", "sustained_pace_change", "review", "whole_body", ratio, context=2
        )


def _floor_vote(height, good, dt, scale):
    low = height.min(1)
    speed = np.abs(np.gradient(low, dt))
    weights = good / (1 + (speed / (0.25 * scale)) ** 2)
    if not weights.sum():
        return np.nan, 0.0, False
    # Robust weighted modal neighborhood; refine by its weighted mean.
    order = np.argsort(low)
    h = low[order]
    w = np.r_[0.0, np.cumsum(weights[order])]
    lo = np.searchsorted(h, h - 0.025 * scale)
    hi = np.searchsorted(h, h + 0.025 * scale, side="right")
    seed = h[np.argmax(w[hi] - w[lo])]
    band = np.abs(low - seed) <= 0.025 * scale
    if weights[band].sum() <= 0:
        return np.nan, 0.0, False
    center = float(np.average(low[band], weights=weights[band]))
    band = np.abs(low - center) <= 0.025 * scale
    support = float(weights[band].sum() / weights.sum())
    stable = good & band & (speed < 0.25 * scale)
    return center, support, bool(support >= 0.38 and stable.sum() * dt >= min(0.4, len(low) * dt / 4))


def _slips(ledger, a, soles, heights, scale):
    dt = ledger.motion.dt
    steps = max(2, round(0.18 / dt))
    if len(heights) <= steps:
        return
    displacement = soles[steps:, :, :, :2] - soles[:-steps, :, :, :2]
    travel = norm(displacement)
    w = steps + 1
    mid = w // 2
    high = maximum_filter1d(heights, w, axis=0)[mid : mid + len(travel)]
    low = minimum_filter1d(heights, w, axis=0)[mid : mid + len(travel)]
    stable = (
        (high - low < 0.017 * scale).all(-1)
        & (low >= -0.025 * scale).all(-1)
        & (high <= 0.035 * scale).all(-1)
    )
    same = cosine(displacement[:, :, 0], displacement[:, :, 1]) > 0.85
    lower = stable & (travel.max(2) < 0.02 * scale)
    hit = (travel.min(-1) >= 0.055 * scale) & same & stable
    for k, part in enumerate(("LeftFoot", "RightFoot")):
        other = 1 - k
        exclude = lower[:, other] & (high[:, other].mean(1) + 0.005 * scale < high[:, k].mean(1))
        for i, j in ranges(hit[:, k] & ~exclude):
            ledger.emit(
                a + i,
                a + j + steps,
                "slip",
                "two_end_slide",
                "review",
                part,
                travel[i:j, k].min(1).max() / (0.055 * scale),
                a + i + steps // 2,
            )


def _floor(ledger, a, b, p, soles, com, scale):
    dt = ledger.motion.dt
    n = b - a
    if n < 5:
        return
    lower = soles[:, :, :, 2].min((1, 2))
    hands_knees = p[:, [4, 8, 13, 16], 2].min(1)
    usable = hands_knees > lower + 0.105 * scale
    if usable.sum() * dt < min(0.4, n * dt / 4):
        ledger.emit(a, b, "floor", "insufficient_feet", "hint", "feet", float(usable.mean()), context=0)
        return
    votes = [_floor_vote(soles[:, :, k, 2], usable, dt, scale) for k in range(2)]
    z = np.array([v[0] for v in votes])
    confidence = min(v[1] for v in votes)
    if not all(v[2] for v in votes):
        ledger.emit(a, b, "floor", "ambiguous_reference", "review", "feet", 1 - confidence, context=0)
        return
    height = soles[:, :, :, 2] - z
    foot = height.min((1, 2))
    # Independent indication that a second support band is possible.
    stable = (np.abs(np.gradient(foot, dt)) < 0.09 * scale) & (np.abs(foot) > 0.095 * scale) & usable
    multi = any((j - i) * dt >= 0.32 and np.ptp(foot[i:j]) < 0.035 * scale for i, j in ranges(stable))
    _slips(ledger, a, soles, height, scale)
    if multi:
        ledger.emit(a, b, "floor", "multiple_or_suspended_level", "hint", "feet", confidence, context=0)
        return
    ledger.runs(
        foot < -0.055 * scale,
        a,
        "penetration",
        "below_foot_reference",
        "review",
        "feet",
        -foot / (0.055 * scale),
        minimum=int(np.ceil(0.05 / dt - 1e-9)),
    )
    if confidence > 0.65:
        depth = np.min(z) - p[:, :, 2].min(1)
        ledger.runs(
            depth > 0.065 * scale,
            a,
            "penetration",
            "below_joint_reference",
            "review",
            "body",
            depth / (0.065 * scale),
            minimum=int(np.ceil(0.06 / dt - 1e-9)),
        )
    for i, j in ranges((foot > 0.045 * scale) & (hands_knees > np.min(z) + 0.105 * scale)):
        acc, rmse = parabola(com[i:j, 2], dt)
        if not np.isfinite(acc) or (-16 <= acc <= -4 and rmse < 0.04 * scale):
            continue
        if (j - i) * dt >= 0.24 and (abs(acc + 9.81) >= 5 or rmse >= 0.065 * scale):
            ledger.emit(
                a + i,
                a + j,
                "hover",
                "non_ballistic_suspension",
                "review",
                "whole_body",
                abs(acc + 9.81),
                fit_rmse_m=rmse,
                acc_m_s2=acc,
            )


def layers(frames, events):
    """Materialize independent invalid, review and before-frame boundary masks."""
    mask = np.zeros(len(frames), np.int8)
    cut = np.zeros(len(frames), bool)
    for event in events:
        a, b = np.searchsorted(frames, [event["start"], event["end"]])
        if event["action"] == "cut":
            if a < len(cut):
                cut[a] = True
        elif event["action"] == "missing":
            if b < len(cut):
                cut[b] = True
        elif ACTIONS[event["action"]]:
            mask[a:b] = np.maximum(mask[a:b], ACTIONS[event["action"]])
    return mask, cut


def adaptation(f, calibration):
    """Group parameters come exclusively from the calibration partition."""
    row = (calibration or {}).get(str(f["group"]))
    if not row:
        return (1.0, 1.0)
    return (
        float(np.clip(row["residual"] / 0.035, 0.75, 1.5)),
        float(np.clip(row["angle"] / 0.60, 0.75, 1.5)),
    )


def inspect_raw(m, f=None, calibration=None):
    """Compute shared observations. Scorers never consume injected locations or labels."""
    f = features(m) if f is None else f
    src = quality_scan(f, "A0")
    base = [dict(e, module="format") for e in src["events"]]
    ledger = Ledger(m, base)
    idx = landmark_ids(m)
    names = np.asarray(m.names)[idx]
    p = m.xyz[:, idx]
    q = m.local[:, idx]
    rel, rot = pose_channels(m)
    scale = length_scale(p, m.valid)
    soles, estimated = sole_pairs(m, idx)
    factors = adaptation(f, calibration)
    adaptive = Ledger(m, [])
    metrics = {
        k: np.zeros(len(m.frames), np.float32)
        for k in (
            "step_m",
            "step_rad",
            "jitter",
            "votes1",
            "votes3",
            "votes5",
            "quorum1",
            "quorum3",
            "quorum5",
            "dual_support",
            "angular_noise",
        )
    }
    for a, b in m.pieces():
        ledger.bounds = adaptive.bounds = (a, b)
        _bones(ledger, a, p[a:b], names)
        _proximity(ledger, a, p[a:b], scale)
        if b - a < 5:
            continue
        dx = np.diff(p[a:b], axis=0)
        dq = rotation_increment(q[a:b])
        metrics["step_m"][a:b] = _steps(ledger, a, dx, names, "m", scale, 1.0)
        metrics["step_rad"][a:b] = _steps(ledger, a, dq, names, "rad", scale, 1.0)
        _steps(adaptive, a, dx, names, "m", scale, factors[0])
        _steps(adaptive, a, dq, names, "rad", scale, factors[1])
        _duplicates(ledger, a, b, p[a:b], scale)
        metrics["angular_noise"][a + 1 : b - 1] = np.rad2deg(
            np.quantile(norm(np.diff(dq, axis=0)), 0.25, axis=1)
        ) / np.sqrt(6.0)
        _timing(ledger, metrics, a, b, rel, rot)
    return dict(
        m=m,
        features=f,
        events=ledger.events,
        adaptive=adaptive.events,
        metrics=metrics,
        scale=scale,
        estimated=estimated,
        points=p,
        soles=soles,
        com=com_prior(m),
        factors=factors,
        surface_cache={},
        window_cache={},
        ids=idx,
        names=names,
        rel=rel,
        rot=rot,
    )


def _surface_events(raw, mask, cut):
    key = (np.packbits(mask == 2).tobytes(), np.packbits(cut).tobytes())
    if key not in raw["surface_cache"]:
        ledger = Ledger(raw["m"], [])
        for a, b in raw["m"].pieces(mask != 2, cut):
            ledger.bounds = a, b
            _floor(ledger, a, b, raw["points"][a:b], raw["soles"][a:b], raw["com"][a:b], raw["scale"])
        raw["surface_cache"][key] = ledger.events
    return raw["surface_cache"][key]


def _window_events(raw, events, selected):
    """All interval statistics are conditional on this arm's own primary exclusions."""
    enabled = set(selected).intersection({"jitter", "twist", "pace"})
    if not enabled:
        return []
    m = raw["m"]
    mask, cut = layers(m.frames, events)
    windows = raw["window_cache"]
    key = (np.packbits(mask == 2).tobytes(), np.packbits(cut).tobytes())
    if key not in windows:
        ledger = Ledger(m, [])
        scores = np.zeros(len(m.frames), np.float32)
        for a, b in m.pieces(mask != 2, cut):
            if b - a < 5:
                continue
            ledger.bounds = a, b
            xyz = raw["points"][a:b]
            scores[a:b] = _jitter(ledger, a, np.diff(xyz, axis=0), raw["names"], raw["scale"])
            _twist(ledger, a, xyz, raw["rot"][a:b], raw["ids"], raw["scale"])
        windows[key] = ledger.events, scores
    window_events, scores = windows[key]
    out = [r for r in window_events if r["module"] in enabled]
    if "pace" in enabled:
        mask, cut = layers(m.frames, [*events, *out])
        key = ("pace", np.packbits(mask == 2).tobytes(), np.packbits(cut).tobytes())
        if key not in windows:
            ledger = Ledger(m, [])
            for a, b in m.pieces(mask != 2, cut):
                if b - a >= 5:
                    ledger.bounds = a, b
                    _pace(ledger, a, b, raw["rel"], raw["rot"])
            windows[key] = ledger.events
        out.extend(windows[key])
    raw["metrics"]["jitter"] = scores
    return out


def _respect_cuts(raw, initial, votes):
    # An edge detector may inspect its own edge. Its left/right references
    # must not include a different jump, a gap or an excluded observation.
    m = raw["m"]
    mask, cut = layers(m.frames, initial)
    out = []
    for e in votes:
        lo, hi = np.searchsorted(m.frames, e["evidence"])
        j = np.searchsorted(m.frames, e["start"])
        if (mask[lo:hi] == 2).any() or cut[lo + 1 : j].any() or cut[j + 1 : hi].any():
            continue
        out.append(e)
    return out


def raw_events(raw, modules=MODULES, *, adaptive=False):
    selected = set(modules) | {"format"}
    out = [
        r
        for r in raw["events"]
        if r["module"] in selected and (not adaptive or r["module"] not in {"pulse", "jump"})
    ]
    if adaptive:
        out.extend(r for r in raw["adaptive"] if r["module"] in selected)
    votes = [r for r in out if r["module"] == "sync"]
    if votes:
        out = [r for r in out if r["module"] != "sync"]
        out.extend(_respect_cuts(raw, out, votes))
    out.extend(_window_events(raw, out, selected))
    if selected.intersection(SURFACE):
        mask, cut = layers(raw["m"].frames, out)
        out.extend(r for r in _surface_events(raw, mask, cut) if r["module"] in selected)
    return sorted(out, key=lambda e: (e["start"], e["end"], e["module"]))


def select_votes(raw, policy="multi", *, initial=()):
    """Diagnostics on suspected sampling changes. Even a quorum does not establish missing frames."""
    if policy == "strict":
        return [e for e in raw["events"] if e["module"] == "sync"]
    if policy not in {"vote", "scale3", "scale5", "multi", "noise"}:
        raise ValueError("unknown vote policy")
    evidence = raw["metrics"]
    result = {}
    if policy == "noise":
        m = raw["m"]
        mask, cuts = layers(m.frames, initial)
        noise_floor = np.zeros(len(m.frames))
        for a, b in m.pieces(mask != 2, cuts):
            if b - a < 3:
                continue
            x = evidence["angular_noise"][a + 1 : b - 1]
            from scipy.ndimage import median_filter

            noise_floor[a + 1 : b - 1] = median_filter(x, size=min(13, len(x)), mode="nearest")
    for r in raw["events"]:
        key = r["module"]
        if key not in SUPPLEMENT or (policy in SUPPLEMENT and key != policy):
            continue
        j = int(np.searchsorted(raw["m"].frames, r["start"]))
        if policy == "noise":
            noise = noise_floor[j]
            if key != ("scale3" if noise >= 0.015 else "vote"):
                continue
        if policy == "multi" and key == "scale5":
            continue
        if j not in result or r["score"] > result[j]["score"]:
            result[j] = r
    return list(result.values())


# Only the following observations are allowed to alter the experimental fused index.
# Other branches are measured in isolation. No rule grants training authority.
V1 = ("pulse", "jump", "repeat", "jitter", "twist", "bone", "sync")
FUSION = (*V1, "burst", "interp", "rescue", "restart")
VOTE_POLICIES = ("strict", "vote", "scale3", "scale5", "multi", "noise")


def fuse_events(raw, base, modules=FUSION, policy="vote", *, tolerance=1.05e-6, interpolation="record"):
    """Do not let weak stage-A warnings reinterpret a high speed action as corrupt."""
    if interpolation not in ("record", "root", "rotation"):
        raise ValueError("unknown interpolation policy")
    out = [dict(e, module="v3") for e in base["events"]]
    modules = set(modules)
    for event in raw["events"]:
        key = event["module"]
        if key not in modules or key == "sync":
            continue
        ev = event.copy()
        if key == "repeat" and (
            ev["action"] == "review"
            or (
                "restart" in modules
                and ev["restart_median"] is not None
                and ev["border_speed"][1] <= 2 * ev["restart_median"]
            )
        ):
            ev.update(action="hint", status="pass")
        if key in ("twist", "jitter", "repeat") and ev["action"] == "invalidate":
            ev.update(action="review", status="uncertain")
        # An instantaneous change of orientation can be genuine at one distal
        # joint. Require corroboration for automatic invalidation in this candidate.
        if key == "pulse" and ev["reason"] == "return_rad" and "," not in ev["part"]:
            ev.update(action="review", status="uncertain")
        out.append(ev)
    m = raw["m"]
    if {"jump", "jitter", "burst"} <= modules:
        locks = [e for e in out if not (e["module"] == "jump" and e["reason"] == "step_m")]
        mask, cuts = layers(m.frames, locks)
        candidates = recurring_edge(raw, out, mask, cuts)
        for e in out:
            if e["module"] == "jump" and e["reason"] == "step_m" and e["start"] in candidates:
                e.update(action="hint", status="pass", reason="oscillating_step_proposal")
    if "sync" in modules:
        out.extend(_respect_cuts(raw, out, select_votes(raw, policy, initial=out)))
    for e in _window_events(raw, out, modules):
        out.append(dict(e, action="review", status="uncertain"))
    if modules.intersection({"interp", "rescue", "drift"}):
        mask, cuts = layers(m.frames, out)
        cache = raw.setdefault("auxiliary_cache", {})
        key = (np.packbits(mask == 2).tobytes(), np.packbits(cuts).tobytes(), tolerance)
        if key not in cache:
            ledger = Ledger(m, [])
            for a, b in m.pieces(mask != 2, cuts):
                ledger.bounds = a, b
                pulse_residual(ledger, raw, a, b)
                constant_rotation_run(ledger, raw, a, b, tolerance)
            cache[key] = ledger.events
        for e in cache[key]:
            if e["module"] not in modules:
                continue
            if e["module"] == "interp" and (
                interpolation == "record" or (interpolation == "root" and not e["root_supported"])
            ):
                out.append(dict(e, action="hint", status="pass"))
            else:
                out.append(e)
        if "drift" in modules:
            f = intact_features(raw["features"], mask, cuts)
            ledger = Ledger(m, [])
            for a, b in m.pieces(mask != 2, cuts):
                ledger.bounds = a, b
                value = np.abs(f["drift"][a:b])
                ledger.runs(
                    value > 0.065,
                    a,
                    "drift",
                    "slow_drift_or_slope",
                    "review",
                    "height",
                    value / 0.065,
                    minimum=int(np.ceil(0.525 / m.dt)),
                )
            out.extend(ledger.events)
    return sorted(out, key=lambda e: (e["start"], e["end"], e["module"]))


def render_quality(m, events, mode, scale):
    """Output the public A contract, retaining source keys, review intervals and cut reasons."""
    mask, cut = layers(m.frames, events)
    cut |= ~m.clock_valid
    intervals = []
    for code, name in enumerate(LABELS):
        for a, b in ranges(mask == code, m.frames, m.time, m.dt, cut):
            lo, hi = interval(m.frames, a, b)
            hits = [
                e
                for e in events
                if e["start"] < hi and lo < e["end"] and e["action"] not in ("cut", "hint")
            ]
            intervals.append(
                dict(
                    start=lo,
                    end=hi,
                    status=name,
                    reasons=sorted({e["reason"] for e in hits}),
                    parts=sorted({e["part"] for e in hits}),
                    evidence=[e["evidence"] for e in hits],
                )
            )
    for e in events:
        if e["action"] == "missing":
            intervals.append(
                dict(
                    start=e["start"],
                    end=e["end"],
                    status="corrupt",
                    reasons=[e["reason"]],
                    parts=[e["part"]],
                    evidence=[e["evidence"]],
                )
            )
    hints = [e for e in events if e["action"] == "hint"]
    return dict(
        mask=mask,
        mode=mode,
        scale=scale,
        quality_intervals=sorted(intervals, key=lambda r: r["start"]),
        invalid_frames=m.frames[mask == 2].tolist(),
        cut_edges=m.frames[cut].tolist(),
        review_intervals=[(r["start"], r["end"]) for r in intervals if r["status"] == "uncertain"],
        quality_hints=hints,
        hints=hints,
        events=events,
        authority="review",
    )


def raw_scan(m, mode="rawclean", calibration=None, *, modules=None, policy="vote", thresholds=None):
    raw = inspect_raw(m, calibration=calibration)
    if mode in ("rawclean", "raw_adaptive"):
        ev = raw_events(
            raw, modules if modules is not None else MODULES, adaptive=mode == "raw_adaptive"
        )
    elif mode == "fusion":
        a = quality_scan(
            raw["features"], "A1", **({"thresholds": thresholds} if thresholds is not None else {})
        )
        ev = fuse_events(raw, a, modules if modules is not None else FUSION, policy)
        # Keep non-authoritative surface evidence for future checks, only after
        # splitting the fused spans. Reuse neither pre-cut fits nor their hints.
        mask, cuts = layers(m.frames, ev)
        ev.extend(dict(e, action="hint", status="pass") for e in _surface_events(raw, mask, cuts))
        ev.extend(e for e in raw["events"] if e["module"] == "proximity")
    else:
        raise ValueError(mode)
    result = render_quality(m, ev, mode, raw["scale"])
    result.update(
        calibration_group=str(raw["features"]["group"]),
        adaptive_active=mode == "raw_adaptive" and str(raw["features"]["group"]) in (calibration or {}),
        factors=raw["factors"] if mode == "raw_adaptive" else (1.0, 1.0),
        sole_estimated=raw["estimated"],
        vote_policy=policy if mode == "fusion" else "strict",
    )
    if mode == "fusion":
        result["thresholds"] = a["thresholds"]
    return result, raw["metrics"]
