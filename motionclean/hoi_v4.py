"""Document-based HOI v4 subset, independent of learned or v3 scene scores.

Only original filenames are available. No BONES-SEED v004 taxonomy, original
semantic parser or original segment masses were supplied. Keep these choices
explicit so the historical results cannot be mistaken for a reproduced rate.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .core import interval, ranges
from .geometry import _sustained
from .kinematics import com_prior, landmark_ids, norm, parabola


def filename_semantics(name):
    """Conservative action-object pairs from example names. Never read family/props."""
    stem = Path(name).name
    stem = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", stem)
    stem = re.sub(r"\.bvh$", "", stem, flags=re.I)
    label = " ".join(re.findall(r"[a-z]+|\d+|[\u4e00-\u9fff]+", stem.lower()))
    if not label or re.fullmatch(r"(?:[a-z]{0,3} )?\d+(?: (?:mirror(?:ed)?|\d+))*", label):
        return "opaque_filename", ""
    tokens = set(label.split())

    def match(pattern):
        return re.search(pattern, label) is not None

    # Absence, pantomime and proximity do not assert contact. Keep an
    # explicit ambiguity flag so a filename alone cannot veto this take.
    if tokens & {
        "without",
        "pretend",
        "pretending",
        "mime",
        "mimic",
        "imitate",
        "beside",
        "near",
        "not",
    } or match(r"\b(?:next to|in front of|no (?:chair|box|wall|table|support))\b|假装|模仿|旁边|没有"):
        return "ambiguous_filename", ""
    if match(r"\b(jump|jumping|drop|leap) (?:down )?off\b|跳下"):
        return "filename", "jump_off"
    if (
        match(r"\bjump(?:ing)? over (?:an? )?obstacle\b")
        and match(r"\b\d+ (?:cm|m|mm)\b")
        and not match(r"\bno hands?\b")
    ):
        return "filename", "sized_obstacle"
    if (
        tokens & {"sit", "sits", "sitting", "seated"}
        and tokens & {"chair", "sofa", "bench", "stool", "box", "couch"}
    ) or match(r"坐.*[椅凳]|坐.*沙发"):
        return "filename", "seated_on_object"
    if match(
        r"\b(?:step|stepping|climb|jump|jumping) (?:up |on |onto |from )+(?:a |the )?(?:box|platform|crate)\b|登台|跳箱"
    ):
        return "filename", "raised_support"
    if (
        tokens & {"stairs", "stair", "staircase", "upstairs", "downstairs", "ladder", "slope", "ramp"}
        and not tokens & {"dance", "dancing", "dancestep"}
        and tokens
        & {
            "ascend",
            "descend",
            "climb",
            "climbing",
            "walk",
            "walking",
            "run",
            "up",
            "down",
            "upstairs",
            "downstairs",
        }
    ) or match(r"\b(?:treadmill|escalator)\b|[上下]楼梯|爬梯|斜坡|跑步机|自动扶梯"):
        return "filename", "terrain_or_moving_surface"
    if (
        (
            tokens & {"wall", "table", "desk"}
            and tokens & {"lean", "leaning", "support", "brace", "push", "kick"}
        )
        or (tokens & {"crutch", "crutches", "cane"} and tokens & {"walk", "walking"})
        or match(r"\b(?:vault|vaulting|wall jump|walljump)\b|撑越|靠墙|蹬墙|扶桌|拄拐")
    ):
        return "filename", "external_brace"
    return "filename", ""


def _width(seconds, dt):
    return int(np.ceil(seconds / dt - 1e-9))


def _seat(x, foot_h, speed, com, dt):
    """The COM must lie behind all four ankle and toe points for 0.4 s."""
    hip, knee = x[:, [3, 7]], x[:, [4, 8]]
    rear = (hip - knee).mean(1)[:, :2]
    horizontal = norm(rear)
    axis = rear / np.maximum(horizontal[:, None], 1e-12)
    delta = com[:, None, :2] - x[:, [5, 6, 9, 10], :2]
    margin = np.einsum("nki,ni->nk", delta, axis).min(1)
    foot = foot_h.mean(1)
    height = hip[:, :, 2].mean(1) - foot
    posture = (
        (speed.max(1) < 0.25)
        & (np.ptp(foot_h, axis=1) < 0.06)
        & (height >= 0.29)
        & (height <= 0.64)
        & (np.abs(hip[:, :, 2] - knee[:, :, 2]).max(1) < 0.17)
        & (horizontal > 0.26)
        & (x[:, [13, 16], 2].min(1) > foot + 0.14)
        & (margin > 0.12)
    )
    core = np.zeros(len(x), bool)
    # Check *every* sustaining window. A large height excursion at entry must
    # not hide a later steady seat, or be counted as part of the stable core.
    window = _width(0.40, dt)
    for a, b in ranges(posture):
        if b - a >= window:
            y = np.lib.stride_tricks.sliding_window_view(height[a:b], window)
            for i, j in ranges(np.ptp(y, axis=1) < 0.12):
                core[a + i : a + j + window - 1] = True
    return core, margin


def _jump(a, b, stable, z, dt):
    both = stable.all(1)
    side = _width(0.20, dt)
    required = _width(0.12, dt)
    if min(both[max(0, a - side) : a].sum(), both[b : b + side].sum()) < required:
        return None
    trim = round(0.04 / dt)
    if b - a - 2 * trim < max(6, _width(0.16, dt)):
        return None
    acc, rmse = parabola(z[a + trim : b - trim], dt)
    if -14 <= acc <= -5.5 and rmse < 0.04:
        return dict(acceleration_m_s2=acc, parabola_rmse_m=rmse)
    return None


def _platform_end(after, events, foot_h, pelvis, level, rise, dt):
    """Follow a high landing only with contralateral support, travel and a return."""
    start = after[0]
    low = foot_h[start:].min(1) < level - 0.5 * rise
    fall = next((start + a for a, b in ranges(low) if (b - a) * dt >= 0.08 - 1e-9), None)
    if fall is None:
        return None
    last = start
    sides = set()
    moved = False
    for a, b, side in events:
        if b <= start:
            continue
        if a >= fall or (a - last) * dt > 1.25:
            break
        i, j = max(a, start), min(b, fall)
        if i >= j or abs(np.median(foot_h[i:j, side]) - level) > 0.055:
            continue
        sides.add(side)
        last = max(last, j)
        moved |= bool((norm(pelvis[i:j, :2] - pelvis[start, :2]) > 0.20).any())
    return fall if len(sides) == 2 and moved and (fall - last) * dt <= 1.25 else None


def _kinematic_span(x, com, frames, dt, masks):
    """One intact, uniformly timed span. No support event can cross a cut."""
    n = len(x)
    pelvis = x[:, 0]
    feet = x[:, [[5, 6], [9, 10]]]
    foot_h = feet[:, :, :, 2].mean(2)
    speed = norm(np.gradient(feet, dt, axis=0)).max(2)
    stable = (
        (speed < 0.25)
        & (foot_h < foot_h.min(1, keepdims=True) + 0.055)
        & (pelvis[:, None, 2] >= foot_h + 0.48)
    )
    for side in range(2):
        stable[:, side] = _sustained(stable[:, side], dt, 0.08)
    events = sorted((a, b, k) for k in range(2) for a, b in ranges(stable[:, k]))
    rows = []
    seat, margin = _seat(x, foot_h, speed, com, dt)
    masks["v4_seat_core"][:] = seat
    masks["v4_rear_margin"][:] = margin
    radius = _width(0.5, dt)
    for a, b in ranges(seat):
        masks["v4_seat"][max(0, a - radius) : min(n, b + radius)] = True
        rows.append(
            dict(kind="seat", core=interval(frames, a, b), rear_margin_m=float(margin[a:b].min()))
        )

    # Pair each landing with the nearest completed, non-overlapping support.
    # Simultaneous bilateral liftoffs/landings count as a single transition.
    radius = _width(0.60, dt)
    ended = sorted(events, key=lambda e: e[1])
    j = 0
    departures = {}
    for after in events:
        b, right, k = after
        while j < len(ended) and ended[j][1] <= b:
            j += 1
        if not j:
            continue
        left, a, previous = ended[j - 1]
        if (b - a) * dt > 1.25:
            continue
        before_support = slice(max(left, a - radius), a)
        after_support = slice(b, min(right, b + radius))
        level = float(np.median(foot_h[after_support, k]))
        dh = level - float(np.median(foot_h[before_support, previous]))
        dp = float(np.median(pelvis[after_support, 2]) - np.median(pelvis[before_support, 2]))
        if dp * dh <= 0 or abs(dp) < 0.5 * abs(dh) or abs(dp - dh) > 0.18:
            continue
        extra = {}
        if 0.09 <= abs(dh) <= 0.75 and np.ptp(foot_h[a - 1 : b + 1], axis=1).max() >= 0.07:
            kind = "step"
        elif 0.15 <= abs(dh) <= 1.20 and (fit := _jump(a, b, stable, com[:, 2], dt)):
            kind, extra = "jump", fit
        else:
            continue
        masks[f"v4_{kind}"][max(0, a - radius) : min(n, b + radius)] = True
        masks[f"v4_{kind}_core"][a : max(a + 1, b)] = True
        landing = dict(frame=int(frames[b]), side=("Left", "Right")[k], level_m=level)
        group = departures.setdefault((a, kind), [])
        prior = next((r for r in group if abs(r["landings"][0]["level_m"] - level) <= 0.055), None)
        core = interval(frames, a, max(a + 1, b))
        if prior is not None:
            # Preserve each witness while counting one transition. Landings
            # arrive in time order so the new core includes both endpoints.
            prior["landings"].append(landing)
            prior["core"] = core
            continue
        if dh > 0:
            fall = _platform_end(after, events, foot_h, pelvis, level, dh, dt)
            if fall is not None:
                masks[f"v4_{kind}_extension"][b + radius : min(n, fall + radius)] = True
                extra["return_frame"] = int(frames[fall])
        row = dict(kind=kind, core=core, rise_m=dh, pelvis_m=dp, landings=[landing], **extra)
        rows.append(row)
        group.append(row)
    return rows


def legacy_features(m, spans):
    """Expose per-rule masks and availability separately from the deployment policy."""
    n = len(m.frames)
    source, reason = filename_semantics(m.take)
    flags = (
        "step",
        "jump",
        "seat",
        "step_core",
        "jump_core",
        "seat_core",
        "step_extension",
        "jump_extension",
        "kinematic_available",
    )
    f = {"v4_" + key: np.zeros(n, bool) for key in flags}
    f["v4_rear_margin"] = np.full(n, np.nan)
    rows = []
    try:
        ids = landmark_ids(m)
    except ValueError:
        ids = None
    if ids is not None and m.dt <= 0.1 + 1e-9:
        com = com_prior(m)
        for a, b in ranges(spans >= 0, cut_edges=np.r_[False, np.diff(spans) != 0]):
            if b - a < 5 or not np.allclose(np.diff(m.time[a:b]), m.dt, rtol=1e-4, atol=0):
                continue
            f["v4_kinematic_available"][a:b] = True
            local = {k: v[a:b] for k, v in f.items()}
            rows.extend(_kinematic_span(m.xyz[a:b, ids], com[a:b], m.frames[a:b], m.dt, local))
    f["v4_platform"] = (f["v4_step_extension"] | f["v4_jump_extension"]) & ~(f["v4_step"] | f["v4_jump"])
    f["v4_kinematic"] = f["v4_step"] | f["v4_jump"] | f["v4_platform"] | f["v4_seat"]
    f["v4_semantic"] = np.full(n, bool(reason), bool)
    f["v4_semantic_ambiguous"] = np.full(n, source == "ambiguous_filename", bool)
    f["v4_semantic_source"] = np.array(source)
    f["v4_semantic_reason"] = np.array(reason)
    return f, dict(
        filename_source=source,
        semantic_rule=reason,
        annotation_source="missing",
        kinematic_frames=int(f["v4_kinematic_available"].sum()),
        events=rows,
        scope="document_subset",
        mass_model="segment_midpoint_prior",
    )
