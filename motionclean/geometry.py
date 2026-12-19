"""Geometry evidence is computed independently on each intact A span."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .core import interval, ranges

INTERACTIONS = ("touch", "carry", "push", "pull", "support", "human")
TERRAINS = ("unknown", "single_plane", "multiple_levels", "slope")


def velocity(x, t):
    if len(t) < 2:
        return np.full_like(x, np.nan)
    y = gaussian_filter1d(x, max(0.5, 0.018 / np.median(np.diff(t))), axis=0, mode="nearest")
    return np.gradient(y, t, axis=0)


def body_sites(m):
    """Use estimated sole sites when supplied. A palm/knee proposal needs a supported plane."""
    points = []
    names = []
    kinds = []
    sides = []
    for side in ("Left", "Right"):
        for part, options in (
            ("foot", ["SoleHeel_Estimated", "Ankle_tip", "ToeBase_tip"]),
            ("foot", ["SoleToe_Estimated"]),
            ("palm", ["Hand"]),
            ("knee", ["Leg", "Knee"]),
        ):
            found = next((side + x for x in options if side + x in m.names), None)
            if found is None:
                continue
            xyz = m.xyz[:, m.names.index(found)].copy()
            if part == "knee":
                xyz[:, 2] -= 0.055
            if part == "palm":
                if found + "_tip" in m.names:
                    xyz += 0.36 * (m.xyz[:, m.names.index(found + "_tip")] - xyz)
                xyz[:, 2] -= 0.026
            points.append(xyz)
            names.append(found)
            kinds.append(part)
            sides.append(side)
    if "foot" not in kinds:
        raise ValueError("no calibrated sole landmarks")
    return np.stack(points, axis=1), np.asarray(names), np.asarray(kinds), np.asarray(sides)


def contact_events(xyz, names, kinds, sides, t, frames, speed_limit=0.27, min_s=0.075):
    speed = np.linalg.norm(velocity(xyz, t), axis=-1)
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.0
    events = []
    active = np.zeros_like(speed, dtype=bool)
    for i, name in enumerate(names):
        for a, b in ranges(speed[:, i] <= speed_limit):
            if (b - a) * dt < min_s:
                continue
            pts = xyz[a:b, i]
            travel = float(np.max(np.linalg.norm(pts - np.median(pts, axis=0), axis=1)))
            if travel > 0.09 and (b - a) * dt < 0.5:
                continue
            mean = float(np.mean(speed[a:b, i]))
            confidence = min(1.0, (b - a) * dt / 0.16) * max(0.0, 1 - 0.6 * mean / speed_limit)
            start, end = interval(frames, a, b)
            events.append(
                dict(
                    start=start,
                    end=end,
                    site=str(name),
                    side=str(sides[i]),
                    part=str(kinds[i]),
                    surface="unresolved",
                    position=np.median(pts, axis=0).tolist(),
                    duration_s=float((b - a) * dt),
                    speed_m_s=mean,
                    excursion_m=travel,
                    confidence=float(confidence),
                    landmark="reconstructed"
                    if kinds[i] != "foot" or "Estimated" in name
                    else "skeleton",
                )
            )
            active[a:b, i] = True
    return speed, active, events


def mark_level_candidates(m, events, min_up):
    """HOLD estimated soles have local +Z normal. A parked, vertical heel is not a step."""
    for event in events:
        event["terrain_candidate"] = event["part"] == "foot"
        if event["part"] != "foot" or m.source != "hold" or not event["site"].endswith("_Estimated"):
            continue
        a, b = np.searchsorted(m.frames, [event["start"], event["end"]])
        normal = float(np.median(m.world[a:b, m.names.index(event["site"]), 2, 2]))
        event["normal_dot_up"] = normal
        event["terrain_candidate"] = normal >= min_up
        if not event["terrain_candidate"]:
            event["level_warning"] = "sole_tilt_ambiguous"


def infer_terrain(events, tolerance=0.045):
    """Only stationary support events vote. A high swing or a single parked foot cannot create a step."""
    keep = [
        e
        for e in events
        if e["part"] == "foot"
        and e.get("terrain_candidate", True)
        and e["confidence"] > 0.40
        and e["duration_s"] >= 0.095
    ]
    default = dict(terrain="unknown", levels=[], slope=None, reason="insufficient_support", drift_m=None)
    if not keep:
        return default
    pos = np.array([e["position"] for e in keep])
    z = pos[:, 2]
    times = np.array([e["start"] for e in keep])
    weights = np.array([min(0.6, e["duration_s"]) * e["confidence"] for e in keep])
    clusters = []
    for i in np.argsort(z):
        if not clusters or z[i] - np.median(z[clusters[-1]]) > tolerance:
            clusters.append([])
        clusters[-1].append(i)

    def both(ids):
        return len({keep[i]["side"] for i in ids}) >= 2

    reliable = [ids for ids in clusters if both(ids) and weights[ids].sum() > 0.12]
    levels = [float(np.median(z[g])) for g in reliable]
    delta = float(np.quantile(z, 0.95) - np.quantile(z, 0.05))
    out = dict(default, levels=levels, drift_m=delta)
    if not levels:
        return out
    if len(levels) == 1 and delta <= tolerance * 1.5:
        return dict(out, terrain="single_plane", reason="repeated_support_band")
    # A position-linked trend must repeat on a return visit. One-way drift is ambiguous.
    if len(z) >= 6 and delta > tolerance * 1.5:
        xy = pos[:, :2] - pos[:, :2].mean(0)
        design = np.c_[xy, np.ones(len(z))]
        coef = np.linalg.lstsq(design, z, rcond=0.04)[0]
        error = np.abs(design @ coef - z)
        xy_dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
        returned = (xy_dist < 0.35) & (np.abs(times[:, None] - times[None]) > np.ptp(times) * 0.28)
        repeat = returned & (np.abs(z[:, None] - z[None]) < tolerance)
        if (
            np.linalg.norm(coef[:2]) > 0.03
            and np.quantile(error, 0.9) < 0.022
            and len(clusters) >= 3
            and len(np.unique(np.round(z, 2))) >= 4
        ):
            if not repeat.any():
                return dict(out, reason="one_way_slope_or_drift")
            return dict(out, terrain="slope", slope=coef[:2].tolist(), reason="repeated_position_height")
    if len(levels) >= 2 and np.max(np.diff(levels)) > max(0.095, 2 * tolerance):
        return dict(out, terrain="multiple_levels", reason="distinct_bilateral_bands")
    # One outlying stationary leg may be held in air. Retain it as a proposal only.
    return dict(out, reason="drift_or_unconfirmed_level")


def support_margin(com, points, valid):
    """Exact signed distance to the planar hull of a small set of foot points.

    Supporting lines are found using all vertex pairs. Degenerate one- and
    two-point hulls have no interior. Positive means outside the hull.
    """
    p = points[:, :, :2] - com[:, None, :2]
    ok = valid & np.isfinite(p).all(-1)
    nearest = np.where(ok, np.linalg.norm(p, axis=-1), np.inf).min(1)
    distance = np.full(len(p), np.inf)
    outside = np.zeros(len(com), bool)
    dimension2 = np.zeros(len(com), bool)
    for i, j in zip(*np.triu_indices(p.shape[1], k=1)):
        x = p[:, i]
        d = p[:, j] - x
        length2 = np.sum(d * d, axis=-1)
        pair = ok[:, i] & ok[:, j] & (length2 > 1e-16)
        normal = np.c_[-d[:, 1], d[:, 0]]
        offset = np.sum(x * normal, axis=1)
        signed = np.einsum("nki,ni->nk", p, normal) - offset[:, None]
        low = np.where(ok, signed, np.inf).min(1)
        high = np.where(ok, signed, -np.inf).max(1)
        # Every valid point lies on the same side of a hull edge.
        positive = low >= -1e-12
        negative = high <= 1e-12
        boundary = pair & (positive | negative)
        dimension2 |= pair & (high - low > 1e-12)
        outside |= pair & ((positive & (offset > 1e-12)) | (negative & (offset < -1e-12)))
        along = np.clip(-np.sum(x * d, axis=-1) / np.maximum(length2, 1e-16), 0, 1)
        dist = np.linalg.norm(x + along[:, None] * d, axis=1)
        distance = np.minimum(distance, np.where(boundary, dist, np.inf))
    distance = np.where(np.isfinite(distance), distance, nearest)
    distance[~ok.any(1)] = np.nan
    return np.where(dimension2 & ~outside, -distance, distance)


def prop_geometry(m, i, sl):
    tips = [j for j in m.subtree(i) if m.names[j].endswith("_tip")]
    if len(tips) != 8:
        return None
    center = m.xyz[sl, i]
    rot = m.world[sl, i]
    corners = m.xyz[sl, tips]
    local = (corners - center[:, None]) @ rot
    half = np.median(np.abs(local), axis=(0, 1))
    if np.min(half) < 0.015 or not np.allclose(np.abs(local), half, atol=0.015):
        return None
    return center, rot, corners, half


def prop_signals(m, sl, sites, kinds, plane):
    """Measured tracks, inferred boxes and proximity only. Never infer a measured load."""
    n = len(sites)
    t = m.time[sl]
    score = np.zeros((n, len(INTERACTIONS)))
    closest = np.full(n, np.inf)
    seat = np.full((n, 3), np.nan)
    props = []
    palms = sites[:, kinds == "palm"]
    trunk = m.xyz[sl, m.root]
    upper = [i for i in m.human if m.names[i].endswith(("Arm", "Shoulder"))]
    for idx in m.props:
        name = m.names[idx]
        data = prop_geometry(m, idx, sl)
        if data is None:
            props.append(dict(name=name, geometry="missing"))
            continue
        center, rot, corners, extent = data
        props.append(
            dict(name=name, geometry="reconstructed", track="observed", half_extents_m=extent.tolist())
        )

        def gap(points):
            q = (points - center[:, None]) @ rot
            return np.linalg.norm(np.maximum(np.abs(q) - extent, 0), axis=-1)

        track_v = velocity(center, t)
        speed = np.linalg.norm(track_v, axis=1)
        hands = gap(palms).min(1) if palms.shape[1] else np.full(n, np.inf)
        contact = np.minimum(hands, gap(m.xyz[sl, upper]).min(1)) if upper else hands
        closest = np.minimum(closest, contact)
        touch = np.clip(1 - contact / 0.21, 0, 1)
        held = np.clip(1 - hands / 0.21, 0, 1)
        top, bottom = corners[:, :, 2].max(1), corners[:, :, 2].min(1)
        height = bottom - plane
        raised = np.clip((height - 0.04) / 0.08, 0, 1)
        moving = np.clip((speed - 0.03) / 0.12, 0, 1)
        vec = center[:, :2] - trunk[:, :2]
        projection = (vec * track_v[:, :2]).sum(1) / np.maximum(
            0.01, np.linalg.norm(vec, axis=1) * speed
        )
        near_foot = gap(sites[:, kinds == "foot"]).min(1)
        # Missing height must not erase independently observed hand proximity.
        touch = np.fmax(touch, np.clip(1 - near_foot / 0.075, 0, 1) * np.clip((top - plane) / 0.1, 0, 1))
        # The hip is above a potential seat, not a point directly on its surface.
        contact_hip = trunk.copy()
        contact_hip[:, 2] -= 0.105
        dist_hip = gap(contact_hip[:, None])[:, 0]
        sitting = np.clip(1 - dist_hip / 0.18, 0, 1) * np.clip(
            1 - np.abs(contact_hip[:, 2] - top) / 0.16, 0, 1
        )
        close = sitting > 0.35
        seat[close] = contact_hip[close]
        seat[close, 2] = top[close]
        push_base = np.minimum(np.clip(1 - contact / 0.21, 0, 1), moving) * (1 - raised)
        hypothesis = np.c_[
            np.fmax(touch, sitting),
            np.minimum(held, raised),
            push_base * np.clip(0.5 + projection, 0, 1),
            push_base * np.clip(0.5 - projection, 0, 1),
            sitting,
            np.zeros(n),
        ]
        score = np.maximum(score, np.nan_to_num(hypothesis))
    closest[~np.isfinite(closest)] = np.nan
    return score, closest, seat, props
