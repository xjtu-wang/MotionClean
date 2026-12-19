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


def contact_events(xyz, names, kinds, sides, t, frames, speed_limit=0.27, min_s=0.075, *, vectors=None):
    speed = np.linalg.norm(velocity(xyz, t) if vectors is None else vectors, axis=-1)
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
        if event["part"] == "foot" and hasattr(m, "xyz"):
            a, b = np.searchsorted(m.frames, [event["start"], event["end"]])
            event["pelvis_m"] = float(np.median(m.xyz[a:b, m.root, 2]))
        if event["part"] != "foot" or m.source != "hold" or not event["site"].endswith("_Estimated"):
            continue
        a, b = np.searchsorted(m.frames, [event["start"], event["end"]])
        normal = float(np.median(m.world[a:b, m.names.index(event["site"]), 2, 2]))
        event["normal_dot_up"] = normal
        event["terrain_candidate"] = normal >= min_up
        if not event["terrain_candidate"]:
            event["level_warning"] = "sole_tilt_ambiguous"


def _parked_foot(event, candidates, tolerance):
    """No transfer when the other side holds the lower level for the whole event."""
    if "end" not in event:
        return False
    a, b = event["start"], event["end"]
    z = event["position"][2]
    return any(
        e["side"] != event["side"]
        and e["start"] <= a
        and e.get("end", a) >= b
        and e["position"][2] < z - max(0.07, 1.5 * tolerance)
        and e.get("excursion_m", 0) < 0.09
        for e in candidates
    )


def _vertical_excursions(candidates, tolerance):
    """A temporary second level at the same footprint lacks spatial evidence.

    Both feet can pause in air or ride a moving platform. Require a separate
    spatial witness before counting that pause as a stationary higher floor.
    """
    by_site = {}
    for event in candidates:
        if "pelvis_m" in event and "end" in event and "site" in event:
            by_site.setdefault(event["site"], []).append(event)
    for series in by_site.values():
        series.sort(key=lambda event: event["start"])
        for before, high, after in zip(series, series[1:], series[2:]):
            p = np.asarray([e["position"] for e in (before, high, after)])
            if (
                p[1, 2] - max(p[0, 2], p[2, 2]) <= max(0.095, 2 * tolerance)
                or abs(p[2, 2] - p[0, 2]) > tolerance
                or np.linalg.norm(p[[0, 2], :2] - p[1, :2], axis=1).max() > tolerance
            ):
                continue
            if any(
                e["side"] != high["side"]
                and abs(e["position"][2] - p[1, 2]) <= tolerance
                and e["start"] < high["end"]
                and e.get("end", 0) > high["start"]
                for e in candidates
            ):
                high["level_warning"] = "vertical_excursion_without_spatial_witness"
                high["unconfirmed_range"] = [before["end"], after["start"]]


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
    for event in keep:
        if event.get("level_warning") in (
            "raised_without_transfer",
            "vertical_excursion_without_spatial_witness",
        ):
            event.pop("level_warning")
            event.pop("unconfirmed_range", None)
    parked = [e for e in keep if _parked_foot(e, keep, tolerance)]
    for event in parked:
        event["level_warning"] = "raised_without_transfer"
    keep = [e for e in keep if e.get("level_warning") != "raised_without_transfer"]
    _vertical_excursions(keep, tolerance)
    unconfirmed = sum("unconfirmed_range" in e for e in keep)
    keep = [e for e in keep if "unconfirmed_range" not in e]
    default = dict(
        terrain="unknown",
        levels=[],
        slope=None,
        reason="insufficient_support",
        drift_m=None,
        parked_events=len(parked),
        unconfirmed_vertical_events=unconfirmed,
    )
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
        # Bilateral bands alone do not show a transfer. Check that the pelvis
        # follows the distinct levels when the original recording is available.
        if all("pelvis_m" in e for e in keep):
            pelvis = np.array([e["pelvis_m"] for e in keep])
            rise = np.median(pelvis[reliable[-1]]) - np.median(pelvis[reliable[0]])
            if rise < 0.35 * (levels[-1] - levels[0]):
                return dict(out, reason="height_bands_without_pelvis_transfer")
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
    """Infer an oriented box from eight distinct local corners. Keep gaps local."""
    tips = [j for j in m.subtree(i) if m.names[j].endswith("_tip")]
    if len(tips) != 8:
        return None
    center = m.xyz[sl, i]
    rot = m.world[sl, i]
    corners = m.xyz[sl, tips]
    local = (corners - center[:, None]) @ rot
    valid = np.isfinite(local).all((1, 2))
    if not valid.any():
        return None
    # Eight copies of a single corner do not describe an observable surface.
    octants = (local > 0).astype(np.int8) @ np.array([1, 2, 4])
    valid &= (np.sort(octants, axis=1) == np.arange(8)).all(1)
    if not valid.any():
        return None
    half = np.median(np.abs(local[valid]), axis=(0, 1))
    valid &= (np.abs(np.abs(local) - half) <= 0.015).all((1, 2))
    if np.min(half) < 0.015 or not valid.any():
        return None
    return (
        np.where(valid[:, None], center, np.nan),
        np.where(valid[:, None, None], rot, np.nan),
        np.where(valid[:, None, None], corners, np.nan),
        half,
    )


def signed_box_distance(local, extent):
    """Signed metric distance to a box. Negative values are inside."""
    q = np.abs(local) - extent
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(axis=-1), 0)


def _track_velocity(points, t, visible):
    """No filtering across a missing object sample."""
    out = np.full_like(points, np.nan)
    for a, b in ranges(visible):
        out[a:b] = velocity(points[a:b], t[a:b])
    return out


def _sustained(mask, dt, seconds):
    out = np.zeros(len(mask), bool)
    for a, b in ranges(mask):
        if (b - a) * dt >= seconds - 1e-9:
            out[a:b] = True
    return out


def _paired_reach(palms, trunk, t):
    """Risk hint only. A moving, extended bimanual pose can also be a mime."""
    if palms.shape[1] != 2 or len(t) < 2:
        return np.zeros(len(t), bool)
    v = velocity(palms, t)
    rel = palms[:, :, :2] - trunk[:, None, :2]
    same_side = (rel[:, 0] * rel[:, 1]).sum(1) > 0
    extended = np.linalg.norm(rel, axis=2).min(1) > 0.40
    coupled = np.linalg.norm(v[:, 0] - v[:, 1], axis=1) < 0.24
    # Both hands rising or lowering with a crouch is weak evidence of a push.
    mean = v.mean(1)
    horizontal = np.linalg.norm(mean[:, :2], axis=1)
    moving = (horizontal > 0.12) & (np.abs(mean[:, 2]) < 0.75 * horizontal)
    return _sustained(same_side & extended & coupled & moving, np.median(np.diff(t)), 0.24)


def prop_signals(m, sl, sites, kinds, plane, *, diagnostics=None):
    """Score a tracked box using only its own surface, velocity and witnesses.

    Distances are to estimated landmarks. Penetration and lag are conflicts
    between hypotheses, never a human-corruption verdict or proof of a load.
    """
    n = len(sites)
    t = m.time[sl]
    dt = np.median(np.diff(t)) if n > 1 else 0.0
    scores = np.zeros((n, len(m.props), len(INTERACTIONS)))
    closest = np.full(n, np.nan)
    seat = np.full((n, 3), np.nan)
    seat_strength = np.zeros(n)
    props = []
    palms = sites[:, kinds == "palm"]
    trunk = m.xyz[sl, m.root]
    upper = [i for i in m.human if m.names[i].endswith(("Arm", "Shoulder"))]
    witnesses = np.concatenate((palms, m.xyz[sl, upper]), axis=1)
    witness_v = velocity(witnesses, t) if m.props and witnesses.shape[1] else None
    paired = _paired_reach(palms, trunk, t)
    observed = np.full(n, bool(m.props and palms.shape[1] == 2), bool)
    gaps, deep, remote, timing = (np.zeros(n, bool) for _ in range(4))
    for k, idx in enumerate(m.props):
        name = m.names[idx]
        data = prop_geometry(m, idx, sl)
        if data is None:
            props.append(dict(name=name, geometry="missing"))
            observed[:] = False
            if sum(m.names[j].endswith("_tip") for j in m.subtree(idx)) == 8:
                gaps[:] = True
            continue
        center, rot, corners, extent = data
        visible = np.isfinite(center).all(1)
        observed &= visible
        gaps |= ~visible
        props.append(
            dict(
                name=name,
                geometry="reconstructed",
                track="observed",
                half_extents_m=extent.tolist(),
                missing_frames=int((~visible).sum()),
            )
        )

        def local(points):
            return (points - center[:, None]) @ rot

        track_v = _track_velocity(center, t, visible)
        speed = np.linalg.norm(track_v, axis=1)
        moving = np.clip((speed - 0.03) / 0.12, 0, 1)
        top, bottom = corners[:, :, 2].max(1), corners[:, :, 2].min(1)
        raised = np.clip((bottom - plane - 0.04) / 0.08, 0, 1)
        contact, held, follow = (np.zeros(n) for _ in range(3))
        penetration = np.zeros(n, bool)
        if witnesses.shape[1]:
            loc = local(witnesses)
            signed = signed_box_distance(loc, extent)
            closest = np.fmin(closest, signed.min(1))
            penetration = (signed < -0.06).any(1)
            deep |= penetration
            proximity = np.clip(1 - np.abs(signed) / 0.08, 0, 1)
            # Relative velocity in object coordinates includes the effect of rotation.
            rel_speed = np.linalg.norm(_track_velocity(loc, t, visible), axis=2)
            contact = proximity.max(1)
            along = np.einsum("nki,ni->nk", witness_v, track_v)
            matching = (rel_speed < 0.20) & (speed[:, None] > 0.09) & (along > 0.4 * speed[:, None] ** 2)
            # Signed distance is evaluated per witness. No mixing a stationary
            # near hand with a remote but co-moving elbow or another object.
            linked = np.where(matching, proximity, 0)
            # Motion tangent to the contacted face is not axial manipulation.
            axis = (np.abs(loc) - extent).argmax(2)
            local_v = np.einsum("ni,nij->nj", track_v, rot)
            normal_speed = np.take_along_axis(local_v, axis, axis=1)
            follow = np.where(np.abs(normal_speed) > 0.35 * speed[:, None], linked, 0).max(1)
            if palms.shape[1]:
                held = linked[:, : palms.shape[1]].max(1)
                # A hand can move with a misregistered box while remaining
                # just outside the contact band. That is not a clean negative.
                far = (np.abs(signed).min(1) > 0.045) & matching[:, : palms.shape[1]].any(1)
                remote |= _sustained(far, dt, 0.18)
            lag = (contact > 0.4) & (speed > 0.12) & (linked.max(1) == 0)
            timing |= _sustained(lag, dt, 0.10)

        near_foot = np.abs(signed_box_distance(local(sites[:, kinds == "foot"]), extent)).min(1)
        # A missing floor does not erase independent hand contact.
        touch = np.fmax(
            contact, np.clip(1 - near_foot / 0.075, 0, 1) * np.clip((top - plane) / 0.1, 0, 1)
        )
        contact_hip = trunk.copy()
        contact_hip[:, 2] -= 0.105
        hip_gap = signed_box_distance(local(contact_hip[:, None]), extent)[:, 0]
        sitting = np.clip(1 - np.abs(hip_gap) / 0.10, 0, 1) * np.clip(
            1 - np.abs(contact_hip[:, 2] - top) / 0.10, 0, 1
        )
        sitting = np.where((speed < 0.10) & ~penetration, sitting, 0)
        close = (sitting > np.maximum(0.40, seat_strength)) & _sustained(sitting > 0.40, dt, 0.20)
        seat_strength[close] = sitting[close]
        seat[close] = contact_hip[close]
        seat[close, 2] = top[close]
        vec = center[:, :2] - trunk[:, :2]
        projection = (vec * track_v[:, :2]).sum(1) / np.maximum(
            0.01, np.linalg.norm(vec, axis=1) * speed
        )
        push_base = np.minimum(follow, moving) * (1 - raised)
        hypothesis = np.c_[
            np.fmax(touch, sitting),
            np.minimum(held, raised),
            np.where(projection > 0.35, push_base, 0),
            np.where(projection < -0.35, push_base, 0),
            sitting,
            np.zeros(n),
        ]
        hypothesis[penetration | ~visible] = 0
        scores[:, k] = np.nan_to_num(hypothesis)
    if diagnostics is not None:
        conflict = gaps | deep | remote | timing
        diagnostics.update(
            prop_scores=scores,
            prop_observed=observed & ~conflict,
            prop_gap=gaps,
            prop_deep=deep,
            prop_remote=remote,
            prop_timing=timing,
            paired_reach=paired,
        )
    return scores.max(1, initial=0), closest, seat, props
