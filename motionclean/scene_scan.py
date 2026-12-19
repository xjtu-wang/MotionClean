"""B: segment before differentiating. Only the quality mask flows from A into B."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d

from .core import edge_mask, interval, ranges
from .dynamics import Contact, centroidal, human_segments, solve_frame
from .geometry import (
    INTERACTIONS,
    TERRAINS,
    body_sites,
    contact_events,
    infer_terrain,
    mark_level_candidates,
    prop_signals,
    support_margin,
)

SUPPORT = ("unassessed", "uncertain", "compatible", "dependent")
VARIANTS = ("S", "G", "G+D", "G+V", "G+D+V")


@dataclass(frozen=True)
class SceneConfig:
    speed_limit: float = 0.27
    min_contact_s: float = 0.075
    tolerance: float = 0.045
    friction: float = 0.6
    smooth_s: float = 0.075
    semantic: float = 0.40
    dynamic_limit: float = 0.14
    dynamics_hz: float = 12.0
    bridge_s: float = 0.18
    transition_s: float = 0.38
    min_sole_up: float = 2**-0.5

    def __post_init__(self):
        if (
            not all(np.isfinite(v) for v in vars(self).values())
            or self.friction < 0
            or self.dynamic_limit <= 0
            or min(self.bridge_s, self.transition_s) < 0
            or min(self.smooth_s, self.tolerance, self.min_contact_s, self.speed_limit, self.dynamics_hz)
            <= 0
        ):
            raise ValueError("invalid scene parameters")
        if not (-1 <= self.min_sole_up <= 1 and 0 < self.semantic <= 1):
            raise ValueError("invalid evidence thresholds")


def _persistence(mask, minimum):
    out = np.zeros_like(mask)
    for a, b in ranges(mask):
        if b - a >= minimum:
            out[a:b] = True
    return out


def _plane(pts, active, feet, fit, t, config):
    """Assign at most one constant height per stationary level. Never lock a foot to the floor."""
    n = len(pts)
    levels = np.asarray(fit["levels"])
    plane = np.full(n, np.nan)
    terrain = np.full(n, TERRAINS.index(fit["terrain"]), dtype=np.int8)
    edge = np.zeros(n, bool)
    if not levels.size:
        return plane, terrain, edge
    if len(levels) == 1:
        plane[:] = levels[0]
        return plane, terrain, edge
    score = np.stack(
        [((np.abs(pts[:, feet, 2] - z) < config.tolerance) & active[:, feet]).sum(1) for z in levels],
        axis=1,
    )
    both = (score > 0).sum(1) > 1
    if score.any():
        nearest = distance_transform_edt(~score.any(1), return_distances=False, return_indices=True)[0]
        chosen = score.argmax(1)[nearest]
        plane = levels[chosen]
        if fit["terrain"] == "multiple_levels":
            switch = np.r_[False, np.diff(chosen) != 0]
            dt = np.median(np.diff(t))
            edge = (
                maximum_filter1d(
                    (switch | both).astype(int), max(1, round(2 * config.transition_s / dt) + 1)
                )
                > 0
            )
            terrain[~edge] = TERRAINS.index("single_plane")
    return plane, terrain, edge


def scene_features(m, quality_mask, config=SceneConfig(), cut_edges=None):
    start = perf_counter()
    n = len(m.time)
    if np.shape(quality_mask) != (n,) or not np.isin(quality_mask, [0, 1, 2]).all():
        raise ValueError("invalid quality mask")
    sites, names, kinds, sides = body_sites(m)
    feet = kinds == "foot"
    spans = np.full(n, -1, dtype=np.int32)
    cuts = edge_mask(m.frames, cut_edges) | ~m.clock_valid

    def blank(*dims):
        return np.full((n, *dims), np.nan)

    cache = dict(
        frame=m.frames,
        time=m.time,
        dt=np.array(m.dt),
        quality=np.array(quality_mask, copy=True),
        cut_edges=cuts,
        valid=m.valid,
        clock_valid=m.clock_valid,
        prop_valid=np.column_stack(list(m.prop_valid.values())) if m.props else np.empty((n, 0), bool),
        span=spans,
        sites=sites,
        names=names,
        kinds=kinds,
        sides=sides,
        active=np.zeros(sites.shape[:2], bool),
        speed=blank(len(names)),
        terrain=np.zeros(n, np.int8),
        plane=blank(),
        edge=np.zeros(n, bool),
        com=blank(3),
        acc=blank(3),
        velocity=blank(3),
        static_margin=blank(),
        semantics=blank(len(INTERACTIONS)),
        nearest_prop=blank(),
        seat=blank(3),
        derivative_ok=np.zeros(n, bool),
        proposal_guard=np.zeros(n, bool),
        span_height=blank(),
        has_props=np.array(False),
    )
    contacts = []
    fits = []
    v_seconds = 0.0
    d_seconds = 0.0
    for span, (a, b) in enumerate(m.pieces(quality_mask != 2, cuts)):
        sl = slice(a, b)
        spans[sl] = span
        t = m.time[sl]
        cache["span_height"][sl] = np.quantile(np.ptp(m.xyz[sl][:, m.human, 2], axis=1), 0.95)
        if b - a < 5:
            fits.append(
                dict(
                    span=span, reason="short_span", start=int(m.frames[a]), end=int(m.frames[b - 1]) + 1
                )
            )
            continue
        speed, active, events = contact_events(
            sites[sl], names, kinds, sides, t, m.frames[sl], config.speed_limit, config.min_contact_s
        )
        cache["speed"][sl] = speed
        cache["active"][sl] = active
        mark_level_candidates(m, events, config.min_sole_up)
        fit = infer_terrain(events, config.tolerance)
        plane, terrain, edge = _plane(sites[sl], active, feet, fit, t, config)
        cache["plane"][sl], cache["terrain"][sl], cache["edge"][sl] = plane, terrain, edge
        guard = max(1, round(0.072 / m.dt))
        if b - a > 2 * guard:
            cache["proposal_guard"][a + guard : b - guard] = True
        for e in events:
            e["span"] = span
            if fit["levels"]:
                level = min(fit["levels"], key=lambda z: abs(z - e["position"][2]))
                if abs(level - e["position"][2]) <= config.tolerance:
                    e["surface"] = "horizontal_candidate"
                    e["level_m"] = level
            contacts.append(e)
        tic = perf_counter()
        v, dist, seat, objects = prop_signals(m, sl, sites[sl], kinds, plane)
        if any(o["geometry"] == "reconstructed" for o in objects):
            cache["has_props"] = np.array(True)
        v_seconds += perf_counter() - tic
        cache["semantics"][sl], cache["nearest_prop"][sl], cache["seat"][sl] = v, dist, seat
        fits.append(
            dict(span=span, start=int(m.frames[a]), end=int(m.frames[b - 1]) + 1, objects=objects, **fit)
        )
        tic = perf_counter()
        body = human_segments(m, sl)
        if body is not None:
            centers, mass = body
            if np.allclose(np.diff(t), m.dt, atol=m.dt * 1e-4):
                d = centroidal(t, centers, None, mass, None, config.smooth_s)
                for field in ("com", "acc", "velocity"):
                    cache[field][sl] = d[field]
                g = d["guard"]
                if b - a > 2 * g:
                    cache["derivative_ok"][a + g : b - g] = True
                pts = sites[sl][:, feet]
                cache["static_margin"][sl] = (
                    support_margin(d["com"], pts, np.ones(pts.shape[:2], bool)) - 0.045
                )
        d_seconds += perf_counter() - tic
    assets = {
        "object": "observed" if m.props else "missing",
        "trajectory": "observed" if m.props else "missing",
        "geometry": "reconstructed"
        if any(o["geometry"] == "reconstructed" for f in fits for o in f.get("objects", []))
        else "missing",
        "contact": "reconstructed" if contacts else "missing",
        "friction": "missing",
        "load": "missing",
        "clock": "observed" if m.clock == "measured" else "reconstructed",
        "coordinates": "observed",
        "com": "reconstructed" if np.isfinite(cache["com"]).any() else "missing",
        "inertia": "missing",
        "video": "missing",
    }
    evidence = dict(
        contacts=contacts,
        fits=fits,
        assets=assets,
        provenance={
            "object": "BVH prop channels",
            "geometry": "inferred bounding extents from corner tips",
            "contact": "low-speed landmark and level hypotheses",
            "friction": "sensitivity assumptions only",
            "load": "unmeasured",
            "clock": m.clock,
            "coordinates": f"{m.up} up, {m.scale} m per unit",
            "com": "diagnostic segment midpoint mass prior",
            "inertia": "no measured segment inertias",
        },
        time_s=dict(G=perf_counter() - start - v_seconds - d_seconds, V=v_seconds, centroidal=d_seconds),
    )
    return cache, evidence


def replay_dynamics(f, config=SceneConfig(), every_frame=False):
    """Recompute friction/contact sensitivity without FK or raw-data access."""
    tic = perf_counter()
    n = len(f["time"])
    step = 1 if every_frame else max(1, round(1 / float(f["dt"]) / config.dynamics_hz))
    d = np.full(n, np.nan)
    seat = np.full(n, np.nan)
    impact = np.full(n, np.nan)
    status = np.full(n, "not_sampled", dtype="<U20")
    eligible = f["derivative_ok"] & np.isfinite(f["plane"]) & (f["span"] >= 0)
    grounded = f["active"] & (np.abs(f["sites"][:, :, 2] - f["plane"][:, None]) <= config.tolerance)
    starts = np.flatnonzero(np.r_[False, np.diff(grounded.any(1).astype(int)) > 0])
    land = set(int(i) for i in starts)
    scheduled = np.zeros(n, bool)
    for a, b in ranges(eligible, f["frame"], f["time"], float(f["dt"])):
        scheduled[a:b:step] = True
    indices = np.union1d(np.flatnonzero(scheduled), starts)
    for i in indices[eligible[indices]]:
        contacts = []
        for k in np.flatnonzero(grounded[i]):
            point = f["sites"][i, k].copy()
            point[2] = f["plane"][i]
            contacts.append(Contact(point, mu=config.friction, name=str(f["names"][k])))
        c = f["com"][i]
        h = float(f["span_height"][i] if "span_height" in f else f["height"])
        if not np.isfinite(c).all() or not h > 0:
            status[i] = "missing_com"
            continue

        def run(points):
            return solve_frame(c, f["acc"][i], None, points, h)

        res = run(contacts)
        status[i] = res["status"]
        if res["residual"] is not None:
            d[i] = res["residual"]
        if np.isfinite(f["seat"][i]).all():
            alternative = run(
                contacts + [Contact(f["seat"][i], mu=config.friction, name="seat_hypothesis")]
            )
            if alternative["residual"] is not None:
                seat[i] = alternative["residual"]
        if i in land:
            half = max(1, round(0.035 / float(f["dt"])))
            a, b = i - half, i + half
            if (
                a >= 0
                and b < n
                and f["span"][a] == f["span"][i] == f["span"][b]
                and eligible[a : b + 1].all()
            ):
                # Linear impulse only. Contact points are admitted only while grounded.
                from .dynamics import impulse

                slots = [
                    [Contact(f["sites"][j, k], mu=config.friction) for k in np.flatnonzero(grounded[j])]
                    for j in range(a, b + 1)
                ]
                sl = slice(a, b + 1)
                check = impulse(f["com"][sl], f["velocity"][sl], None, slots, h, f["time"][sl])
                if check["residual"] is not None:
                    impact[i] = check["residual"]
    return dict(
        dynamic=d,
        alternative=seat,
        impact=impact,
        d_status=status,
        grounded=grounded,
        d_elapsed=np.array(perf_counter() - tic),
        mu=np.array(config.friction),
        contact_tol=np.array(config.tolerance),
    )


def classify(f, config=SceneConfig(), variant="G+D+V", trigger=None):
    if variant not in VARIANTS:
        raise ValueError(variant)
    dt = float(f["dt"])
    n = len(f["frame"])
    support = np.zeros(n, np.int8)
    interactions = np.zeros(n, np.uint8)
    conflict = np.zeros(n, bool)
    if trigger is None:
        trigger = np.ones(n, bool)
    if "+D" in variant and (
        not np.isclose(config.friction, float(f["mu"]))
        or not np.isclose(config.tolerance, float(f["contact_tol"]))
    ):
        raise ValueError("replay_dynamics required after friction or tolerance change")
    for span in np.unique(f["span"][f["span"] >= 0]):
        ids = np.flatnonzero(f["span"] == span)
        sl = slice(ids[0], ids[-1] + 1)
        size = max(1, round(2 * config.bridge_s / dt) + 1)
        guard = f["proposal_guard"][sl]
        base = f["terrain"][sl] == TERRAINS.index("single_plane")
        feet = f["kinds"] == "foot"
        grounded = f["active"][sl] & (
            np.abs(f["sites"][sl, :, 2] - f["plane"][sl, None]) <= config.tolerance
        )
        nearby = maximum_filter1d(grounded.any(1).astype(int), size) > 0
        status = np.ones(len(ids), np.int8)
        if variant == "S":
            val = f["static_margin"][sl]
            status[np.isfinite(val) & (val <= 0)] = 2
            status[np.isfinite(val) & (val > 0)] = 3
        else:
            status[base & nearby & guard] = 2
            # A known transition is a geometry candidate. No counterfactual dependency
            # is asserted without independent support/inertia evidence.
            status[f["edge"][sl]] = 1
            if "+D" in variant:
                high = (f["dynamic"][sl] > config.dynamic_limit) | (f["d_status"][sl] == "solver_failed")
                disagreement = (
                    maximum_filter1d(high.astype(int), max(1, round(1 / config.dynamics_hz / dt))) > 0
                )
                conflict[sl] = disagreement & trigger[sl] & (status == 2)
                status[conflict[sl]] = 1
            if "+V" in variant:
                for bit in range(len(INTERACTIONS)):
                    raw = f["semantics"][sl, bit] >= config.semantic
                    keep = _persistence(raw, max(2, round(0.09 / dt)))
                    interactions[sl] |= (keep & trigger[sl]).astype(np.uint8) << bit
            # Hand-only support hypotheses require separate policy review.
            hand = grounded[:, ~feet].any(1) & ~grounded[:, feet].any(1)
            status[hand] = 1
        support[sl] = status
    return dict(support=support, interaction_bits=interactions, conflict=conflict)


def interaction_names(bits, has_props):
    return [name for k, name in enumerate(INTERACTIONS) if bits & (1 << k)] or (
        ["none"] if has_props else ["unknown"]
    )


def scene_intervals(f, assets):
    out = []
    n = len(f["frame"])
    keys = np.c_[f["support"], f["terrain"], f["interaction_bits"], f["conflict"], f["span"], f["plane"]]
    cuts = (np.diff(np.nan_to_num(keys, nan=-9999.0), axis=0) != 0).any(1) | (np.diff(f["frame"]) != 1)
    edges = np.r_[0, np.flatnonzero(cuts) + 1, n]
    for a, b in zip(edges, edges[1:]):
        start, end = interval(f["frame"], a, b)
        code = int(f["support"][a])
        bits = int(f["interaction_bits"][a])
        if not code:
            reason = "corrupt_or_unreadable"
        elif f["conflict"][a]:
            reason = "force_residual_or_solver"
        elif f["edge"][a]:
            reason = "level_transition"
        elif code == 2:
            reason = "geometry_consistent"
        else:
            reason = "insufficient_or_ambiguous_support"
        values = f["dynamic"][a:b]
        measured = values[np.isfinite(values)]
        out.append(
            dict(
                start=start,
                end=end,
                flat_support=SUPPORT[code],
                terrain=TERRAINS[f["terrain"][a]],
                interaction=interaction_names(bits, bool(f["has_props"])) if code else ["unknown"],
                assets=assets if code else {k: "missing" for k in assets},
                evidence_span=int(f["span"][a]),
                plane_m=None if not np.isfinite(f["plane"][a]) else float(f["plane"][a]),
                confidence="low" if code in (0, 1) else "geometry_only",
                reason=reason,
                dynamic_n=len(measured),
                force_residual_p95=float(np.quantile(measured, 0.95)) if len(measured) else None,
                moment_residual=None,
            )
        )
        if b < n and f["frame"][b] > end:
            out.append(
                dict(
                    start=end,
                    end=int(f["frame"][b]),
                    flat_support="unassessed",
                    terrain="unknown",
                    interaction=["unknown"],
                    assets={k: "missing" for k in assets},
                    reason="missing_frames",
                )
            )
    return out


def scene_scan(m, quality_mask, config=SceneConfig(), every_frame=False, cut_edges=None):
    f, evidence = scene_features(m, quality_mask, config, cut_edges)
    f.update(replay_dynamics(f, config, every_frame))
    f.update(classify(f, config))
    evidence["time_s"]["D"] = float(f["d_elapsed"])
    return f, dict(evidence, scene_intervals=scene_intervals(f, evidence["assets"]))
