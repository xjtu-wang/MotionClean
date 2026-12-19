"""B: segment before differentiating. Only the quality mask flows from A into B."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter1d

from .core import edge_mask, interval, ranges
from .dynamics import Contact, G, centroidal, human_segments, solve_frame
from .geometry import (
    INTERACTIONS,
    TERRAINS,
    body_sites,
    contact_events,
    infer_terrain,
    mark_level_candidates,
    prop_signals,
    support_margin,
    velocity,
)
from .hoi_v4 import legacy_features
from .kinematics import parabola
from .local_terrain import FIELDS, local_planes

SUPPORT = ("unassessed", "uncertain", "compatible", "dependent")
VARIANTS = ("S", "G", "G+D", "G+V", "G+D+V")
B_VARIANTS = VARIANTS + ("HOI_sem", "HOI_kin", "HOI_v4", "G+v4", "fusion")
B_ABLATIONS = tuple(
    "fusion-no-" + name
    for name in (
        "sem",
        "seat",
        "step",
        "jump",
        "platform",
        "D",
        "V",
        "slide",
    )
)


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

    terrain_mode: str = "local"
    posture_review: bool = True
    verify_empty: bool = False
    guard_empty: bool = False

    @classmethod
    def from_snapshot(cls, params):
        return cls(**{"terrain_mode": "global", **params})

    def __post_init__(self):
        if type(self.guard_empty) is not bool or (self.guard_empty and not self.verify_empty):
            raise ValueError("guard_empty requires verify_empty")
        if type(self.verify_empty) is not bool:
            raise ValueError("invalid no-contact replay option")
        if self.terrain_mode not in ("local", "global") or type(self.posture_review) is not bool:
            raise ValueError("invalid terrain mode")
        if (
            not all(np.isfinite(v) for k, v in vars(self).items() if k != "terrain_mode")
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


def scene_features(m, quality_mask, config=SceneConfig(), cut_edges=None, *, velocity_probe=None):
    start = perf_counter()
    n = len(m.time)
    quality_mask = np.asarray(quality_mask)
    if np.shape(quality_mask) != (n,) or not np.isin(quality_mask, [0, 1, 2]).all():
        raise ValueError("invalid quality mask")
    sites, names, kinds, sides = body_sites(m)
    feet = kinds == "foot"
    # If only a toe endpoint exists, the ankle projection also belongs to the
    # static baseline. It is not a new contact or a measured heel.
    ankles = [
        m.names.index(side + "Ankle")
        for side in ("Left", "Right")
        if side + "Ankle" in m.names and side + "SoleHeel_Estimated" not in m.names
    ]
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
        site_velocity=blank(len(names), 3),
        terrain=np.zeros(n, np.int8),
        plane=blank(),
        edge=np.zeros(n, bool),
        com=blank(3),
        acc=blank(3),
        velocity=blank(3),
        static_margin=blank(),
        semantics=blank(len(INTERACTIONS)),
        prop_scores=np.zeros((n, len(m.props), len(INTERACTIONS))),
        nearest_prop=blank(),
        seat=blank(3),
        derivative_ok=np.zeros(n, bool),
        proposal_guard=np.zeros(n, bool),
        span_height=blank(),
        has_props=np.array(False),
    )
    for key in (
        "prop_observed",
        "prop_gap",
        "prop_deep",
        "prop_remote",
        "prop_timing",
        "paired_reach",
        "parked_foot",
        "unconfirmed_lift",
    ):
        cache[key] = np.zeros(n, bool)
    if config.terrain_mode == "local":
        for key in FIELDS:
            cache[key] = np.zeros(n, bool)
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
        vectors = velocity(sites[sl], t)
        if velocity_probe is not None:
            # Diagnostic replays only. Each call sees one intact span.
            vectors = velocity_probe(sites[sl], t, kinds, vectors)
        cache["site_velocity"][sl] = vectors
        speed, active, events = contact_events(
            sites[sl],
            names,
            kinds,
            sides,
            t,
            m.frames[sl],
            config.speed_limit,
            config.min_contact_s,
            vectors=cache["site_velocity"][sl],
        )
        cache["speed"][sl] = speed
        cache["active"][sl] = active
        mark_level_candidates(m, events, config.min_sole_up)
        if config.terrain_mode == "global":
            fit = infer_terrain(events, config.tolerance)
            plane, terrain, edge = _plane(sites[sl], active, feet, fit, t, config)
        else:
            plane, terrain, edge, fit, details = local_planes(
                m, sl, events, sites[sl], active, names, kinds, sides, config
            )
            for field, values in details.items():
                cache[field][sl] = values
        cache["plane"][sl], cache["terrain"][sl], cache["edge"][sl] = plane, terrain, edge
        guard = max(1, round(0.072 / m.dt))
        if b - a > 2 * guard:
            cache["proposal_guard"][a + guard : b - guard] = True
        for e in events:
            e["span"] = span
            if e.get("level_warning") == "raised_without_transfer":
                left, right = np.searchsorted(m.frames, [e["start"], e["end"]])
                cache["parked_foot"][left:right] = True
            if "unconfirmed_range" in e:
                left, right = np.searchsorted(m.frames, e["unconfirmed_range"])
                cache["unconfirmed_lift"][left:right] = True
                cache["terrain"][left:right] = TERRAINS.index("unknown")
            levels = fit["levels"]
            if config.terrain_mode == "local":
                i, j = np.searchsorted(m.frames, [e["start"], e["end"]])
                levels = np.unique(cache["plane"][i:j][cache["terrain"][i:j] == 1])
            if len(levels):
                level = min(levels, key=lambda z: abs(z - e["position"][2]))
                if abs(level - e["position"][2]) <= config.tolerance:
                    e["surface"] = "horizontal_candidate"
                    e["level_m"] = level
            contacts.append(e)
        tic = perf_counter()
        diagnostics = {}
        v, dist, seat, objects = prop_signals(m, sl, sites[sl], kinds, plane, diagnostics=diagnostics)
        for key, value in diagnostics.items():
            cache[key][sl] = value
        if m.props:
            cache["prop_gap"][sl] |= ~cache["prop_valid"][sl].all(1)
            cache["prop_observed"][sl] &= ~cache["prop_gap"][sl]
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
            times = np.diff(t)
            period = np.median(times)
            if np.max(np.abs(times - period)) <= 1e-4 * period and abs(period - m.dt) <= 1e-4 * m.dt:
                d = centroidal(t, centers, None, mass, None, config.smooth_s)
                for field in ("com", "acc", "velocity"):
                    cache[field][sl] = d[field]
                g = d["guard"]
                if b - a > 2 * g:
                    cache["derivative_ok"][a + g : b - g] = True
                pts = np.concatenate((sites[sl][:, feet], m.xyz[sl, ankles]), axis=1)
                cache["static_margin"][sl] = (
                    support_margin(d["com"], pts, np.ones(pts.shape[:2], bool)) - 0.045
                )
        d_seconds += perf_counter() - tic
    tic = perf_counter()
    legacy, legacy_evidence = legacy_features(m, spans)
    cache.update(legacy)
    legacy_seconds = perf_counter() - tic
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
        hoi_v4=legacy_evidence,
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
        time_s=dict(
            G=perf_counter() - start - v_seconds - d_seconds - legacy_seconds,
            V=v_seconds,
            centroidal=d_seconds,
            HOI_v4=legacy_seconds,
        ),
    )
    return cache, evidence


def _spans(f):
    ids = f["span"]
    yield from ranges(ids >= 0, cut_edges=np.r_[False, np.diff(ids) != 0])


def _contact_schedule(f, grounded, step, *, verify_empty=False):
    """Anchor sparse probes to source IDs. Changes, gaps and impact are local."""
    dt = float(f["dt"])
    n = len(grounded)
    dense, landing, gap, flight = (np.zeros(n, bool) for _ in range(4))
    for left, right in _spans(f):
        sl = slice(left, right)
        contact = grounded[sl].any(1)
        changed = np.r_[False, (grounded[sl][1:] != grounded[sl][:-1]).any(1)]
        dense[sl] = maximum_filter1d(changed.astype(np.uint8), 3) > 0
        landing[sl] = np.r_[False, ~contact[:-1] & contact[1:]]
        for start, end in ranges(~contact):
            if not start or end == len(contact):
                continue
            a, b = left + start, left + end
            if (b - a) * dt <= 0.12:
                dense[a:b] = True
                gap[a:b] = True
                continue
            trim = round(0.04 / dt)
            if (b - a) * dt > 1.25 or b - a - 2 * trim < max(6, np.ceil(0.16 / dt - 1e-9)):
                continue
            if not np.allclose(f["plane"][a - 1 : b + 1], f["plane"][a - 1], atol=1e-8, rtol=0):
                continue
            z = f["com"][a + trim : b - trim, 2]
            acc, rmse = parabola(z, dt)
            # A flat-topped hover can pass a single global parabola fit.
            # Check the local acceleration away from takeoff and landing.
            free = np.abs(f["acc"][a + trim : b - trim, 2] + G) < 0.35 * G
            if (
                -14 <= acc <= -5.5
                and rmse < 0.04
                and z.max() > max(z[0], z[-1]) + 0.02
                and free.mean() >= 0.70
                and not f["unconfirmed_lift"][a:b].any()
            ):
                flight[a:b] = True
    scheduled = (f["frame"] % step == 0) | dense
    extra = np.zeros(n, bool)
    if verify_empty:
        # The duration of a gap is not a certificate of free flight. Check
        # every previously unsolved no-contact sample, even on a long arc.
        # Keep the *original* sparse probes and their radius unchanged.
        extra = ~scheduled & ~grounded.any(1) & (f["span"] >= 0)
        dense |= extra
        scheduled |= extra
    return scheduled, dense, landing, gap, flight, extra


def _slide_evidence(f, grounded):
    """Test an isotropic, passive, fixed ground only when every candidate slips.

    A fixed heel, the other foot or a grounded hand could supply a balancing
    force. Shared motion can also be due to a camera or platform. This is a
    review cue, never a ground-truth contact or an A exclusion.
    """
    dt = float(f["dt"])
    n = len(grounded)
    travel, power = (np.full(n, np.nan) for _ in range(2))
    common = np.zeros(n, bool)
    review = np.zeros(n, bool)
    window = max(1, round(0.25 / dt))
    for a, b in _spans(f):
        sl = slice(a, b)
        on = grounded[sl]
        x = f["sites"][sl, :, :2]
        v = f["site_velocity"][sl, :, :2]
        speed = np.linalg.norm(v, axis=2)
        direction = np.where(on[:, :, None], v, 0).sum(1)
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
        along = np.einsum("nki,ni->nk", v, direction)
        aligned = on.any(1) & ((~on) | ((speed > 0.06) & (along >= 0.95 * speed))).all(1)
        if not aligned.any():
            continue
        # Require a long displacement while in the same contact, not just a
        # quickly moving foot swinging into or out of stance.
        disp = np.zeros_like(speed)
        for k in range(on.shape[1]):
            for i, j in ranges(on[:, k]):
                r = np.arange(i, j)
                dxy = x[np.minimum(r + window, j - 1), k] - x[np.maximum(r - window, i), k]
                disp[i:j, k] = np.linalg.norm(dxy, axis=1)
        travel[sl] = np.where(aligned, np.where(on, disp, np.inf).min(1), np.nan)
        work = np.einsum("nki,ni->nk", v, f["acc"][sl, :2])
        power[sl] = np.where(aligned, np.where(on, work, np.inf).min(1), np.nan)
        common[sl] = _persistence(aligned & (travel[sl] > 0.055), max(2, int(np.ceil(0.15 / dt))))
        review[sl] = _persistence(
            common[sl] & (power[sl] > 0.02) & f["derivative_ok"][sl],
            max(2, int(np.ceil(0.08 / dt))),
        )
    return dict(common_slide=common, slide_m=travel, slide_work_w_kg=power, slide_review=review)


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
    scheduled, dense, land, gap, flight, extra = _contact_schedule(
        f, grounded, step, verify_empty=config.verify_empty
    )
    slide = _slide_evidence(f, grounded)
    for i in np.flatnonzero(eligible & scheduled):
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
        if land[i]:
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
        d_stride=np.array(step),
        d_verify_empty=np.array(config.verify_empty),
        d_dense=dense,
        d_empty_extra=extra,
        contact_gap=gap,
        flight=flight,
        **slide,
        d_elapsed=np.array(perf_counter() - tic),
        mu=np.array(config.friction),
        contact_tol=np.array(config.tolerance),
    )


def _v4_flags(f, variant, omitted):
    out = np.zeros(len(f["frame"]), bool)
    terrain = np.zeros_like(out)
    if variant != "HOI_kin" and omitted != "sem":
        out |= f["v4_semantic"]
    if variant != "HOI_sem":
        if omitted != "seat":
            out |= f["v4_seat"]
        for key in ("step", "jump"):
            if omitted == key:
                continue
            out |= f["v4_" + key]
            terrain |= f["v4_" + key]
            if omitted != "platform":
                extension = f["v4_" + key + "_extension"]
                terrain |= extension
                if variant.startswith("fusion"):
                    # A stable high stretch can use a constant offset. Keep
                    # platform context without vetoing its whole interior.
                    extension = extension & (f["terrain"] != TERRAINS.index("single_plane"))
                out |= extension
    return out & (f["span"] >= 0), terrain & (f["span"] >= 0)


def _force_disagreement(f, sl, limit, *, guard_empty=False):
    high = (f["dynamic"][sl] > limit) | (f["d_status"][sl] == "solver_failed")
    stride = int(f["d_stride"])
    if stride == 1:
        return high
    # Densified switches have single-frame resolution. Never overwrite a
    # measured low residual with an adjacent high sparse sample.
    dense = f["d_dense"][sl]
    sparse = maximum_filter1d((high & ~dense).astype(np.uint8), stride) > 0
    propagate = ~dense & (f["d_status"][sl] == "not_sampled")
    if guard_empty:
        # Retain earlier intervals of disagreement in the optional one-way
        # audit. The extra point estimate is still recorded independently.
        propagate |= f["d_empty_extra"][sl]
    return high | (sparse & propagate & f["derivative_ok"][sl])


def _object_interactions(f, sl, config, trigger):
    """Apply persistence within each object. Lost samples never count as negatives."""
    minimum = max(2, round(0.09 / float(f["dt"])))
    gap = f["prop_gap"][sl]
    bits = np.zeros(len(gap), np.uint8)
    short = np.zeros(len(gap), bool)
    proposal = np.zeros(len(gap), bool)
    for scores in f["prop_scores"][sl].transpose(1, 0, 2):
        positive = scores >= config.semantic
        sustained = np.zeros(len(gap), bool)
        for bit, raw in enumerate(positive.T):
            keep = _persistence(raw, minimum)
            bits |= (keep & trigger).astype(np.uint8) << bit
            sustained |= keep
        witness = positive.any(1)
        short |= witness & ~sustained
        proposal |= witness
    # A partially observed touch might have reached the duration threshold
    # without the gap. Keep the evidence, but never fill in a contact label.
    blocked = maximum_filter1d(gap.astype(np.uint8), 2 * minimum - 1, mode="constant", cval=1) > 0
    incomplete = short & blocked
    proposal |= gap & (maximum_filter1d(proposal.astype(np.uint8), 3) > 0)
    observed = f["prop_observed"][sl] & ~short
    suspect = f["prop_deep"][sl] | f["prop_remote"][sl] | f["prop_timing"][sl]
    suspect |= ~observed & f["paired_reach"][sl]
    return (
        bits,
        observed & trigger,
        (suspect | gap | incomplete) & trigger,
        (proposal | suspect) & trigger,
        incomplete & trigger,
    )


def classify(f, config=SceneConfig(), variant="G+D+V", trigger=None):
    """Replay from immutable raw evidence. Each arm replaces every decision field."""
    if variant not in B_VARIANTS + B_ABLATIONS:
        raise ValueError(variant)
    dt = float(f["dt"])
    n = len(f["frame"])
    support = np.zeros(n, np.int8)
    interactions = np.zeros(n, np.uint8)
    conflict, observed, asset, policy, proposal, legacy, incomplete, terrain = (
        np.zeros(n, bool) for _ in range(8)
    )
    if trigger is None:
        trigger = np.ones(n, bool)
    trigger = np.asarray(trigger, bool)
    if trigger.shape != (n,):
        raise ValueError("trigger must be one value per frame")
    fusion = variant.startswith("fusion")
    omitted = variant.removeprefix("fusion-no-") if variant in B_ABLATIONS else ""
    use_d = "+D" in variant or (fusion and omitted != "D")
    use_v = "+V" in variant or (fusion and omitted != "V")
    if use_d and (
        not np.isclose(config.friction, float(f["mu"]))
        or not np.isclose(config.tolerance, float(f["contact_tol"]))
    ):
        raise ValueError("replay_dynamics required after friction or tolerance change")
    if use_d and config.verify_empty != bool(f.get("d_verify_empty", False)) and int(f["d_stride"]) != 1:
        raise ValueError("replay_dynamics required after no-contact schedule change")
    if variant not in VARIANTS:
        legacy, terrain = _v4_flags(f, variant, omitted)
    if variant.startswith("HOI_"):
        # In these historical comparison arms only, 2/3 encode pass/veto.
        # No semantic hit is not evidence that the action is independent.
        support[f["span"] >= 0] = 2
        support[legacy] = 3
    elif variant == "S":
        val = f["static_margin"]
        support[f["span"] >= 0] = 1
        support[np.isfinite(val) & (val <= 0)] = 2
        support[np.isfinite(val) & (val > 0)] = 3
    else:
        feet = f["kinds"] == "foot"
        size = max(1, round(2 * config.bridge_s / dt) + 1)
        for a, b in _spans(f):
            sl = slice(a, b)
            guard = f["proposal_guard"][sl]
            base = f["terrain"][sl] == TERRAINS.index("single_plane")
            grounded = f["active"][sl] & (
                np.abs(f["sites"][sl, :, 2] - f["plane"][sl, None]) <= config.tolerance
            )
            nearby = maximum_filter1d(grounded.any(1).astype(int), size) > 0
            if use_d:
                nearby |= f["flight"][sl] & trigger[sl]
            status = np.ones(b - a, np.int8)
            status[base & nearby & guard & ~f["edge"][sl]] = 2
            if use_d:
                disagreement = _force_disagreement(
                    f, sl, config.dynamic_limit, guard_empty=config.guard_empty
                )
                if omitted != "slide":
                    disagreement |= f["slide_review"][sl]
                conflict[sl] = disagreement & trigger[sl] & (status == 2)
                status[conflict[sl]] = 1
            if use_v:
                interactions[sl], observed[sl], asset[sl], proposal[sl], incomplete[sl] = (
                    _object_interactions(f, sl, config, trigger[sl])
                )
            # Contact and load policy stays separate from scene interaction.
            nonfoot = grounded[:, ~feet].any(1)
            policy[sl] = nonfoot | legacy[sl]
            if "low_knee" in f and config.posture_review:
                policy[sl] |= f["low_knee"][sl] | f["low_pelvis"][sl]
            status[nonfoot & ~grounded[:, feet].any(1)] = 1
            support[sl] = status
    if variant not in VARIANTS:
        if variant != "HOI_sem" and omitted != "seat":
            proposal |= f["v4_seat_core"]
        if (
            variant != "HOI_kin"
            and omitted != "sem"
            and str(f["v4_semantic_reason"]) in ("seated_on_object", "external_brace")
        ):
            proposal |= f["v4_semantic"] & (f["span"] >= 0)
    return dict(
        support=support,
        interaction_bits=interactions,
        conflict=conflict,
        interaction_observed=observed,
        asset_review=asset,
        policy_review=policy,
        hoi_proposal=proposal,
        terrain_proposal=terrain,
        v4_review=legacy,
        prop_incomplete=incomplete,
        d_enabled=trigger & use_d & (f["span"] >= 0),
        v_enabled=trigger & use_v & (f["span"] >= 0),
        legacy_baseline=np.full(n, variant.startswith("HOI_"), bool),
    )


def interaction_names(bits, has_props):
    return [name for k, name in enumerate(INTERACTIONS) if bits & (1 << k)] or (
        ["none"] if has_props else ["unknown"]
    )


def scene_intervals(f, assets):
    out = []
    n = len(f["frame"])
    keys = np.c_[
        f["support"],
        f["terrain"],
        f["interaction_bits"],
        f["conflict"],
        f["span"],
        f["plane"],
        f["interaction_observed"],
        f["asset_review"],
        f["policy_review"],
        f["hoi_proposal"],
        f["terrain_proposal"],
        f["v_enabled"] & f["prop_gap"],
        f["prop_incomplete"],
        f["d_enabled"] & f["slide_review"],
        f["d_enabled"] & f["contact_gap"],
        f["d_enabled"] & f["flight"],
        f["d_enabled"],
        f["v_enabled"],
        f["v4_review"],
    ]
    extra = [key for key in FIELDS if key in f]
    if extra:
        keys = np.column_stack([keys] + [f[key] for key in extra])
    cuts = (np.diff(np.nan_to_num(keys, nan=-9999.0), axis=0) != 0).any(1) | (np.diff(f["frame"]) != 1)
    edges = np.r_[0, np.flatnonzero(cuts) + 1, n]
    for a, b in zip(edges, edges[1:]):
        start, end = interval(f["frame"], a, b)
        code = int(f["support"][a])
        bits = int(f["interaction_bits"][a])
        if not code:
            reason = "corrupt_or_unreadable"
        elif f["legacy_baseline"][a]:
            reason = "document_filter_veto" if f["v4_review"][a] else "document_filter_no_hit"
        elif f["conflict"][a] and f["slide_review"][a]:
            reason = "common_slide_positive_work"
        elif f["conflict"][a] and f["contact_gap"][a]:
            reason = "short_contact_gap"
        elif f["conflict"][a]:
            reason = "force_residual_or_solver"
        elif f["prop_incomplete"][a]:
            reason = "interrupted_prop_contact"
        elif f["asset_review"][a]:
            reason = "prop_evidence_conflict_or_missing"
        elif "mixed_support" in f and f["mixed_support"][a]:
            reason = "mixed_support_heights"
        elif "low_pelvis" in f and f["low_pelvis"][a] and f["policy_review"][a]:
            reason = "low_pelvis_support_unresolved"
        elif "low_knee" in f and f["low_knee"][a] and f["policy_review"][a]:
            reason = "low_knee_support_unresolved"
        elif "level_drift" in f and f["level_drift"][a]:
            reason = "local_slope_or_drift"
        elif f["v4_review"][a]:
            reason = "legacy_support_hint"
        elif f["policy_review"][a]:
            reason = "nonfoot_contact_hypothesis"
        elif f["unconfirmed_lift"][a]:
            reason = "vertical_excursion_without_spatial_witness"
        elif f["edge"][a]:
            reason = "level_transition"
        elif f["d_enabled"][a] and f["flight"][a] and code == 2:
            reason = "ballistic_arc_candidate"
        elif code == 2:
            reason = "geometry_consistent"
        else:
            reason = "insufficient_or_ambiguous_support"
        values = f["dynamic"][a:b]
        measured = values[np.isfinite(values) & f["d_enabled"][a:b]]
        current = dict(assets) if code else {k: "missing" for k in assets}
        if f["v_enabled"][a] and f["prop_gap"][a]:
            current.update(trajectory="missing", geometry="missing")
        out.append(
            dict(
                start=start,
                end=end,
                flat_support=SUPPORT[code],
                terrain=TERRAINS[f["terrain"][a]],
                interaction=interaction_names(bits, bool(f["interaction_observed"][a]))
                if code
                else ["unknown"],
                interaction_observed=bool(f["interaction_observed"][a]),
                asset_review=bool(f["asset_review"][a]),
                policy_review=bool(f["policy_review"][a]),
                hoi_proposal=bool(f["hoi_proposal"][a]),
                terrain_proposal=bool(f["terrain_proposal"][a]),
                legacy_baseline=bool(f["legacy_baseline"][a]),
                assets=current,
                evidence_span=int(f["span"][a]),
                plane_m=None if not np.isfinite(f["plane"][a]) else float(f["plane"][a]),
                confidence="low"
                if code in (0, 1)
                or f["legacy_baseline"][a]
                or f["asset_review"][a]
                or f["policy_review"][a]
                else "geometry_only",
                reason=reason,
                dynamic_n=len(measured),
                force_residual_p95=float(np.quantile(measured, 0.95)) if len(measured) else None,
                moment_residual=None,
                **({"local_evidence": [k for k in extra if f[k][a]]} if extra else {}),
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
                    interaction_observed=False,
                    asset_review=False,
                    policy_review=False,
                    hoi_proposal=False,
                    terrain_proposal=False,
                    legacy_baseline=False,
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
