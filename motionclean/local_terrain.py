"""Local, reversible floor proposals for one intact recording span.

A foot may witness a change of elevation even when its partner never visits
that tread. Only a locally corroborated band may become a flat candidate.
No result in this module changes source validity, clocks or cut edges.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .core import ranges
from .geometry import TERRAINS, _parked_foot, _vertical_excursions

SIDES = ("Left", "Right")
FIELDS = (
    "mixed_support",
    "level_change",
    "low_pelvis",
    "low_knee",
    "toe_tilt",
    "level_drift",
    "one_sided_level",
    "elevated_plane",
    "floor_witness",
    "spatial_repeat",
    "open_descent",
    "intermediate_level",
    "local_slope",
)


def expand(mask, radius):
    if not radius:
        return mask.copy()
    return maximum_filter1d(mask.astype(np.uint8), 2 * radius + 1, mode="constant") > 0


def sustained(mask, minimum):
    out = np.zeros_like(mask)
    for a, b in ranges(mask):
        if b - a >= minimum:
            out[a:b] = True
    return out


def _anatomy(m, sl, toes):
    """Compare joints to each other, not to an assumed world-zero floor."""
    pelvis = m.xyz[sl, m.root, 2]
    n = len(pelvis)

    def pair(aliases):
        ids = [
            next((m.names.index(side + k) for k in aliases if side + k in m.names), None)
            for side in SIDES
        ]
        if None in ids:
            return None
        return m.xyz[sl, ids]

    knee = pair(("Leg", "Knee"))
    ankle = pair(("Foot", "Ankle"))
    hip = pair(("UpLeg", "Hip"))
    no = np.zeros(n, bool)
    tilt = np.zeros((n, 2), bool)
    if knee is None or ankle is None:
        return no, no, tilt
    shin = np.linalg.norm(ankle - knee, axis=2)
    thigh = shin if hip is None else np.linalg.norm(knee - hip, axis=2)
    length = float(np.median(shin + thigh))
    if not np.isfinite(length) or length < 0.1:
        return no, no, tilt
    # A raised toe can stay still while the heel is much lower. This is
    # relevant to single toe landmarks, not a calibrated heel/toe pair.
    if all(
        side + "ToeBase_tip" in m.names and side + "SoleHeel_Estimated" not in m.names for side in SIDES
    ):
        tilt = toes > ankle[:, :, 2] + 0.02 * length
    base = np.minimum(toes, ankle[:, :, 2] - 0.075 * length).min(1)
    clearance = pelvis - base
    low = clearance < 0.29 * length
    near_knee = (knee[:, :, 2].min(1) - base < 0.145 * length) & (clearance < 0.78 * length)
    minimum = max(2, round(0.10 / m.dt))
    return sustained(low, minimum), sustained(near_knee, minimum), tilt


def _votes(m, sl, events, xyz, active, names, kinds, sides, cfg):
    frames = m.frames[sl]
    n = len(frames)
    foot = kinds == "foot"
    columns = [foot & (sides == side) for side in SIDES]
    toes = np.column_stack(
        [xyz[:, cols, 2].min(1) if cols.any() else np.full(n, np.inf) for cols in columns]
    )
    low, knee, tilt = _anatomy(m, sl, toes)
    # Earliest short events may be transfer evidence even if too weak to
    # authorize a standalone surface. Keep the two decisions separate.
    witness = np.zeros_like(active)
    voted = np.zeros_like(active)
    keep = [e for e in events if e["part"] == "foot" and e.get("terrain_candidate", True)]

    repeated = np.zeros(n, bool)

    def returns_to_lower(e):
        if not _parked_foot(e, keep, cfg.tolerance):
            return False
        # Sustained split stance at a clip boundary can look exactly like
        # a parked leg. Require a visible return to the lower support.
        i, j = np.searchsorted(frames, [e["start"], e["end"]])
        side = SIDES.index(e["side"])
        base = float(np.median(toes[i:j, 1 - side]))
        radius = round(1.15 / m.dt)
        same = np.abs(toes[:, side] - base) <= cfg.tolerance
        if not (same[max(0, i - radius) : i].any() and same[j : j + radius].any()):
            return False
        # The foot can step onto a ledge and back while the other foot stays
        # planted. Opposite-side visits to that physical patch challenge the
        # parked-leg explanation. Do not use them to fit a distant plane.
        pos = np.asarray(e["position"])
        k = list(names).index(e["site"])
        back = xyz[max(0, i - radius) : min(n, j + radius), k]
        lower = back[np.abs(back[:, 2] - base) <= cfg.tolerance]
        if len(lower) and np.linalg.norm(lower[:, :2] - pos[:2], axis=1).max() < 0.09:
            return True
        for other in keep:
            if other["side"] == e["side"] or other["confidence"] <= 0.40:
                continue
            if not (other["start"] >= e["end"] or other["end"] <= e["start"]):
                continue
            d = pos - other["position"]
            if abs(d[2]) <= cfg.tolerance and np.linalg.norm(d[:2]) <= 0.30:
                oi, oj = np.searchsorted(frames, [other["start"], other["end"]])
                if np.any(~(low | knee | tilt[:, 1 - side])[oi:oj]):
                    repeated[i:j] = True
                    e["repeat_frame"] = other["start"]
                    return False
        return True

    parked = [e for e in keep if returns_to_lower(e)]
    for event in parked:
        event["level_warning"] = "raised_without_transfer"
    mobile = [e for e in keep if "level_warning" not in e]
    _vertical_excursions(mobile, cfg.tolerance)
    indices = {name: j for j, name in enumerate(names)}
    # Contact events identify a physical landmark, not a per-frame side vote.
    for event in mobile:
        if "unconfirmed_range" in event:
            continue
        i, j = np.searchsorted(frames, [event["start"], event["end"]])
        side = SIDES.index(event["side"])
        k = indices[event["site"]]
        good = ~tilt[i:j, side] & ~low[i:j] & ~knee[i:j]
        witness[i:j, k] = good
        if event["confidence"] > 0.40 and event["duration_s"] >= 0.095:
            voted[i:j, k] = good
        if not good.any():
            event["level_warning"] = "posture_or_tilt"

    def heights(mask):
        return np.column_stack(
            [
                np.where(mask[:, c], xyz[:, c, 2], np.inf).min(1) if c.any() else np.full(n, np.inf)
                for c in columns
            ]
        )

    contacts = heights(witness)
    reliable = heights(voted)
    info = dict(
        low_pelvis=low,
        low_knee=knee,
        toe_tilt=tilt.any(1),
        floor_witness=np.isfinite(reliable).any(1),
        spatial_repeat=repeated,
    )
    return toes, contacts, reliable, info


def _guard_transfers(core, toes, contacts, delta, tol, dt):
    """Require evidence for the end of a transfer, not just equal heights in flight."""
    edge = expand(core, round(delta / dt))
    near = np.abs(toes[:, 1] - toes[:, 0]) <= tol
    anchored = np.flatnonzero(near & np.isfinite(contacts).all(1))
    crossing = np.flatnonzero(near)
    span = round(1.55 / dt)
    # Contact speed has a finite dead band. Include the short acceleration
    # and settling at its two boundaries, measured in physical time.
    settle = max(1, round(0.10 / dt))
    for a, b in ranges(core):
        start, end = None, None
        for ids in (anchored, crossing):
            i, j = np.searchsorted(ids, [a, b])
            if start is None and i and ids[i - 1] >= a - span:
                start = max(0, ids[i - 1] + 1 - settle)
            if end is None and j < len(ids) and ids[j] <= b + span:
                end = min(len(edge), ids[j] + settle)
        edge[a if start is None else start : b if end is None else end] = True
    return edge


def _open_descent(toes, contacts, dt, tol, transition_s):
    """A cut may hide the next landing. Look for both feet leaving a known support.

    Resolve each end of this span on its own. No sample from the adjacent
    span contributes, even when the two frame numbers are consecutive.
    """
    mask = np.zeros(len(toes), bool)
    for direction in (1, -1):
        obs = contacts[::direction]
        z = toes[::direction]
        support = np.flatnonzero(np.isfinite(obs).any(1))
        if not len(support):
            continue
        last = support[-1]
        # The toes can already be dropping when the last foot loses support.
        end = min(len(z), last + 1 + round(1.25 / dt))
        level = obs[last].min()
        if np.any(z[last:end].max(1) < level - max(0.07, 1.5 * tol)):
            mask[::direction][max(0, last - round(transition_s / dt)) : end] = True
    return mask


def _boundaries(contacts, tol, dt):
    present = np.isfinite(contacts)
    both = present.all(1)
    two = np.zeros(len(contacts), bool)
    # Distinct stationary heights do not need bilateral voting on each level.
    threshold = min(0.06, max(0.045, 1.25 * tol))
    two[both] = np.abs(np.diff(contacts[both], axis=1)[:, 0]) > threshold
    ids = np.flatnonzero(present.any(1) & ~two)
    z = contacts[ids].min(1)
    jump = (np.diff(ids) * dt <= 1.6) & (np.abs(np.diff(z)) > threshold)
    change = np.zeros(len(two), bool)
    for i in np.flatnonzero(jump):
        change[ids[i] : ids[i + 1] + 1] = True
    return two, change


def _graded_paths(events, frames, dt, tol):
    """Look across successive footholds, then check nonlocal spatial revisits.

    A ramp and slow vertical drift can be identical on a one-way traversal.
    Only call the grade repeated if multiple separated patches recur. The
    check cannot extend the temporal interval beyond the local traversal.
    """
    graded = np.zeros(len(frames), bool)
    repeated = np.zeros_like(graded)
    ordered = sorted(
        (
            e
            for e in events
            if e["part"] == "foot"
            and e.get("terrain_candidate", True)
            and not e.get("level_warning")
            and e["confidence"] > 0.4
            and e["duration_s"] >= 0.095
        ),
        key=lambda e: (e["start"], e["end"]),
    )
    if len(ordered) < 4:
        return graded, repeated
    p = np.array([e["position"] for e in ordered])
    t = np.searchsorted(frames, [(e["start"], e["end"]) for e in ordered])
    # A sequence must accumulate elevation over distinct placements.
    # Check several stride lengths to include slow inclines.
    for width in (4, 6, 8):
        if len(p) < width:
            continue
        h = p[:, 2]
        candidates = np.flatnonzero(np.abs(h[width - 1 :] - h[: len(h) - width + 1]) >= max(0.04, tol))
        for i in candidates:
            j = i + width
            x = p[i:j]
            z = x[:, 2]
            rise = z[-1] - z[0]
            steps = np.diff(z)
            if np.abs(steps).max() > 0.06 or np.min(steps * np.sign(rise)) < -0.009:
                continue
            if (np.abs(steps) > 0.006).sum() < 3 or np.max(
                t[i + 1 : j, 0] - t[i : j - 1, 1]
            ) * dt > 1.45:
                continue
            axis = x[-1, :2] - x[0, :2]
            span = np.linalg.norm(axis)
            if span < 0.4 or abs(rise) < 0.03 * span:
                continue
            u = (x[:, :2] - x[0, :2]) @ axis / span
            if np.diff(u).min() < -0.12:
                continue
            if np.max(np.abs(z - z[0] - rise * u / span)) > 0.017:
                continue
            # Include the lift into the first unequal foothold and final
            # matching landing. Never consume the whole rest at either end.
            a = max(0, t[i + 1, 0] - round(1.4 / dt))
            b = min(len(frames), t[j - 1, 0] + round(1.6 / dt))
            graded[a:b] = True
            other = (t[:, 1] < t[i, 0]) | (t[:, 0] > t[j - 1, 1])
            if other.sum() < 2:
                continue
            delta = x[:, None, :] - p[other]
            matches = (
                (np.linalg.norm(delta[:, :, :2], axis=2) < 0.23) & (np.abs(delta[:, :, 2]) < 0.021)
            ).any(1)
            if matches.sum() >= 2 and np.ptp(u[matches]) > 0.35:
                repeated[a:b] = True
    # Merge only contiguous detections from overlapping support sequences.
    for a, b in ranges(graded):
        if repeated[a:b].any():
            repeated[a:b] = True
    return graded, repeated


def _bands(heights, breaks, tol, dt):
    """Cluster in *time* first. An incompatible vote starts another local problem."""
    ids = np.flatnonzero(np.isfinite(heights).any(1) & ~breaks)
    if not len(ids):
        return
    stop = np.cumsum(breaks)
    z = heights[ids].min(1)
    split = (np.diff(ids) * dt > 1.35) | (np.diff(stop[ids]) != 0) | (np.abs(np.diff(z)) > tol)
    for run in np.split(ids, np.flatnonzero(split) + 1):
        # Bound cumulative drift within an episode. Fixed resets are at
        # observed changes, never at regular wall-clock or training windows.
        v = heights[run].min(1)
        a = 0
        while a < len(run):
            seed_end = np.searchsorted(run, run[a] + max(1, round(0.70 / dt)))
            seed = float(np.median(v[a:seed_end]))
            departure = np.flatnonzero(np.abs(v[a:] - seed) > tol)
            b = a + max(1, departure[0]) if len(departure) else len(run)
            yield run[a:b]
            a = b


def local_planes(m, sl, events, xyz, active, names, kinds, sides, cfg):
    """Return a piecewise-constant level, routing codes and independent witnesses."""
    n = len(xyz)
    tol, dt = cfg.tolerance, m.dt
    toes, contacts, reliable, info = _votes(m, sl, events, xyz, active, names, kinds, sides, cfg)
    mixed, change = _boundaries(contacts, tol, dt)
    edge = _guard_transfers(mixed | change, toes, contacts, cfg.transition_s, tol, dt)
    open_drop = _open_descent(toes, contacts, dt, tol, cfg.transition_s)
    intermediate = np.zeros(n, bool)
    edge |= open_drop
    # Sustained vertical motion without a discrete change has no justified
    # horizontal fit. Keep the ambiguity confined to the changing part.
    size = 2 * round(2.0 / dt) + 1
    z = reliable.min(1)
    low = minimum_filter1d(z, size)
    high = maximum_filter1d(np.where(np.isfinite(z), z, -np.inf), size)
    drift = (high - low > 1.5 * tol) & ~expand(mixed | change, size // 2)
    graded, slope = _graded_paths(events, m.frames[sl], dt, tol)
    drift |= graded
    plane = np.full(n, np.nan)
    single = np.zeros(n, bool)
    one = np.zeros(n, bool)
    # Fit on support only. A nearby hypothesis can be used by D to inspect
    # the interval outside the consensus band without accepting that interval.
    sources = []
    blocks = mixed | change | drift | info["low_knee"] | info["low_pelvis"]
    for ids in _bands(reliable, blocks, tol, dt):
        a, b = ids[0], ids[-1] + 1
        h = reliable[ids]
        corroborated = np.isfinite(h).any(0).all()
        if not corroborated:
            one[a:b] = True
            continue
        good = np.isfinite(h)
        level = float(np.median(h[good]))
        if np.max(np.abs(h[good] - level)) > tol:
            # Quarantine only discordant witnesses. A raised heel does not
            # invalidate an otherwise supported episode.
            discord = np.any(good & (np.abs(h - level) > tol), axis=1)
            one[ids[discord]] = True
        single[a:b] = True
        plane[a:b] = level
        sources.append((int(a), int(b), level))
    if sources:
        from scipy.ndimage import distance_transform_edt

        dist, nearest = distance_transform_edt(~single, return_indices=True)
        close = dist * dt <= max(0.25, cfg.bridge_s)
        advisory = dist * dt <= 1.35
        plane[advisory] = plane[nearest[0, advisory]]
        single |= close & ~one
    # A stable intermediate tread bracketed by higher and lower supports
    # continues the staircase. A level top with both neighbors below it
    # may still yield a separately translated interior.
    for a, b, level in sources:
        if (b - a) * dt > 4.0:
            continue
        radius = round(4 / dt)

        def bounds(values):
            points = values[np.isfinite(values)]
            threshold = max(0.06, 1.25 * tol)
            return np.any(points < level - threshold), np.any(points > level + threshold)

        low_l, high_l = bounds(reliable[max(0, a - radius) : a])
        low_r, high_r = bounds(reliable[b : b + radius])
        if (low_l and high_r) or (high_l and low_r):
            intermediate[a:b] = True
    edge |= intermediate
    # An uncertain gap cannot promote itself by looking at a distant vote.
    single &= ~edge & ~drift & ~one
    terrain = np.zeros(n, np.int8)
    terrain[single] = TERRAINS.index("single_plane")
    terrain[edge] = TERRAINS.index("multiple_levels")
    terrain[slope & ~edge] = TERRAINS.index("slope")
    elevated = np.zeros(n, bool)
    # Report the interior of a locally witnessed higher band separately.
    # No global minimum or filename is a floor reference.
    for a, b, level in sources:
        radius = round(2.5 / dt)
        left = contacts[max(0, a - radius) : a]
        right = contacts[b : b + radius]
        if any(np.any(v < level - max(0.06, 1.25 * tol)) for v in (left, right)):
            elevated[a:b] = True
    info.update(
        mixed_support=mixed,
        open_descent=open_drop,
        intermediate_level=intermediate,
        local_slope=slope,
        level_change=change,
        level_drift=drift,
        one_sided_level=one,
        elevated_plane=elevated & single,
    )
    name = (
        "multiple_levels"
        if edge.any()
        else "slope"
        if slope.any()
        else "single_plane"
        if single.any()
        else "unknown"
    )
    fit = dict(
        terrain=name,
        levels=sorted({x[2] for x in sources}),
        slope=None,
        reason="local_support_bands",
        drift_m=None,
        episodes=[
            dict(start=int(m.frames[sl][a]), end=int(m.frames[sl][b - 1]) + 1, z_m=z)
            for a, b, z in sources
        ],
        parked_events=sum(e.get("level_warning") == "raised_without_transfer" for e in events),
        unconfirmed_vertical_events=sum("unconfirmed_range" in e for e in events),
    )
    return plane, terrain, edge, fit, info
