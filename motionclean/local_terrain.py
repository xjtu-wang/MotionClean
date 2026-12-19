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
        return same[max(0, i - radius) : i].any() and same[j : j + radius].any()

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
        low_pelvis=low, low_knee=knee, toe_tilt=tilt.any(1), floor_witness=np.isfinite(reliable).any(1)
    )
    return toes, contacts, reliable, info


def _guard_transfers(core, toes, delta, tol, dt):
    """Include the approach and exit swings as well as split stance itself."""
    edge = expand(core, round(delta / dt))
    # An earlier single-foot swing can precede the first stable mixed frame.
    # Search only up to a stride and never across a native/quality cut.
    together = np.flatnonzero(np.abs(toes[:, 1] - toes[:, 0]) <= tol)
    span = round(1.15 / dt)
    for a, b in ranges(core):
        left, right = np.searchsorted(together, [a, b])
        if left and together[left - 1] >= a - span:
            edge[together[left - 1] + 1 : a] = True
        if right < len(together) and together[right] <= b + span:
            edge[b : together[right]] = True
    return edge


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
    edge = _guard_transfers(mixed | change, toes, cfg.transition_s, tol, dt)
    # Sustained vertical motion without a discrete change has no justified
    # horizontal fit. Keep the ambiguity confined to the changing part.
    size = 2 * round(2.0 / dt) + 1
    z = reliable.min(1)
    low = minimum_filter1d(z, size)
    high = maximum_filter1d(np.where(np.isfinite(z), z, -np.inf), size)
    drift = (high - low > 1.5 * tol) & ~expand(mixed | change, size // 2)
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
    # An uncertain gap cannot promote itself by looking at a distant vote.
    single &= ~edge & ~drift & ~one
    terrain = np.zeros(n, np.int8)
    terrain[single] = TERRAINS.index("single_plane")
    terrain[edge] = TERRAINS.index("multiple_levels")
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
        level_change=change,
        level_drift=drift,
        one_sided_level=one,
        elevated_plane=elevated & single,
    )
    name = "multiple_levels" if edge.any() else "single_plane" if single.any() else "unknown"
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
