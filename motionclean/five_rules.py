"""Offline LAFAN policy. Only the five named masks and damage cuts segment clips."""

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d, percentile_filter

from .core import ranges
from .ground_motion import extension, posture_optional
from .kinematics import landmark_ids
from .local_motion import decide, grow, observations, quality, sustained
from .run_flight import trace

RULES = ("damage", "object", "terrain", "clearance", "slide")


def sample(m):
    t = trace(m)
    d, events = observations(m, t)
    for key in ("v4_step", "v4_jump", "v4_seat"):
        d[key] = t.f[key]
    # A coordinate-system node is not part of the moving skeleton.
    body = m.human
    d["xyzmin"] = m.xyz[:, body, 2].min(axis=1)
    landmarks = m.xyz[:, landmark_ids(m)]
    d["arms"] = landmarks[:, [13, 16]]
    d["body_low"] = landmarks[:, [0, 1, 2, 3, 4, 7, 8, 11, 12, 13, 14, 15, 16], 2].min(1)
    y, c, signals = decide(d, events)
    old = posture_optional(d, signals, y | extension(d, signals, c, m.xyz, m.names))
    return d, events, signals, old, c


def static_brace(d, s, dt):
    """A stationary overhang beyond both feet, arms extended above the floor.

    This is a balance proxy, not identification of an unobserved object.
    """
    hands = d["arms"][s]
    feet = d["toes"][s]
    com = d["com"][s]
    forward = hands[:, :, :2].mean(1) - feet[:, :, :2].mean(1)
    axis = forward / np.maximum(1e-9, np.linalg.norm(forward, axis=1, keepdims=True))
    # A person with hands by their hips can be behind both toes but above the heels.
    forward_foot = np.sum((feet[:, :, :2] - d["ankles"][s, :, :2]) * axis[:, None, :], axis=2).min(1)
    margin = np.sum((com[:, None, :2] - feet[:, :, :2]) * axis[:, None, :], axis=2).min(1)
    reach = np.sum((hands[:, :, :2] - feet[:, :, :2]) * axis[:, None, :], axis=2).min(1)
    toe_level = feet[:, :, 2]
    condition = (
        (forward_foot > 0.05)
        & (margin > 0.075)
        & (reach > 0.20)
        & (np.ptp(toe_level, axis=1) < 0.025)
        & (d["body_low"][s] > toe_level.max(1) + 0.15)
    )
    points = np.concatenate([com[:, None, :], feet, hands], axis=1)
    quiet = np.linalg.norm(np.diff(points, axis=0), axis=2).max(1) < 0.03 * dt
    return sustained(condition & np.r_[False, quiet], max(3, round(0.45 / dt)))


def classify(d, events, f):
    dt = float(d["dt"])

    def sec(seconds):
        return max(1, round(seconds / dt))

    damage, cuts = quality(
        d,
        [
            e
            for e in events
            if e["action"] != "review" or (e["reason"] != "direction_reversals" and e["score"] >= 2.0)
        ],
    )
    obj = (d["interaction_bits"] != 0) | d["v4_seat"]
    surface = d["v4_step"] | d["v4_jump"] | f["landing"]
    air = np.zeros_like(damage)
    # No terrain veto from unavailable planes, low poses, contact type or drift alone.
    for a, b in ranges(~damage, cut_edges=cuts):
        s = slice(a, b)
        obj[s] |= static_brace(d, s, dt)
        level = (
            d["level_change"][s]
            | d["intermediate_level"][s]
            | d["open_descent"][s]
            | d["local_slope"][s]
        )
        transfer = d["edge"][s] & grow(level, sec(1.55))
        feet = d["toes"][s, :, 2].min(1)

        def spread(x, r):
            return maximum_filter1d(x, 2 * r + 1) - minimum_filter1d(x, 2 * r + 1)

        # Longer take-off and landing margins only for large height changes.
        large = spread(minimum_filter1d(feet, sec(0.20)), sec(1.3)) > 0.15
        surface[s] |= f["ground"][s] & (
            grow(level | transfer, sec(0.10)) | grow((level | transfer) & large, sec(0.44))
        )
        # Confirm apparent tilt transitions with a change in standing height.
        root = d["root"][s, 2]
        height = root - d["xyzmin"][s]
        upright = height > 0.50
        for i, j in ranges(f["roll"][s]):
            left = slice(max(0, i - sec(0.35)), i)
            right = slice(j, min(b - a, j + sec(0.35)))
            if (
                left.start < i
                and right.stop > j
                and abs(np.median(root[left]) - np.median(root[right])) > 0.018
                and upright[i:j].all()
            ):
                surface[a + i : a + j] = True
        plane = d["plane"][s]
        h = np.fmin(np.fmin.reduce(d["z"][s], axis=1), d["xyzmin"][s] - plane)
        # A roll can lift both feet while another body part stays on the floor.
        airborne = (h > 0.018) & upright
        # A missing plane alone cannot veto. Look for an elevated hold
        # between repeated, equal-height low visits even when the fit failed.
        w = sec(0.55)
        low = minimum_filter1d(feet, 2 * w + 1)
        idx = np.arange(len(feet))
        before = low[np.maximum(0, idx - w)]
        after = low[np.minimum(len(feet) - 1, idx + w)]
        ref = np.maximum(before, after)
        high = (
            (d["xyzmin"][s] - ref > 0.018)
            & (abs(before - after) < 0.009)
            & upright
            & ~np.isfinite(plane)
        )
        quiet = np.zeros_like(high)
        quiet[1:-1] = np.linalg.norm(np.diff(d["com"][s], n=2, axis=0), axis=1) < 0.10 * 9.81 * dt**2
        hover = np.zeros_like(quiet)
        # Test the duration of the motion, not the peak clearance alone.
        for i, j in ranges(quiet & (high | (f["uniform"][s] & upright))):
            if j - i >= max(2, sec(0.06)) and (high | airborne)[i:j].any():
                hover[i:j] = True
        # Include only the edges of this same near-uniform flight.
        hover = grow(hover, sec(0.04)) & (quiet | f["uniform"][s])
        parked = high & (
            np.linalg.norm(np.diff(d["toes"][s], axis=0, prepend=d["toes"][s][:1]), axis=2).min(1)
            < 0.10 * dt
        )
        parked = sustained(parked, max(3, sec(0.09))) & ~np.isfinite(plane)
        # Whole-body rise from two local low references, including rolls
        # without a fitted plane. A ballistic interval has near-zero load.
        lower = median_filter(d["xyzmin"][s], 2 * sec(0.10) + 1)
        ref = percentile_filter(lower, 25, 2 * sec(0.42) + 1)
        radius = sec(1.2)
        rise = lower - np.maximum(
            ref[np.maximum(0, idx - radius)], ref[np.minimum(len(idx) - 1, idx + radius)]
        )
        elevated = np.zeros_like(quiet)
        for i, j in ranges(sustained(rise > 0.055, max(4, sec(0.44)))):
            load = 1 + np.mean(np.diff(d["com"][a + i : a + j, 2], 2)) / (9.81 * dt**2)
            if load > 0.55:
                elevated[i:j] = True
        elevated = grow(elevated, sec(0.42)) & (rise > 0.015)
        # Knees and hands close to the same plane defeat feet-only evidence.
        alternate = (d["body_low"][s] - plane < 0.085) | (d["side"][s] == 4)
        air[s] = (
            elevated
            | (
                ~alternate
                & (
                    (f["shelf"][s] & upright)
                    | (f["raised"][s] & airborne)
                    | (f["static"][s] & (h > 0.012))
                    | hover
                    | parked
                )
            )
            | f["depth"][s]
        )
    hard = dict(damage=damage, object=obj, terrain=surface, clearance=air, slide=f["slide"])
    return ~np.logical_or.reduce(list(hard.values())), cuts, hard


def evaluate(m):
    return classify(*sample(m)[:3])
