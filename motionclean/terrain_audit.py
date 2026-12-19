"""Geometry probes for externally observed terrain. No access to decision masks.

These cues describe pose and trajectory, not force-bearing contacts or ground
truth. They are independent of the classifier's estimates of support height.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .core import ranges


def _sustain(mask, k, cuts=None):
    out = np.zeros(len(mask), bool)
    for i, j in ranges(mask, cut_edges=cuts):
        if j - i >= k:
            out[i:j] = True
    return out


def raw_feet(m, *, smoothed=False):
    """Each foot must have both a toe and an ankle witness. Do not bridge native gaps."""
    ids = [m.names.index(side + part) for part in ("Foot", "ToeBase") for side in ("Left", "Right")]
    x = m.xyz[:, ids]
    speed = np.full(x.shape[:2], np.inf)
    for a, b in m.pieces():
        if b - a < 3:
            continue
        y = x[a:b]
        if smoothed:
            y = gaussian_filter1d(y, max(0.5, 0.018 / m.dt), axis=0, mode="nearest")
        speed[a:b] = np.linalg.norm(np.gradient(y, m.time[a:b], axis=0), axis=2)
    return x[:, 2:], np.maximum(speed[:, :2], speed[:, 2:]), x[:, :2, 2] - x[:, 2:, 2]


def witnesses(m):
    toes, v, dz = raw_feet(m)
    _, smooth, _ = raw_feet(m, smoothed=True)
    result = {}
    horizontal = (dz > 0.02) & (dz < 0.12)
    height = toes[:, :, 2]

    def both(speed, v_limit, z_limit):
        different = abs(height[:, 0] - height[:, 1]) > z_limit
        mask = (horizontal & (speed < v_limit)).all(1) & different
        return _sustain(mask & m.valid, 3, ~m.clock_valid)

    # Deliberately vary a kinematic definition; none of these masks are inputs to cleaning.
    for speed, name in ((v, "raw"), (smooth, "smooth")):
        for limit in (0.25, 0.35, 0.50):
            for height_m in (0.08, 0.10, 0.15):
                result[f"split_{name}_{round(limit * 100)}_{round(height_m * 100)}"] = both(
                    speed, limit, height_m
                )
    # Look for three successive alternating landings and a matching pelvis
    # progression. Use the raw signal only. Count a passing pair once per frame.
    pelvis = m.xyz[:, m.root, 2]
    stable = (v < 0.35) & horizontal
    events = []
    for side in (0, 1):
        for a, b in m.pieces(stable[:, side]):
            if b - a >= 3:
                events.append(
                    (a, b, side, float(np.median(height[a:b, side])), float(np.median(pelvis[a:b])))
                )
    events.sort()
    for direction in ("up", "down"):
        result["three_" + direction] = np.zeros(len(pelvis), bool)
    for first, mid, last in zip(events, events[1:], events[2:]):
        if first[2] != last[2] or mid[2] == last[2]:
            continue
        if max(mid[0] - first[1], last[0] - mid[1]) * m.dt > 1.5:
            continue
        if not m.valid[first[0] : last[1]].all() or not m.clock_valid[first[0] + 1 : last[1]].all():
            continue
        z = np.array([first[3], mid[3], last[3]])
        dh = np.diff(z)
        sign = np.sign(dh[0])
        if np.min(sign * dh) < 0.085 or np.max(sign * dh) > 0.32:
            continue
        if sign * (last[4] - first[4]) < 0.35 * abs(z[-1] - z[0]):
            continue
        # Enclose both changes and the intervening stance. Exclude long
        # plateaux before the first swing and after the second landing.
        start = min(first[1], mid[0])
        stop = max(mid[1], last[0] + 1)
        result["three_up" if sign > 0 else "three_down"][start:stop] = True
    return result


def crate_witness(m):
    """Independent proxy from the eight original corners, not a fitted plane or HOI event.

    The horizontal box-top approximation is restricted to near-level crates.
    Toe/heel overlap at one elevation and a foot on the ground at the other
    are geometric evidence only. Missing poses or corners break the check.
    """
    feet = [
        m.names.index(side + "Sole" + name + "_Estimated")
        for side in ("Left", "Right")
        for name in ("Heel", "Toe")
    ]
    pts = m.xyz[:, feet].reshape(-1, 2, 2, 3)
    n = len(pts)
    top = np.zeros((n, 2), bool)
    if not m.props:
        raise ValueError("crate trajectory required")
    visible = m.valid & np.isfinite(pts).all((1, 2, 3))
    for prop in m.props:
        corners = [i for i in m.subtree(prop) if m.names[i].endswith("_corner_tip")]
        if len(corners) != 8:
            raise ValueError("expected eight observed crate corners")
        x = m.xyz[:, corners]
        visible &= np.isfinite(x).all((1, 2))
        lo, hi = x.min(1), x.max(1)
        upright = np.ptp(np.sort(x[:, :, 2])[:, 4:], axis=1) < 0.035
        good = (pts[:, :, :, :2] >= lo[:, None, None, :2] - 0.02) & (
            pts[:, :, :, :2] <= hi[:, None, None, :2] + 0.02
        )
        on = good.all(-1) & (np.abs(pts[:, :, :, 2] - hi[:, None, None, 2]) <= 0.04)
        top |= on.any(2) & upright[:, None]
    ground = (np.abs(pts[:, :, :, 2]) <= 0.045).any(2)
    split = visible & (top & ground[:, ::-1]).any(1)
    transfer = np.zeros(n, bool)
    # A gap with neither support visible is a transition candidate only
    # if it is bracketed by opposite support heights within the same span.
    same = ground.any(1)
    high = top.any(1)
    for a, b in m.pieces(visible):
        for i, j in ranges(~(same[a:b] | high[a:b])):
            if not i or j == b - a or (j - i) * m.dt > 1.6:
                continue
            before, after = a + i - 1, a + j
            if (
                same[before] != high[before]
                and same[after] != high[after]
                and high[before] != high[after]
            ):
                transfer[a + i : a + j] = True
    return dict(
        crate_mixed=split,
        crate_change=transfer,
        crate_union=split | transfer,
        crate_top=top.all(1) & visible & ~ground.any(1),
    )
