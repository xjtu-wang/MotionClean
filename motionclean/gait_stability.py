"""Check individual landings against nearby visits of both feet.

A vertical contradiction may also be global tracking drift or a change of
pitch. Only the local bracket is submitted for review. No height correction
is inferred here, and no contact label is required to make a measurement.
"""

from __future__ import annotations

import numpy as np

from .gait_guard import foot_stops
from .virtual_foot import foot_ids


def placements(m, t):
    ids = foot_ids(t.f)
    ankle = []
    for side in ("Left", "Right"):
        ankle.append(m.names.index(side + "Foot" if side + "Foot" in m.names else side + "Ankle"))
    items = []
    for p in foot_stops(t):
        k = ids[p.side - 1]
        a, b = p.start, p.end
        toe = t.f["sites"][a:b, k, 2]
        joint = m.xyz[a:b, ankle[p.side - 1], 2]
        # Limit uncertainty by measurement consistency, never by the
        # amplitude of the difference that is being tested.
        ok = (t.f["speed"][a:b, k] <= 0.16) & np.isfinite(joint)
        if ok.sum() < 2 or ok.sum() * m.dt < 0.065:
            continue
        z = toe[ok]
        r = joint[ok] - z
        items.append((p, np.median(z), np.median(r), np.ptp(z), np.ptp(r)))
    return items


def brackets(m, t):
    n = len(t.keep)
    out = {
        k: np.zeros(n, bool) for k in ("tip", "low", "paired", "short", "pitch", "unseen", "all_pitch")
    }
    items = placements(m, t)
    pad = max(1, round(0.065 / m.dt))
    good = t.f["valid"] & (t.f["quality"] == 0)
    for j, (p, z, r, spread, tilt) in enumerate(items):
        prev = []
        for d in (-1, 1):
            for i in range(j + d, len(items) if d == 1 else -1, d):
                u, h, s, hspan, angle = items[i]
                if abs(u.start - p.start) * m.dt > 1.45:
                    break
                a, b = min(p.start, u.start), max(p.end, u.end)
                if t.f["cut_edges"][a + 1 : b].any() or not good[a:b].all():
                    break
                if u.side == p.side:
                    prev.append((z - h, r - s, hspan, angle))
                    break
        if j == 0 or j + 1 == len(items) or not prev:
            continue
        left, lo, lp, lspan, langle = items[j - 1]
        u, hi, up, rspan, rangle = items[j + 1]
        if left.side == p.side or u.side == p.side or not good[left.start : u.end].all():
            continue
        if t.f["cut_edges"][left.start + 1 : u.end].any():
            continue
        if not (-pad <= p.start - left.end <= 0.45 / m.dt and -pad <= u.start - p.end <= 0.45 / m.dt):
            continue
        sl = slice(max(left.start, left.end - pad), min(u.end, u.start + pad))
        offsets = (z - lo, z - hi)
        if offsets[0] * offsets[1] > 0:
            delta = min(map(abs, offsets))
            # A permanent left/right asymmetry is not a single raised step.
            same = max(v * np.sign(offsets[0]) for v, _, _, _ in prev)
            if min(delta, same) > 0.008:
                out["tip"][sl] = True
                if max(spread, lspan, rspan) < 0.006:
                    out["low"][sl] = True
                if max(spread, lspan, rspan) < 0.004 and tilt < 0.006:
                    out["short"][sl] = True
                if max(spread, lspan, rspan) < 0.006 and min(abs(r - lp), abs(r - up)) < 0.006:
                    out["paired"][sl] = True
        # Independently observe the shank/foot junction. This can detect a
        # support change even when all toes happen to be at one height and
        # no virtual heel is available on the opposite limb.
        if tilt > 0.012:
            continue
        for dz, dr, other, other_tilt in prev:
            if abs(dr) <= 0.016 or abs(dz) > 0.012 or other_tilt > 0.012:
                continue
            out["all_pitch"][sl] = True
            if not np.isfinite(t.z[left.start : u.end]).all():
                out["unseen"][sl] = True
            if (
                min((r - lp) * np.sign(dr), (r - up) * np.sign(dr)) > 0.014
                and max(langle, rangle) <= 0.012
            ):
                out["pitch"][sl] = True
    return out
