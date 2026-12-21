"""Offline LAFAN continuous intervals, in original BVH coordinates.

No whole-recording fallback, cycle requirement, motion edits or training exports.
Use python -m motionclean.local_motion lafan1.zip out [--with-43].
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, minimum_filter1d

from .core import ranges
from .dynamics import G
from .gait_rim import axes
from .lafan import identity, load, members
from .local_terrain import FIELDS
from .rawclean import layers, raw_scan
from .run_dynamic import sliding_windows
from .run_flight import trace
from .virtual_foot import foot_ids


def observations(m, t=None):
    if t is None:
        t = trace(m)
    f = t.f
    o = axes(m)
    d = {
        k: f[k]
        for k in (
            *FIELDS,
            "quality",
            "terrain",
            "valid",
            "plane",
            "edge",
            "asset_review",
            "policy_review",
            "v4_review",
            "interaction_bits",
            "proposal_guard",
        )
    }
    feet = f["sites"][:, foot_ids(f)]
    ankle = m.xyz[
        :, [m.names.index(s + ("Foot" if "LeftFoot" in m.names else "Ankle")) for s in ("Left", "Right")]
    ]
    d.update(
        has_props=bool(m.props),
        dt=m.dt,
        frames=m.frames,
        time=f["time"],
        cuts=t.cuts,
        z=t.z,
        speed=t.speed,
        side=t.side,
        com=t.com,
        toes=feet,
        ankles=ankle,
        heel_xy=t.heel_xy,
        up=o.up,
        tip=o.toe,
        root=m.xyz[:, m.root],
        reason=t.reason,
    )
    return d, [e for e in raw_scan(m, "fusion")[0]["events"] if e["action"] != "hint"]


def quality(d, events):
    """Retain time discontinuities and damage. Distinguish limb speed from corruption."""
    hard = []
    for e in events:
        part = e["part"] or ""
        limb = part.endswith(("Foot", "ToeBase", "Leg", "Hand", "Arm", "Knee", "Ankle"))
        if (
            e["action"] == "review"
            and limb
            and (
                (
                    e["reason"] == "direction_reversals"
                    and e["score"] <= 2.2
                    and (e["end"] - e["start"]) * d["dt"] < 0.17
                )
                or (e["reason"] == "local_rotation" and e["score"] <= 1.1)
            )
        ):
            continue
        if e["action"] == "cut" and limb and e["reason"] == "step_rad" and e["score"] <= 1.55:
            continue
        hard.append(e)
    status, edge = layers(d["frames"], hard)
    edge[1:] |= (np.diff(d["frames"]) != 1) | (np.abs(np.diff(d["time"]) - d["dt"]) > d["dt"] * 0.1)
    return (status != 0) | ~d["valid"], edge


def grow(mask, n):
    return maximum_filter1d(mask, 2 * n + 1, mode="constant") if n else mask.copy()


def sustained(mask, n):
    result = np.zeros_like(mask)
    for a, b in ranges(mask):
        if b - a >= n:
            result[a:b] = True
    return result


def steps(d, sl, dt):
    """Use world-space quiet footholds, independent of the assigned plane."""
    toes = d["toes"][sl]
    ankle = d["ankles"][sl]
    up = d["up"][sl]
    tip = d["tip"][sl]
    n = len(toes)
    mark = np.zeros(n, bool)
    roll = mark.copy()
    visits = []
    pad = round(0.067 / dt)
    for foot in (0, 1):
        f = toes[:, foot]
        speed = np.linalg.norm(np.diff(f, axis=0), axis=1) / dt
        for a, b in ranges(speed < 0.25):
            b += 1
            if (b - a) * dt < 0.095 or np.ptp(f[a:b, 2]) > 0.01:
                continue
            if np.ptp(ankle[a:b, foot, 2]) > 0.012:
                continue
            # A toe can become stationary at the top of a jump or in mid-swing.
            z = d["z"][sl][a:b]
            low = np.fmin(z[:, foot], z[:, foot + 2])
            if (
                not (low <= np.fmin.reduce(z, axis=1) + 0.015).any()
                and not (f[a:b, 2] <= toes[a:b, :, 2].min(1) + 0.015).any()
            ):
                continue
            if a and b < n:
                acc = np.diff(d["com"][sl][a - 1 : b + 1, 2], 2) / dt**2
                if np.median(acc) < -0.65 * G:
                    continue
            v = up[a:b, foot]
            visits.append(
                (
                    a,
                    b,
                    foot,
                    np.median(f[a:b, 2]),
                    np.median(ankle[a:b, foot, 2]),
                    np.mean(v, 0),
                    np.linalg.norm(np.ptp(v, axis=0)),
                )
            )
    visits.sort(key=lambda x: x[:3])
    last = {}
    for i, (a, b, j, z, h, u, r) in enumerate(visits):
        for k in {last.get(j), last.get(1 - j)} - {None}:
            _, end, foot, y, g, v, r0 = visits[k]
            if (a - end) * dt > 1.1 or end > a:
                continue
            area = slice(max(0, end - pad), min(n, a + pad))
            if abs(z - y) > 0.022 and (h - g) * np.sign(z - y) > 0.014 and (a - end) * dt < 0.68:
                mark[area] = True
            if foot == j and max(r, r0) < 0.08:
                normal = np.cross(u + v, tip[a, j])
                if abs((u - v) @ normal) > 0.35 * max(np.linalg.norm(normal), 1e-10):
                    roll[area] = True
        last[j] = i
    return mark, roll


def alternating_steps(toes, ankles, dt):
    """Ankle heights from repeated landings also cover pitched feet with level tips."""
    visits = []
    for foot in (0, 1):
        toe = toes[:, foot]
        ankle = ankles[:, foot]
        quiet = (np.linalg.norm(np.diff(toe, axis=0), axis=1) < 0.20 * dt) & (
            np.linalg.norm(np.diff(ankle, axis=0), axis=1) < 0.20 * dt
        )
        for a, b in ranges(quiet):
            b += 1
            if (b - a) * dt < 0.15 - 1e-5 or np.ptp(ankle[a:b, 2]) > 0.009:
                continue
            if max(np.linalg.norm(np.ptp(x[a:b, :2], axis=0)) for x in (toe, ankle)) > 0.005:
                continue
            if np.ptp(toe[a:b, 2]) > 0.012:
                continue
            visits.append((a, b, foot, np.median(ankle[a:b, 2])))
    visits.sort()
    out = np.zeros(len(toes), bool)
    pad = round(0.067 / dt)
    previous = -2
    direction = 0
    for i in range(len(visits) - 1):
        _, b, j, z = visits[i]
        a, _, k, h = visits[i + 1]
        if j == k or not 0 <= (a - b) * dt <= 0.60 or abs(h - z) < 0.020:
            continue
        # Same foot confirms a step, or a single raised landing returns to the previous level.
        left = i > 0 and visits[i - 1][2] == k and 0 <= (visits[i][0] - visits[i - 1][1]) * dt <= 0.60
        right = (
            i + 2 < len(visits)
            and visits[i + 2][2] == j
            and 0 <= (visits[i + 2][0] - visits[i + 1][1]) * dt <= 0.60
        )

        def confirms(v):
            return abs(v) < 0.010 or v * np.sign(h - z) > 0.018

        if (left and confirms(h - visits[i - 1][3])) or (right and confirms(visits[i + 2][3] - z)):
            out[max(0, b - pad) : min(len(out), a + pad)] = True
            # Two consecutive changes in one direction imply stairs. Cover
            # the intermediate tread and one adjacent transfer on either side.
            if previous == i - 1 and direction == np.sign(h - z):
                margin = round(0.45 / dt)
                out[max(0, visits[i - 1][1] - margin) : visits[i + 1][0] + margin] = True
            previous, direction = i, np.sign(h - z)
    return out


def paired_lift(toes, ankles, qz, dt):
    """Both feet rise together without a step. The fitted floor may move with them.

    Only compare neighbouring level holds with unchanged relative foot positions
    throughout the transfer. In particular, walking on an upper floor, a kick,
    and a brief slow apex do not constitute this evidence.
    """
    blocked = np.zeros(len(toes), bool)
    relative = toes[:, 0] - toes[:, 1]
    level = toes[:, :, 2]
    pitch = ankles[:, :, 2] - level
    aligned = np.abs(relative[:, 2]) <= 0.020
    steady = np.max(np.abs(np.diff(level, axis=0)), axis=1) <= 0.055 * dt
    steady &= np.linalg.norm(np.diff(relative, axis=0), axis=1) <= 0.060 * dt
    holds = []
    for a, end in ranges(steady & aligned[1:] & aligned[:-1]):
        b = end + 1
        if (b - a) * dt < 0.12 - 1e-5 or b - a < 3:
            continue
        if np.max(np.ptp(level[a:b], axis=0)) > 0.010 or np.mean(qz[a + 1 : b - 1]) < 0.60:
            continue
        heights = np.median(level[a:b], axis=0)
        ankle_z = np.median(ankles[a:b, :, 2], axis=0)
        for i, j, previous, previous_ankle in reversed(holds):
            if (a - j) * dt > 1.35:
                break
            if np.linalg.norm(np.ptp(relative[j - 1 : a + 1], axis=0)) > 0.015:
                break
            # Tilting both toes around planted heels is a normal counterexample.
            if np.max(np.ptp(pitch[j - 1 : a + 1], axis=0)) > 0.012:
                break
            if np.all(heights - previous > 0.018) and np.all(ankle_z - previous_ankle > 0.012):
                blocked[a:b] = True
            elif np.all(previous - heights > 0.018) and np.all(previous_ankle - ankle_z > 0.012):
                blocked[i:j] = True
        holds.append((a, b, heights, ankle_z))
    return blocked


def shelf(z, qz, plane, toes, dt):
    """Check for raised support against nearby landings even if the plane refits."""
    n = max(4, round(0.70 / dt))
    out = np.zeros(len(z), bool)
    if len(z) < n:
        return out
    win = np.lib.stride_tricks.sliding_window_view
    smooth = median_filter(z, 2 * round(0.55 / dt) + 1, mode="reflect")
    flank = round(1.3 / dt)
    pos = np.arange(len(z))
    floor = np.minimum(smooth[np.maximum(0, pos - flank)], smooth[np.minimum(len(z) - 1, pos + flank)])
    high = win(z - floor, n) > 0.017
    req = win(qz[1:-1], n - 2).mean(1) > 0.60
    detected = (high.sum(1) >= 0.90 * n) & req
    out[:] = np.convolve(detected.astype(int), np.ones(n, int)) > 0
    # A long elevated surface can host a separate level clip. Keep the
    # transition checks independent, and test stationary feet separately.
    for a, b in ranges(out):
        if (b - a) * dt >= 2 and np.median(plane[a:b] - floor[a:b]) > 0.015:
            out[a:b] = False
    quiet = np.r_[False, np.linalg.norm(np.diff(toes, axis=0), axis=2).max(1) < 0.08 * dt]
    for a, b in ranges(quiet):
        if b - a < max(3, round(0.12 / dt)):
            continue
        idx = np.arange(max(0, a - flank), min(len(z), b + flank))
        ref = quiet[idx] & (np.linalg.norm(toes[idx, :, :2] - toes[a, :, :2], axis=2).max(1) < 0.06)
        # Require a sustained reference pose outside this quiet interval.
        ref &= (idx < a) | (idx >= b)
        ref = sustained(ref, max(2, round(0.08 / dt)))
        if ref.any() and np.median(z[a:b]) - np.min(z[idx][ref]) > 0.014:
            out[a:b] = True
    return out


def nearby_floor(plane, toes, dt):
    """Only extend between matching floors and around repeated low toe visits."""
    speed = np.linalg.norm(np.diff(toes, axis=0), axis=2) / dt
    for a, b in ranges(~np.isfinite(plane)):
        if not a or b == len(plane) or abs(plane[a - 1] - plane[b]) > 0.012:
            continue
        level = 0.5 * (plane[a - 1] + plane[b])
        near = np.abs(toes[a:b, :, 2] - level) < 0.019
        hits = (near[:-1] & near[1:] & (speed[a : b - 1] < 0.25)).any(1)
        ok = grow(np.r_[True, hits] | np.r_[hits, True], round(0.18 / dt))
        plane[a:b][ok] = level


def local_flags(d, sl):
    dt = float(d["dt"])

    def sec(t):
        return max(1, round(t / dt))

    plane = d["plane"][sl].copy()
    n = len(plane)
    toes = d["toes"][sl]
    lowtoe = toes[:, :, 2].min(1)
    z = d["z"][sl]
    side = d["side"][sl]
    com = d["com"][sl]
    nearby_floor(plane, toes, dt)
    valid = np.isfinite(plane) & np.isfinite(com).all(1) & np.isfinite(toes).all((1, 2))
    h = np.fmin(np.fmin.reduce(z, axis=1), lowtoe - plane)
    q = np.full((n, 3), np.nan)
    q[1:-1] = np.diff(com, n=2, axis=0) / (G * dt**2) + [0, 0, 1]
    step, roll = steps(d, sl, dt)
    landing = alternating_steps(toes, d["ankles"][sl], dt)
    # A moving high foot can vote for a step while the low foot repeatedly
    # returns to the same floor. Require corroboration for this single cue.
    returns = grow((abs(lowtoe - plane) < 0.016) & valid, sec(0.15))
    separate = ~returns | step | landing | roll
    surface = (
        (d["level_change"][sl] & grow(separate, sec(0.18)))
        | d["intermediate_level"][sl]
        | d["open_descent"][sl]
        | d["local_slope"][sl]
        | (d["terrain"][sl] == 3)
    )
    # A long split between two supporting feet is stronger than a single
    # moving-foot vote, including the period before the trailing foot lifts.
    split_level = sustained(d["mixed_support"][sl] & d["level_change"][sl], sec(0.22))
    # One foot parked on a high tread can support weight while the other
    # rises briefly and returns to its original level. A stable low foot
    # throughout (e.g. a kick) is counterevidence for this transfer.
    high_hold = np.zeros(n, bool)
    for j in (0, 1):
        high = (toes[:, j, 2] - plane > 0.075) & (d["speed"][sl, j] < 0.12)
        for a, b in ranges(high):
            if (b - a) * dt < 0.20 - 1e-5:
                continue
            if not sustained(h[a:b] > 0.04, sec(0.10)).any():
                continue
            if not (d["mixed_support"][sl][max(0, a - sec(0.20)) : b + sec(0.20)]).any():
                continue
            high_hold[a:b] = True
    surface |= split_level | high_hold
    edge = np.abs(np.diff(plane)) > 0.015
    surface |= np.r_[False, edge] | np.r_[edge, False]
    width = 2 * sec(1.0) + 1
    upper = maximum_filter1d(np.where(valid, plane, -np.inf), width)
    lower = minimum_filter1d(np.where(valid, plane, np.inf), width)
    uneven = upper - lower > 0.018
    mixed = (d["terrain"][sl] != 1) & (
        uneven | (d["level_drift"][sl] & grow(separate, sec(0.18))) | grow(surface, sec(1.0))
    )
    # Use wider margins for sustained mixed support or a large vertical transfer.
    complex_step = grow(
        split_level | high_hold | d["intermediate_level"][sl] | d["open_descent"][sl], sec(1.35)
    )
    transfer = median_filter(lowtoe, 2 * sec(0.15) + 1)
    context = 2 * sec(2.0) + 1
    complex_step |= maximum_filter1d(transfer, context) - minimum_filter1d(transfer, context) > 0.15
    ground = (
        grow(surface | mixed, sec(0.10)) | grow((surface | mixed) & complex_step, sec(0.44)) | ~valid
    )
    # Independent coarse check for raised feet that also need support.
    raised = np.zeros(n, bool)
    for a, b in ranges((h > 0.018) & valid):
        if b - a < max(4, sec(0.16)):
            continue
        p = com[a:b, 2]
        t = np.arange(b - a) * dt
        parabola = np.linspace(p[0], p[-1], len(p)) + 0.5 * G * t * (t[-1] - t)
        if np.max(parabola - p) > max(0.018, 0.42 * G * t[-1] ** 2 / 8):
            raised[a:b] = True
    hover = np.linalg.norm(q - [0, 0, 1], axis=1) < 0.10
    uniform = np.zeros(n, bool)
    floor_known = np.isfinite(d["plane"][sl])
    for a, b in ranges((h > np.where(floor_known, 0.003, 0.012)) & hover):
        if b - a >= max(2, sec(0.05)) and (side[a:b] == 0).any():
            uniform[a:b] = True
    shelf_mask = shelf(np.fmin(h + plane, lowtoe), q[:, 2], plane, toes, dt)
    shelf_mask |= paired_lift(toes, d["ankles"][sl], q[:, 2], dt)
    uniform = grow(uniform, sec(0.04))
    static = sustained(
        (h > 0.012)
        & (np.max(d["speed"][sl, :2], axis=1) < 0.12)
        & (np.linalg.norm(q - [0, 0, 1], axis=1) < 0.16),
        max(2, sec(0.1)),
    )
    depth = (h < -0.045) | sustained(h < -0.031, max(3, sec(0.15)))
    # Merge brief dips in a raised, non-ballistic interval only while both feet stay up.
    raised |= (h > 0.012) & grow(raised, sec(0.10))
    peaks = np.flatnonzero((q[1:-1, 2] > 2) & (q[:-2, 2] < 0.5) & (q[2:, 2] < 0.5)) + 1
    pair = np.zeros(n, bool)
    for a, b in zip(peaks, peaks[1:]):
        if (b - a) * dt <= 0.25:
            pair[a : b + 1] = True
    tilt = np.zeros(n, bool)
    for a, b in ranges(
        (h > 0.001) & (np.linalg.norm(q, axis=1) > 0.25) & (np.linalg.norm(q[:, :2], axis=1) > 0.12)
    ):
        if b - a < 3:
            continue
        for i, j in ranges(np.linalg.norm(np.diff(q[a:b], axis=0), axis=1) < 0.18):
            if (j - i + 1) * dt >= 0.12 and (side[a + i : a + j + 1] == 0).any():
                tilt[a + i : a + j + 1] = True
    slide = sliding_windows(
        np.concatenate([toes[:, :, :2], d["heel_xy"][sl]], axis=1),
        z,
        side,
        np.cumsum(np.r_[False, edge]),
        dt,
        0.45,
        0.08,
    )
    slide = grow(slide, sec(0.24)) & (side == 3)
    return dict(
        landing=landing,
        shelf=shelf_mask,
        ground=ground,
        step=step,
        roll=roll,
        raised=raised,
        uniform=uniform,
        static=static,
        depth=depth,
        pair=pair,
        tilt=tilt,
        slide=slide,
    )


def flags(d, events):
    bad, cuts = quality(d, events)
    external = (d["interaction_bits"] != 0) | (d["asset_review"] & bool(d.get("has_props", False)))
    posture = d["policy_review"] | d["low_knee"] | d["low_pelvis"] | (d["side"] == 4)
    flags = dict(quality=bad, external=external, posture=posture)
    for a, b in ranges(~bad, cut_edges=cuts):
        for name, v in local_flags(d, slice(a, b)).items():
            flags.setdefault(name, np.zeros(len(bad), bool))[a:b] = v
    return flags, cuts


def decide(d, events):
    masks, cuts = flags(d, events)
    keep = ~np.logical_or.reduce(list(masks.values()))
    return keep, cuts, masks


def evaluate(m):
    return decide(*observations(m))


def process(job):
    archive, take, member, out, compare = job
    m = load(archive, member)[0]
    versions = {}
    if compare:
        from .run_context import evaluate as baseline

        observed = []

        def collect(t, data, second):
            if not second:
                observed.append(observations(m, t))

        arms, old_cuts = baseline(m, observe=collect)
        versions["maximalA"] = arms["maximalA"], old_cuts
        keep, cuts, reasons = decide(*observed[0])
    else:
        keep, cuts, reasons = evaluate(m)
    versions["local"] = keep, cuts
    np.savez_compressed(out / f"{take}.npz", y=keep, c=cuts, source=m.sha256, dt=m.dt, **reasons)
    for name, (mask, edges) in versions.items():
        for a, b in ranges(mask, cut_edges=edges):
            if m.frames[b - 1] - m.frames[a] != b - a - 1:
                raise ValueError("non-consecutive frames in an interval")
    return [
        (take, identity(take)[0], name, len(m.frames), m.dt, m.sha256, list(ranges(y, cut_edges=c)))
        for name, (y, c) in versions.items()
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--with-43", action="store_true", help="also replay run_context.maximalA")
    args = ap.parse_args()
    jobs = [(args.archive, k, path, args.out, args.with_43) for k, path in members(args.archive).items()]
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for group in pool.map(process, jobs) for r in group]
    with (
        (args.out / "takes.csv").open("w", newline="") as f,
        (args.out / "intervals.csv").open("w", newline="") as g,
    ):
        table, tracks = csv.writer(f), csv.writer(g)
        table.writerow("take family method frames dt sha256 kept clips short long_frames".split())
        tracks.writerow("take method start end_exclusive seconds".split())
        for k, family, name, n, dt, sha, spans in rows:
            sizes = np.array([b - a for a, b in spans], int)
            table.writerow(
                (
                    k,
                    family,
                    name,
                    n,
                    dt,
                    sha,
                    sizes.sum(),
                    len(sizes),
                    sum(sizes * dt < 1),
                    sizes[sizes * dt >= 2].sum(),
                )
            )
            tracks.writerows((k, name, a, b, (b - a) * dt) for a, b in spans)


if __name__ == "__main__":
    main()
