"""Separate launch/landing evidence from measurable interior motion on frozen Run gaps.

For a run of airborne samples an exact parabolic motion has zero curvature
after subtracting free fall. Report the *smallest possible maximum coordinate
correction* for that hypothesis without labelling corrected motion as valid.
No corrective transform, scan decision or training index is produced.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import validate
from .core import digest, ranges, write
from .dynamics import G
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped, table
from .run_confidence import timing
from .run_flight import LIMIT, finite, trace
from .run_joint import plan
from .run_joint_report import details, structural
from .run_joint_trials import JOINT, checked
from .run_level_study import read_csv
from .run_mechanics import DEFAULT, landmarks
from .run_phase import intervals, roll


@lru_cache(maxsize=80)
def chords(n):
    if not 3 <= n <= 64:
        raise ValueError("short intervals with an interior only")
    i, j, k = np.asarray(list(combinations(range(n), 3))).T
    return i, j, k, ((j - i) / (k - i))[:, None]


def minimax(points, dt):
    """Best per-axis uniform affine approximation after subtracting gravity.

    For a triple i<j<k the departure of j from the chord i-k is at
    most twice the coordinate error bound and the bound is attainable.
    Fitting intercept and slope is a two-variable strip intersection per
    coordinate. Feasibility of every triple is sufficient by Helly's theorem.
    One or two samples have no interior observation.
    """
    x = np.asarray(points, float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("missing position or time step")
    if len(x) < 3:
        return None
    i, j, k, f = chords(len(x))
    p = x.copy()
    p[:, 2] += 0.5 * G * (np.arange(len(x)) * dt) ** 2
    return np.max(np.abs(p[j] - (1 - f) * p[i] - f * p[k]), axis=0) * 0.5


def inner(c, hi, dt):
    """No position or difference outside a continuous high interval is used."""
    hi = np.asarray(hi)
    if hi.dtype != bool or hi.shape != (len(c),):
        raise ValueError("height observations")
    block = list(ranges(hi))
    good = [(a, b) for a, b in block if b - a >= 3]
    result = dict(
        high=int(hi.sum()),
        longest=max((b - a for a, b in block), default=0),
        interior=sum(b - a - 2 for a, b in good),
        peak="",
        horizontal="",
        vertical="",
        horizontal_dominant="",
        minimax_mm="",
        horizontal_mm="",
        vertical_mm="",
    )
    if not good:
        return result
    q = np.concatenate([np.diff(c[a:b], n=2, axis=0) / (G * dt**2) + [0, 0, 1] for a, b in good])
    norm = np.linalg.norm(q, axis=1)
    z = q[np.argmax(norm)]
    d = np.max([minimax(c[a:b], dt) for a, b in good], axis=0)
    horizontal = np.linalg.norm(z[:2])
    result.update(
        peak=finite(norm.max()),
        horizontal=finite(horizontal),
        vertical=finite(z[2]),
        horizontal_dominant=int(horizontal > abs(z[2])),
        minimax_mm=finite(d.max(), 1000),
        horizontal_mm=finite(d[:2].max(), 1000),
        vertical_mm=finite(d[2], 1000),
    )
    return result


def measure(t, e, feet, rec):
    a, b = e.a, e.b
    dt = float(t.f["dt"])
    c = t.com[a - 1 : b + 1]
    side, _ = roll(t, feet, e, DEFAULT)
    cap, stance, left, right = timing(feet, e, side, dt)
    idx = np.flatnonzero(stance == 0)
    q = np.diff(c, n=2, axis=0) / (G * dt**2) + [0, 0, 1]
    if len(idx) != rec["free"]:
        raise ArithmeticError("different contact stencil")
    z = t.low[a:b]
    values = dict(
        free=len(idx),
        free_peak="",
        peak_frame="",
        peak_mm="",
        boundary=0,
        support_cone=0,
        peak_horizontal="",
        peak_vertical="",
        timing_changed=int(left > 0 or right > 0),
        peak_cap="",
        shifted_only=int(rec["time_shift"] and not rec["time_grid"]),
        grid_only=int(rec["time_grid"] and not rec["time_shift"]),
    )
    if len(idx):
        k = int(idx[np.argmax(np.linalg.norm(q[idx], axis=1))])
        x = q[k]
        values.update(
            free_peak=finite(np.linalg.norm(x)),
            peak_frame=a + k,
            peak_mm=finite(z[k], 1000),
            boundary=int(k == idx[0] or k == idx[-1]),
            support_cone=int(np.linalg.norm(x[:2]) <= DEFAULT.mu * x[2]),
            peak_horizontal=finite(np.linalg.norm(x[:2])),
            peak_vertical=finite(x[2]),
            peak_cap=finite(cap[k]),
        )
    tests = {"nominal": z > 0.010, "nine": t.low_min[a:b] > 0.010, "unassigned": stance == 0}
    for key, flag in tests.items():
        values.update({key + "_" + k: v for k, v in inner(c[1:-1], flag, dt).items()})
    whole = minimax(c, dt)
    values.update(
        whole_mm=finite(whole.max(), 1000),
        proposed=int(rec["CJ_pass"] and rec["parent_kept"] < rec["frames"]),
        exceedance=int(rec["high"] == 0 and rec["force_rms_free"] != "" and rec["force_rms_free"] > 0.5),
    )
    return values


def upper(d):
    peak = d["nominal_peak"]
    has = peak != ""
    tip = has and peak <= LIMIT
    boundary = bool(d["boundary"] and d["support_cone"] and d["peak_mm"] <= 20)
    robust = d["nine_peak"] != "" and d["nine_peak"] <= LIMIT
    same_at_all_heights = tip and robust and d["nominal_interior"] == d["nine_interior"]
    return dict(
        all=True,
        interior=has,
        peak14=tip,
        peak25=has and peak <= 0.25,
        peak50=has and peak <= 0.5,
        peak14_boundary=tip and boundary,
        peak14_nine=same_at_all_heights,
        stable_boundary=same_at_all_heights and boundary,
        **{"position" + str(i): has and d["nominal_minimax_mm"] <= i * 0.1 for i in (5, 10, 20)},
    )


def observations(job):
    archive, root, r, expected = job
    m, _ = load(archive, r["member"])
    if m.take != r["take"] or m.sha256 != r["sha256"]:
        raise ValueError("nonmatching motion")
    t = trace(m, load_arrays(root / "bridge-r1/masks" / (m.take + ".npz")))
    feet = landmarks(t)
    out = plan(m, t)
    events = {}
    for e, rec in zip(intervals(t), out.events, strict=True):
        results = measure(t, e, feet, rec)
        events[e.a] = dict(take=m.take, start=e.a, end=e.b, **results)
    affected = Counter()
    gaps = []
    potential = []
    for arm, label in (("base", "shape"), ("CJH", "trajectory")):
        old = out.masks[arm]
        estimates = {}
        source = [dict(take=m.take, arm=arm, **r) for r in details(t, out, arm)]
        ref = [g for g in expected if g["arm"] == arm]
        if [{k: str(v) for k, v in g.items()} for g in source] != ref:
            raise ValueError("gap ledger changed")
        for gap in source:
            if gap["cause"] != label:
                continue
            if gap["parents"] != 1 or gap["cut"]:
                raise ValueError("ambiguous parent")
            a, b = gap["start"], gap["end"]
            k = int(gap["events"])
            d = events[k]
            if not k <= a <= b <= d["end"]:
                raise ValueError("gap not contained")
            affected[arm, k] += 1
            gaps.append(
                dict(
                    take=m.take,
                    arm=arm,
                    gap=gap["gap"],
                    start=a,
                    end=b,
                    frames=b - a,
                    event=k,
                    **{u: int(v) for u, v in upper(d).items()},
                )
            )
            for key, value in upper(d).items():
                if key not in estimates:
                    estimates[key] = old.copy()
                if value:
                    estimates[key][a:b] = True
        for method, y in estimates.items():
            potential.append(
                dict(take=m.take, arm=arm, method=method, **structural(old, y, t.cuts, m.dt))
            )
    return (
        [dict(**d, base=affected["base", k], CJH=affected["CJH", k]) for k, d in events.items()],
        gaps,
        potential,
    )


def playback(section, m, a, b, extra):
    # Intersect measurements by the prescribed physical window. Only the
    # reporter sees the generation interval. The detector gets the full take.
    t = trace(m)
    result = plan(m, t, sweep=True)
    q = np.diff(t.com[a - 1 : b + 1], n=2, axis=0) / (G * m.dt**2) + [0, 0, 1]
    center = np.linalg.norm(q, axis=1)
    active = center > LIMIT
    actual = [e for e in result.events if e["start"] < b and e["end"] > a]
    prev = result.masks["base"][a:b]
    scores = dict(
        section=section,
        **extra,
        frames=b - a,
        force_frames=int(active.sum()),
        sampled_peak=finite(center.max()),
        mean_force=finite(np.linalg.norm(np.mean(q, axis=0))),
        minimum_mm=finite(t.low[a:b].min(), 1000),
        min_nine_mm=finite(t.low_min[a:b].min(), 1000),
        high=int((t.low[a:b] > 0.01).sum()),
        aligned=int(any(e["start"] == a and e["end"] == b for e in actual)),
        segment_mm=finite(minimax(t.com[a - 1 : b + 1], m.dt).max(), 1000),
        contact=int(t.contact[a:b].sum()),
        terrain=int((t.f["terrain"][a:b] != 1).sum()),
        available=int(any(e["prior"] for e in actual)),
    )
    for k in (
        "base",
        "C",
        "J",
        "CJ",
        "CJH",
        "time_shift",
        "time_grid",
        "no_shape",
        "no_impulse",
        "no_high",
        "no_screen",
        "no_roll",
    ):
        y = result.masks[k] if k in result.masks else result.sweep[k]
        v = y[a:b]
        scores.update(
            {
                k + "_full": int(v.all()),
                k + "_new": int(v.all() and not prev.all()),
                k + "_kept": int(v.sum()),
                k + "_exposure": int((v & ~prev & active).sum()),
                k + "_gain": int((v & ~prev).sum()),
            }
        )
    return scores, t


def waves(job):
    from .run_exchange import runner

    fps, n, speed, width = job
    # Five levels near the observed weak-pulse counterexample plus a wider sweep.
    rows = []
    for amp in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.6, 2.0, 3.0, 4.0, 6.0):
        m, a, b, demand, h = runner(
            n, speed, 0.045, fps=fps, smooth_width=width, wave_m=0.001 * amp, brake=4.5
        )
        if h[a:b].min() <= 0:
            raise ValueError("contact in known flight")
        foot = m.xyz[:, [m.names.index(s + "Ankle_tip") for s in ("Left", "Right")]]
        row, t = playback(
            "wave", m, a, b, dict(fps=fps, n=n, speed=speed, width=width, amplitude_mm=amp)
        )
        if not amp:
            pose = foot
            origin = t.com
        np.testing.assert_allclose(foot, pose, atol=1e-9, rtol=0)
        phase = np.sin(2 * np.pi * np.arange(1, b - a + 1) / (b - a + 1)) ** 3
        np.testing.assert_allclose(
            t.com[a:b, 1] - origin[a:b, 1], phase * amp * 0.001, atol=1e-8, rtol=0
        )
        # The continuous peak is analytic, while the observed three-point
        # differences have rate-dependent amplitudes. Keep both values.
        T = (b - a + 1) * m.dt
        peak = amp * 0.001 * 3 * (2 * np.pi / T) ** 2 / G
        rows.append(
            dict(**row, analytic_peak=finite(peak), max_motion_mm=finite(np.max(abs(phase)) * amp))
        )
    return rows


def brake_pair(job):
    from .run_exchange import runner

    n, speed, h = job
    rows = []
    for condition, brake, interval in (
        ("initial", 0, 0.17),
        ("brake", 4.5, 0.17),
        ("swing", 0, 0.20),
        ("both", 4.5, 0.20),
    ):
        m, a, b, q, _ = runner(n, speed, h, brake=brake, interval=interval)
        grid = tuple(range(a, b))
        if np.linalg.norm(q, axis=1).max() > 1e-5:
            raise ValueError("wrong force")
        row, t = playback(
            "brake", m, a, b, dict(n=n, speed=speed, gap_mm=round(1000 * h), condition=condition)
        )
        if condition == "initial":
            x = m.xyz[a - 1 : b + 1]
            c = t.com[a - 1 : b + 1]
        if condition == "brake":
            np.testing.assert_allclose(m.xyz[a - 1 : b + 1], x, atol=1e-10, rtol=0)
        np.testing.assert_allclose(t.com[a - 1 : b + 1], c, atol=2e-9, rtol=0)
        required = np.diff(t.com, n=2, axis=0) / (G * m.dt**2) + [0, 0, 1]
        endpoint = [a - 2, b - 1]
        outward = [a - 3, b]

        def friction(ii):
            z = required[ii]
            if z[:, 2].min() <= 0:
                return ""
            return finite(np.max(np.linalg.norm(z[:, :2], axis=1) / z[:, 2]))

        rows.append(
            dict(
                **row,
                endpoint_mu=friction(endpoint),
                adjacent_mu=friction(outward),
                left=t.reason[a - 2],
                right=t.reason[b + 1],
                terrain_frames=int((t.f["terrain"][list(grid)] != 1).sum()),
            )
        )
    return rows


def hazards(job):
    from .run_exchange import runner

    n, v, width = job
    rows = []
    for profile, options in (
        ("gravity", {}),
        ("uniform", dict(arc=0.0)),
        ("lateral", dict(horizontal=0.30)),
        ("opposite", dict(alternate=0.45)),
    ):
        if profile == "opposite" and n == 1:
            continue
        m, a, b, q, h = runner(n, v, 0.013, smooth_width=width, **options)
        info, t = playback("smooth", m, a, b, dict(n=n, speed=v, width=width, profile=profile))
        rows.append(info)
    return rows


def collect(worker, items, count):
    return [v for group in parallel(worker, list(items), count) for v in group]


def study(archive, root, dest, workers):
    from .run_exchange import GRID

    if dest.exists() or not 1 <= workers <= 4:
        raise ValueError("output or workers")
    env = environment()
    start = perf_counter()
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("different archive")
    checked(root, "selected")
    expect = read_csv(root / JOINT, "gaps.csv")
    data = dict(events=[], gaps=[], potential=[])
    tasks = [
        (archive, root, r, [g for g in expect if g["take"] == r["take"]])
        for r in records.values()
        if r["family"] == "run"
    ]
    for bundle in parallel(observations, tasks, workers):
        for values, rows in zip(data.values(), bundle, strict=True):
            values.extend(rows)
    data["summary"] = grouped(data["potential"], ("arm", "method"), skip=("take",))
    print("gaps", len(data["gaps"]), round(perf_counter() - start, 2), flush=True)
    data["brake"] = collect(brake_pair, GRID, workers)
    data["smooth"] = collect(
        hazards, product((1, 2), (0.9, 1.2), (0.108, 0.112, 0.120, 0.130, 0.150)), workers
    )
    data["waves"] = collect(
        waves, product((30, 60, 120), (2, 3, 4), (0.9, 1.2), (0.108, 0.120, 0.150)), workers
    )
    dest.mkdir(parents=True, exist_ok=False)
    for k, v in data.items():
        table(dest, k, v)
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            parent=digest(root / JOINT / "checksums.json"),
            workers=workers,
            rows={k: len(v) for k, v in data.items()},
            wall_s=round(perf_counter() - start, 3),
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    study(args.archive, args.root, args.dest, args.workers)
