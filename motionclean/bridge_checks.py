"""Disentangle modelled clearance, secondary calibration and direct FK controls.

Everything here is post hoc. None of the synthetic schedules, references or
review indicators can enter the released clean decisions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_calibration import nearby
from .bridge_report import reads, summarize, validate
from .bridge_stress import METHODS, evaluate, minimum
from .core import digest, ranges, read, write
from .dynamics import G
from .foot_controls import heel_rock
from .geometry import velocity
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped, table
from .scene_controls import _motion, _ramp, control_motion
from .shallow_audit import landmarks
from .terrain_controls import slope_path, staircase
from .wrench_controls import _motion as fixture

RATES = (30, 60, 120)


def height_options(x):
    """A near heel already supplies an upper bound on the four-site minimum."""
    low = minimum(x)
    strict, ordinary, old = x["screened"], x["heel"], x["toe"]
    cuts = x["cuts"]
    k = ("bridge", "drop_low_top", "drop_low_bottom", "drop_heel_top", "drop_both_tops", "hover_instead")
    keep = {name: strict.copy() for name in k}
    delta = ordinary & ~strict & ~old
    for a, b in ranges(delta, cut_edges=cuts):
        if not (0 < a < b < len(old) and strict[a - 1] and strict[b] and not cuts[a : b + 1].any()):
            continue
        sl = slice(a, b)
        if not (
            x["heel_dense"][sl].all()
            and np.isfinite(x["offset"][sl]).all()
            and np.isfinite(x["toe_offset"][sl]).all()
        ):
            continue
        for name in keep:
            near = x["on"][sl] & (x["offset"][sl] >= -0.02)
            if name not in ("drop_heel_top", "drop_both_tops", "hover_instead"):
                near &= x["offset"][sl] <= 0.01
            if not (near.all(0).any() and (near & x["anchor"][sl]).any(1).all()):
                continue
            if name != "drop_low_bottom" and (low[sl] < -0.02).any():
                continue
            if (
                name not in ("drop_low_top", "drop_both_tops", "hover_instead")
                and (low[sl] > 0.01).any()
            ):
                continue
            if name == "hover_instead" and x["hover"][sl].any():
                continue
            keep[name][sl] = True
    np.testing.assert_array_equal(keep["bridge"], x["bridge"])
    np.testing.assert_array_equal(keep["bridge"], keep["drop_low_top"])
    np.testing.assert_array_equal(keep["drop_low_bottom"], x["no_low"])
    return keep


def common_rise(m, quality, cut_edges, demand):
    """Diagnostic only. Same footprint, all four points rise and later return.

    Detect an elevated, nearly stationary stance requiring support. A rising
    platform or change of coordinates can produce the same geometry.
    No support height from the classifier is used by this indicator.
    """
    hit = np.zeros(len(m.frames), bool)
    sites = m.xyz[:, landmarks(m)].reshape(len(hit), 4, 3)
    for a, b in m.pieces(quality != 2, cut_edges):
        if b - a < 3:
            continue
        p = sites[a:b]
        slow = np.linalg.norm(velocity(p, m.time[a:b]), axis=2).max(1) < 0.015
        holds = []
        for i, j in ranges(slow):
            if (j - i) * m.dt < 0.12 or np.ptp(p[i:j, :, 2], axis=0).max() > 0.008:
                continue
            holds.append((a + i, a + j, np.median(p[i:j], axis=0)))
        for previous, current, following in zip(holds, holds[1:], holds[2:]):
            left, i, y = previous
            u, v, z = current
            j, right, w = following
            if max(u - i, j - v) * m.dt > 1.5 or min(i - left, right - j) < 3 or (v - u) * m.dt < 0.2:
                continue
            if not (np.isfinite(demand[u:v]).all() and (demand[u:v] > 0.5).all()):
                continue
            if np.linalg.norm((np.stack([y, w]) - z)[..., :2], axis=-1).max() > 0.04:
                continue
            rise = z[:, 2] - np.stack((y, w))[:, :, 2]
            if rise.min() > 0.010 and np.ptp(rise) <= 0.01:
                hit[u:v] = True
    return hit


def real(job):
    archive, root, v = job
    m, _ = load(archive, v["member"])
    if m.sha256 != v["sha256"] or m.take != v["take"]:
        raise ValueError("unpaired source")
    rel = Path("masks") / (m.take + ".npz")
    d, pr, x = (load_arrays(root / k / rel) for k in ("local-r2", "probes-r1", "bridge-r1"))
    opts = height_options(x)
    fits, rows0 = nearby(m, d, x)
    options = {**opts, **{"local" + str(round(w * 1000)): y for w, y in fits.items()}}
    rise = common_rise(m, d["quality"], d["cut_edges"], pr["demand"])
    lo = minimum(x)
    foot_low = (x["toe_offset"] < -0.020).any(1)
    for name in ("toe", "screened", "heel", "limit4", "upper5"):
        options[name] = x[name]
    who = dict(take=m.take, family=v["family"])
    for detail in rows0:
        yield "local", dict(**who, **detail)
    for arm, y in options.items():
        added = y & ~x["screened"]
        extra = y & ~x["bridge"]
        dropped = x["bridge"] & ~y
        joins = len(list(ranges(added, cut_edges=x["cuts"])))
        measure = summarize(y, x["cuts"])
        trials = reads(y, x["cuts"])
        common = dict(**who, arm=arm)
        yield (
            "by_take",
            dict(
                **common,
                **measure,
                added=int(added.sum()),
                added_runs=joins,
                beyond_bridge=int(extra.sum()),
                dropped_from_bridge=int(dropped.sum()),
                hover=int((x["hover"] & y).sum()),
                more_low_toe=int((foot_low & extra).sum()),
                up_down=int((rise & y).sum()),
                up_down_all=int(rise.sum()),
                within_observation=int((y & np.isfinite(lo) & np.isfinite(pr["demand"])).sum()),
                model_above10=int((y & (lo > 0.010) & (pr["demand"] > 0.5)).sum()),
                model_above20=int((y & (lo > 0.020) & (pr["demand"] > 0.5)).sum()),
            ),
        )
        yield (
            "sampling",
            dict(
                **common,
                strict=int(trials["strict"].centers.sum()),
                return_starts=int(trials["return"].centers.sum()),
            ),
        )
    for i, j in ranges(rise):
        yield (
            "indicator",
            dict(
                **who,
                start=i,
                end=j,
                **{k: int(x[k][i:j].sum()) for k in ("toe", "screened", "heel", "bridge")},
            ),
        )


def controls():
    for fps in RATES:
        for duration, angle in ((0.12, 8), (0.32, 18)):
            for mm, tilt, hold in product(
                (0, 3, 6, 10, 12, 15, 18, 24, 32, 55), ("neutral", "distant", "close"), (0.0, 0.35)
            ):
                if tilt == "close" and (hold or duration > 0.12):
                    continue
                yield ("rock", fps, duration, angle, mm, tilt, hold)
        for rise, mm in product((0.25, 0.60), (0, 12, 24, 40, 45, 60, 80)):
            yield ("vertical", fps, rise, mm)
        for k in (
            "squat",
            "squat_reach",
            "rear_seat",
            "ballistic",
            "hover",
            "jump_up",
            "alternating_lift",
            "ground_hands",
            "braking",
        ):
            yield ("case", fps, k)
        for levels, down, mm, time in product(
            (1, 4), (False, True), (0, 10, 15, 40, 45, 50, 55, 60, 80, 170), (0.52, 1.14)
        ):
            yield ("stairs", fps, levels, down, mm, time)
        for mm, reverse in product((0, 5, 8, 20, 25), (False, True)):
            yield ("slope", fps, mm, reverse)


def vertical(fps, rise, mm):
    m = control_motion("static", fps)
    raw = m.raw.copy()
    dz = mm / 1000 * (_ramp(m.time, 2, rise) - _ramp(m.time, 2.5 + rise, rise))
    raw[:, 2] += dz
    other = _motion(m, m.nodes, raw, fps)
    np.testing.assert_allclose(
        other.xyz[:, m.human], m.xyz[:, m.human] + dz[:, None, None] * [0.0, 0.0, 1.0], atol=1e-12
    )
    return (
        other,
        (m.time >= 2) & (m.time <= 2.5 + 2 * rise),
        (m.time >= 2 + rise) & (m.time <= 2.5 + rise),
        dz,
    )


def _metrics(x, area):
    return dict(
        frames=int(area.sum()),
        **{k: int((x[k] & area).sum()) for k in METHODS},
        **{"extra_" + k: int((x[k] & ~x["screened"] & area).sum()) for k in METHODS[3:]},
    )


def _number(v):
    return round(float(v), 6) if np.isfinite(v) else ""


def simulation(case):
    kind, fps, *args = case
    mm = 0
    hold = duration = period = level = 0
    tilt = "none"
    mode = "static"
    z = None
    if kind == "rock":
        duration, angle, mm, tilt, hold = args
        params = dict(tilt_start=0.1, tilt_width=0.28) if tilt == "close" else {}
        m, core, z = heel_rock(
            fps, duration, angle, mm / 1000, tilted=tilt != "neutral", hold_s=hold, **params
        )
        broad = abs(m.time - 3) < (duration + hold) / 2 - 1e-8
        core = (abs(m.time - 3) <= hold / 2 + 1e-9) if hold else core
        mode = f"pitch_{angle}"
    elif kind == "vertical":
        period, mm = args
        m, broad, core, z = vertical(fps, period, mm)
    elif kind == "stairs":
        level, down, mm, period = args
        m, broad, core = staircase(
            fps, levels=level, down=down, rise=mm / 1000, step_s=period, swing_s=0.35, clearance=0.035
        )
        mode = "down" if down else "up"
    elif kind == "slope":
        mm, reverse = args
        m, broad = slope_path(fps, mm / 1000, reverse=reverse)
        core = broad
        mode = "return" if reverse else "one_way"
    else:
        (mode,) = args
        m, broad, core, *_ = fixture((mode, fps))
    f, x, h = evaluate(m)
    demand = np.linalg.norm(f["acc"] / G + [0, 0, 1], axis=1)
    candidate = common_rise(m, f["quality"], f["cut_edges"], demand)
    idx = np.flatnonzero(core)
    j = int(idx[len(idx) // 2]) if len(idx) else int(np.flatnonzero(broad)[0])
    common = dict(
        kind=kind,
        fps=fps,
        mode=mode,
        levels=level,
        period=period,
        height_mm=mm,
        tilt=tilt,
        duration=duration,
        hold=hold,
    )
    row = dict(
        **common,
        mid=j,
        demand_mg=_number(demand[j]),
        plane_mm=_number(f["plane"][j] * 1000),
        estimated_mm=_number(minimum(x)[j] * 1000),
        actual_mm=_number(z[j] * 1000) if z is not None else "",
        hover_center=int(h[j]),
        cuts=int(x["cuts"][broad].sum()),
        shift_indicator=int(candidate[j]),
    )
    loaded = np.zeros_like(broad) if z is None else (z > 0.010 + 1e-9) & (demand > 0.5) & broad
    for key, mask in (
        ("broad", broad),
        ("core", core),
        ("loaded", loaded),
        ("center", np.arange(len(broad)) == j),
    ):
        if key == "center" and not len(idx):
            mask = np.zeros_like(broad)
        row.update({key + "_" + k: v for k, v in _metrics(x, mask).items()})
        row[key + "_hover"] = int(h[mask].sum())
        row[key + "_rigid"] = int(candidate[mask].sum())
    row["test_center"] = int(loaded[j])
    return row


def run(archive, root, dest, workers):
    begin = perf_counter()
    if not 1 <= workers <= 4:
        raise ValueError("workers")
    meta = validate(root)
    if members(archive) != {k: v["member"] for k, v in meta.items()}:
        raise ValueError("changed archive")
    data = defaultdict(list)
    for r in meta.values():
        for kind, v in real((archive, root, r)):
            data[kind].append(v)
    n = read(root / "bridge-r1/summary.json")["bridges"]
    if len(data["local"]) != 2 * n:
        raise ValueError("incorrect calibration denominator")
    cases = list(controls())
    experiments = []
    for i, row in enumerate(parallel(simulation, cases, workers), 1):
        experiments.append(row)
        if i % 100 == 0:
            print(i, len(cases), flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    for k, v in data.items():
        if v:
            table(dest, k, v)
    for kind, keys in (("stats", ("arm",)), ("family", ("family", "arm"))):
        table(dest, kind, grouped(data["by_take"], keys, skip=("take", "family")))
    table(
        dest,
        "calibration",
        grouped(
            [
                dict(
                    horizon_ms=v["horizon_ms"],
                    tested=1,
                    frames=v["frames"],
                    unmeasured=int(not v["assessed"]),
                    keep=v["kept"],
                    kept_frames=v["frames"] * v["kept"],
                    both_flanks=int(v["kept"] and v["before"] > 0 and v["after"] > 0),
                )
                for v in data["local"]
            ],
            ("horizon_ms",),
        ),
    )
    table(dest, "controls", experiments)
    strata = []
    for r in experiments:
        group = {k: r[k] for k in ("kind", "mode", "levels", "height_mm", "tilt", "hold")}
        metrics = {k: v for k, v in r.items() if k.startswith(("broad_", "core_", "loaded_", "center_"))}
        strata.append(
            dict(
                **group,
                cases=1,
                test_center=r["test_center"],
                **metrics,
                **{"challenge_" + k: r["test_center"] * r["center_" + k] for k in METHODS},
                **{
                    "challenge_added_" + k: r["test_center"] * r["center_extra_" + k]
                    for k in METHODS[3:]
                },
            )
        )
    table(dest, "summary", grouped(strata, tuple(group)))
    report = dict(
        source=digest(root / "bridge-r1/checksums.json"),
        archive_sha256=ARCHIVE_SHA256,
        environment=environment(),
        authority="diagnostic_only",
        workers=workers,
        synthetic=len(cases),
        actual_takes=len(meta),
        gaps=n,
        rigid_intervals=len(data["indicator"]),
        wall_s=round(perf_counter() - begin, 3),
    )
    write(dest / "receipt.json", report)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
