"""Resolve the measurement limits of local support-height evidence.

The paired displacement witness is diagnostic. It has no permission to
delete or relabel source frames. The scanner never reads these IK targets.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, ranges, read, rows, write
from .geometry import velocity
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_probes import force_distance
from .lafan_report import grouped, table
from .lafan_scan import verify
from .rawclean import layers, raw_scan
from .scene_controls import _motion, control_motion
from .scene_scan import SceneConfig, _spans, classify, scene_scan
from .terrain_controls import slope_path, staircase
from .virtual_foot import augment, heels
from .wrench_ablation import contacts, schedule
from .wrench_report import fragmentation, segment_edges

LIMITS = (8, 20, 40)
RISES = (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 120, 170)
SLOPES = (0, 2, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25)


def landmarks(m):
    def site(side, choices):
        return next(m.names.index(side + c) for c in choices if side + c in m.names)

    return [[site(s, ("Foot", "Ankle")), site(s, ("ToeBase", "Ankle_tip"))] for s in ("Left", "Right")]


def displacement_witnesses(m, spans):
    """Two independent feet. All four landmarks must change level together.

    Compare stationary bilateral poses inside an intact recording. Never use
    the scanner's plane labels, global minimum, expected step size or file name.
    A coordinate drift of both feet can be indistinguishable from real elevation.
    """
    result = {k: np.zeros(len(m.frames), bool) for k in LIMITS}
    pts = m.xyz[:, landmarks(m)]
    pad = max(1, round(0.1 / m.dt))
    for left, right in spans:
        p = pts[left:right]
        if len(p) < 2:
            continue
        speed = np.linalg.norm(velocity(p, m.time[left:right]), axis=-1).max((1, 2))
        dz = p[:, :, 0, 2] - p[:, :, 1, 2]
        level = (speed < 0.12) & ((dz > 0.04) & (dz < 0.13)).all(1)
        stable = []
        for a, b in ranges(level):
            if (b - a) * m.dt < 0.10 or np.ptp(p[a:b, :, :, 2], axis=0).max() > 0.008:
                continue
            med = np.median(p[a:b], axis=0)
            if abs(med[0, 1, 2] - med[1, 1, 2]) > 0.025:
                continue
            stable.append((a, b, med))
        for i, (_, b, first) in enumerate(stable):
            for a, _, last in stable[i + 1 :]:
                if (a - b) * m.dt > 12.0:
                    break
                delta = last - first
                travel = delta[:, 1, :2]
                if np.linalg.norm(travel, axis=1).min() < 0.10 or travel[0] @ travel[1] <= 0:
                    continue
                heights = delta[:, :, 2]
                if np.ptp(heights) > 0.008 or heights.min() * heights.max() <= 0:
                    continue
                threshold = abs(float(np.median(heights)))
                for mm, mask in result.items():
                    if threshold >= mm * 0.001 - 1e-9:
                        mask[max(left, left + b - pad) : min(right, left + a + pad)] = True
                # The first mutually supported change is local evidence.
                # Do not extend through unrelated later movements.
                if threshold >= min(LIMITS) * 0.001 - 1e-9:
                    break
    return result


def cases():
    for fps in (30, 60, 120):
        for levels in (1, 4):
            times = (0.42, 0.64, 1.14, 3.50) if levels == 1 else (0.48, 0.64, 0.87, 1.14)
            if fps == 30:
                heights = RISES
            else:
                times = (times[0], 1.14)
                heights = (0, 10, 20, 45, 50, 55, 60, 80, 170)
            for down, mm, dt in product((False, True), heights, times):
                yield ("step", fps, levels, "down" if down else "up", mm, dt)
        for mm, reverse in product(SLOPES, (False, True)):
            yield ("slope", fps, 8, "return" if reverse else "one_way", mm, 1.13)
        for key in (
            "alternating_lift",
            "single_lift",
            "squat",
            "static",
            "ballistic",
            "ground_hands",
            "flat_steps",
        ):
            yield ("negative", fps, 0, key, 0, 0)
        for mm in (10, 20, 40):
            yield ("drift", fps, 1, "flat_translation", mm, 1.14)


def make(case):
    label, fps, levels, direction, mm, step = case
    if label == "step":
        return staircase(
            fps,
            levels=levels,
            down=direction == "down",
            rise=mm / 1000,
            step_s=step,
            swing_s=0.35,
            clearance=0.035,
        )
    if label == "slope":
        m, region = slope_path(fps, rise=mm / 1000, reverse=direction == "return")
    elif label == "drift":
        # A flat walk with an imposed change to the laboratory Z origin.
        m, region, _ = staircase(fps, levels=1, rise=0, step_s=step, swing_s=0.35, clearance=0.035)
        raw = m.raw.copy()
        u = np.clip((m.time - 2) / (step + 0.35), 0.0, 1.0)
        raw[:, 2] += mm / 1000 * u * u * (3 - 2 * u)
        m = _motion(m, m.nodes, raw, fps)
    else:
        m = control_motion(direction, fps)
        region = np.ones(len(m.frames), bool)
    return m, region, np.zeros_like(region)


def test_case(case):
    label, fps, levels, direction, mm, step = case
    m, cross, mixed = make(case)
    cfg = SceneConfig()
    quality, cuts = layers(m.frames, raw_scan(m, "fusion")[0]["events"])
    f, _ = scene_scan(m, quality, cfg, cut_edges=cuts)
    f.update(classify(f, cfg, "fusion"))
    checks = displacement_witnesses(m, _spans(f))
    proposals = heels(m, f, cfg)
    previous = None
    out = []
    for key, g in (
        ("toe", f),
        ("heel", augment(f, proposals)),
        ("screened", augment(f, proposals, screened=True)),
    ):
        eligible = g["derivative_ok"] & np.isfinite(g["plane"]) & (g["span"] >= 0)
        score = force_distance(g["acc"], contacts(g, cfg).any(1), cfg.friction)
        sched = schedule(g, cfg, "dense", eligible, score)
        y = sched.decision(score > cfg.dynamic_limit)
        if previous is None:
            previous = y
        values = dict(
            kind=label,
            fps=fps,
            levels=levels,
            direction=direction,
            rise_mm=mm,
            step_s=step,
            contact=key,
            frames=len(y),
            in_transfer=int(cross.sum()),
            in_mixed=int(mixed.sum()),
            a_pass=int((cross & (quality == 0)).sum()),
            kept=int((cross & y).sum()),
            mixed_kept=int((mixed & y).sum()),
            gained=int((cross & y & ~previous).sum()),
            lost=int((cross & previous & ~y).sum()),
            outside=int((y & ~cross).sum()),
        )
        for limit, review in checks.items():
            values["remaining_" + str(limit)] = int((cross & y & ~review).sum())
            values["mixed_remaining_" + str(limit)] = int((mixed & y & ~review).sum())
            values["extra_review_" + str(limit)] = int((~cross & y & review).sum())
        out.append(values)
    return out


def source(job):
    archive, root, meta = job
    m, _ = load(archive, meta["member"])
    if m.sha256 != meta["sha256"] or m.take != meta["take"]:
        raise ValueError("unpaired take")
    d = load_arrays(root / "masks" / (m.take + ".npz"))
    spans = m.pieces(d["quality"] != 2, d["cut_edges"])
    checks = displacement_witnesses(m, spans)
    base = d["fusion"]
    result = []
    for mm, mask in checks.items():
        keep = base & ~mask
        counts = fragmentation(keep, segment_edges(d), m.dt)
        result.append(
            dict(
                take=m.take,
                family=meta["family"],
                threshold_mm=mm,
                frames=len(base),
                flagged=int(mask.sum()),
                baseline=int(base.sum()),
                kept=int(keep.sum()),
                additional_review=int((base & mask).sum()),
                recordings=int(bool((base & mask).any())),
                clips=counts["clips"],
                short=counts["short"],
            )
        )
    return result


def study(archive, original, dest, workers=1):
    start = perf_counter()
    if not 1 <= workers <= 4:
        raise ValueError("1–4 workers")
    verify(original)
    listing = members(archive)
    records = list(rows(original / "takes.jsonl"))
    params = read(original / "params.json")
    checks = read(original / "checksums.json")
    if (
        len(records) != 77
        or {r["take"]: r["member"] for r in records} != listing
        or params["archive_sha256"] != ARCHIVE_SHA256
        or SceneConfig.from_snapshot(params["scene"]) != SceneConfig()
        or any("masks/" + name + ".npz" not in checks for name in listing)
    ):
        raise ValueError("unpaired input or reference configuration")
    dest.mkdir(parents=True, exist_ok=False)
    data = []
    cases_list = list(cases())
    for i, result in enumerate(parallel(test_case, cases_list, workers), 1):
        if i % 100 == 0:
            print(i, len(cases_list), flush=True)
        data.extend(result)
    table(dest, "cases", data)
    table(
        dest,
        "sweep",
        grouped(data, ("kind", "fps", "levels", "rise_mm", "contact"), skip=("direction", "step_s")),
    )
    jobs = [(archive, original, m) for m in records]
    actual = [v for group in parallel(source, jobs, workers) for v in group]
    table(dest, "review_take", actual)
    table(dest, "review_family", grouped(actual, ("family", "threshold_mm"), skip=("take",)))
    table(dest, "review", grouped(actual, ("threshold_mm",), skip=("take", "family")))
    summary = dict(
        environment=environment(),
        candidate=digest(original / "checksums.json"),
        source_takes=len(records),
        synthetic=len(cases_list),
        paired_arms=len(data),
        workers=workers,
        wall_s=perf_counter() - start,
        authority="review_diagnostics_only",
    )
    write(dest / "receipt.json", summary)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir()) if p.is_file()})
    print(summary["source_takes"], summary["synthetic"], summary["wall_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "original", "dest"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    study(**vars(parser.parse_args()))
