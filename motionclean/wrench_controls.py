"""Independent IK, slope, non-ballistic hover, and withheld heel-site challenges.

Do not use these results to fit a new threshold. Synthetic trajectories are
defined analytically. HOLD remains an estimated-landmark proxy only.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, read, rows, write
from .dynamics import G
from .foot_controls import heel_rock
from .inventory import environment, frozen, load_arrays, load_source, parallel
from .lafan_report import grouped, table
from .lafan_scan import verify
from .lafan_wrench import unpack
from .pendulum import rows as pendulum_rows
from .scene_controls import control_motion
from .scene_scan import SceneConfig, classify, scene_scan
from .terrain_controls import slope_path, staircase
from .virtual_foot import estimate_heels
from .wrench_ablation import BASE, run_arms
from .wrench_report import segment_edges, split


def control_cases():
    for fps in (30, 60, 120):
        for seconds, angle in ((0.12, 8.0), (0.32, 18.0)):
            for gap, tilted in product((0, 1, 3, 4, 6, 12, 25, 55), (False, True)):
                yield ("rock", fps, seconds, angle, gap, tilted)
        for name in (
            "rear_seat",
            "squat",
            "squat_reach",
            "braking",
            "static",
            "alternating_lift",
            "slide",
            "ballistic",
            "jump_up",
            "hover",
            "ground_hands",
        ):
            yield (name, fps)
        for grade, reverse in product((0.0, 0.02, 0.025), (True, False)):
            yield ("slope", fps, grade, reverse)
        for down, rise, fast in product((False, True), (0.00, 0.08, 0.17), (False, True)):
            yield ("step", fps, down, rise, fast)


def _motion(case):
    label, fps, *args = case
    if label == "rock":
        duration, angle, gap, tilted = args
        m, core, dist = heel_rock(fps, duration, angle, gap / 1000, tilted=tilted)
        # The *whole* positive-height episode, including both shoulders of the pulse.
        broad = abs(m.time - 3) < duration / 2 - 1e-8
        assert (dist[broad] > 0).all() if gap else (dist[broad] == 0).all()
        return m, broad, core, "toe_pitch" if tilted else "level", gap, duration
    if label == "step":
        down, rise, fast = args
        params = dict(levels=4, step_s=0.59, swing_s=0.31, clearance=0.035) if fast else {}
        m, ref, mixed = staircase(fps, down=down, rise=rise, **params)
        return (
            m,
            ref,
            mixed,
            ("down" if down else "up") + ("_fast" if fast else "_slow"),
            round(1000 * rise),
            0,
        )
    if label == "slope":
        rise, reverse = args
        m, ref = slope_path(fps, rise, reverse)
        return m, ref, ref, "both_ways" if reverse else "one_way", round(1000 * rise), 0
    m = control_motion(label, fps)
    t = m.time
    if label in ("rear_seat", "squat", "squat_reach"):
        ref = (t >= 2.45) & (t < 3.55)
    elif label in ("ballistic", "hover", "jump_up"):
        ref = (t > 2.0) & (t < 2.50)
    elif label == "alternating_lift":
        ref = ((t >= 2.05) & (t < 2.71)) | ((t >= 6.65) & (t < 7.31))
    else:
        ref = (t >= 1) & (t < 5.0)
    core = ref if label not in ("ballistic", "jump_up", "hover") else (t >= 2.18) & (t < 2.32)
    return m, ref, core, "control", 0, 0


def _control(case):
    m, ref, core, condition, gap, duration = _motion(case)
    cfg = SceneConfig()
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8), cfg)
    f.update(classify(f, cfg, "fusion"))
    trial = run_arms(m, f, cfg, sweep=False)
    s = trial.signals
    records = []
    for key, keep in trial.masks.items():
        prior, contact, cadence, check = key
        if prior != "reference" or cadence not in ("source", "dense"):
            continue
        if check not in (
            "force",
            "wrench",
            "wrench_quiet_cop20",
            "wrench_cop20",
            "gap_force",
            "gap_cop20",
            "gap_whole",
            "gap_stable",
        ):
            continue
        x = trial.masks["reference", "toe", cadence, "force"]
        plus = keep & ~x
        minus = x & ~keep
        rec = dict(
            case=case[0],
            fps=case[1],
            setting=condition,
            height_mm=gap,
            duration=duration,
            contact=contact,
            cadence=cadence,
            check=check,
            frames=int(ref.sum()),
            core=int(core.sum()),
            original=int((x & ref).sum()),
            kept=int((keep & ref).sum()),
            gained=int((plus & ref).sum()),
            lost=int((minus & ref).sum()),
            core_original=int((x & core).sum()),
            core_kept=int((keep & core).sum()),
            core_gained=int((plus & core).sum()),
            core_lost=int((minus & core).sum()),
            complete=int(keep[ref].all()),
            any_hit=int(keep[ref].any()),
        )
        records.append(rec)
    j = int(round(3 / m.dt))

    def mm(x):
        return round(1000 * x, 6) if np.isfinite(x) else ""

    center = dict(
        case=case[0],
        fps=case[1],
        setting=condition,
        height_mm=gap,
        duration=duration,
        source_frame=j,
        measured=int(s["angular"][j]),
        quiet=int(s["quiet"][j]),
        heel_z_mm=mm(s["heel_offset"][j, 0]),
        demand_mg=round(np.linalg.norm(f["acc"][j] / G + [0, 0, 1]), 6),
        **{k + "_cop_mm": mm(s[k + "_cop_m"][j]) for k in ("toe", "heel", "screened", "patch")},
        **{
            k + "_wrench_conflict": int(s[k + "_extra"][j] | s[k + "_force"][j])
            for k in ("toe", "heel", "screened", "patch")
        },
    )
    return records, center


def hold_proxy(job):
    root, meta, cache, signature = job
    if (
        meta["split"] not in ("development", "calibration")
        or meta["family"] != "walk"
        or meta["source"] != "hold"
        or digest(cache) != signature
    ):
        raise ValueError("unexpected HOLD cohort")
    m = load_source(root, meta)
    b = load_arrays(cache)
    if not np.array_equal(b["frame"], m.frames) or not np.array_equal(b["valid"], m.valid):
        raise ValueError("unpaired landmarks")
    cfg = SceneConfig()
    use = m.valid & (b["quality"] == 0)
    out = []
    # No heel-dependent fitted plane enters either trial. Only the frozen A segmentation,
    # toe observations and the original nominal z=0 assumption are available at fit time.
    toe = [list(b["names"]).index(side + "SoleToe_Estimated") for side in ("Left", "Right")]
    heel = [list(b["names"]).index(side + "SoleHeel_Estimated") for side in ("Left", "Right")]
    for kind in ("zero", "toe_median"):
        floor = np.zeros(len(use))
        if kind == "toe_median":
            floor[:] = np.nan
            for a, j in m.pieces(b["span"] >= 0, b["cut_edges"]):
                heights = b["sites"][a:j, toe, 2][b["active"][a:j, toe]]
                if len(heights) >= 10:
                    floor[a:j] = np.median(heights)
        models = tuple((back, 0.0) for back in (0.0, 0.02, 0.04, 0.06))
        premise = dict(span=b["span"], cut_edges=b["cut_edges"], plane=floor)
        xyz, _, _, on, seen = estimate_heels(m, premise, cfg, models, hold=True)
        signal = b["active"] & (abs(b["sites"][:, :, 2] - floor[:, None]) <= cfg.tolerance)
        reference = signal[:, heel]
        empty = use & np.isfinite(floor) & ~signal[:, toe].any(1)
        for i, (back, _) in enumerate(models):
            predicted = on[:, :, i]
            real = reference.any(1) & empty
            hypoth = predicted.any(1) & empty
            same = empty & (reference & predicted).any(1)
            diff = xyz[:, :, i] - b["sites"][:, heel]
            matched = empty[:, None] & reference & seen
            err = np.linalg.norm(diff, axis=2)[matched]
            dz = abs(diff[:, :, 2])[matched]

            def secs(x):
                return float(np.sum(x) * m.dt)

            out.append(
                dict(
                    split=meta["split"],
                    floor=kind,
                    back_mm=int(round(1000 * back)),
                    takes=1,
                    valid_s=secs(use),
                    floor_s=secs(use & np.isfinite(floor)),
                    empty_s=secs(empty),
                    calibrated_s=secs(empty & seen.all(1)),
                    heel_s=secs(real),
                    same_side_s=secs(same),
                    wrong_side_only_s=secs(real & hypoth & ~same),
                    missed_s=secs(real & ~hypoth),
                    extra_s=secs(hypoth & ~real),
                    side_s=secs(matched),
                    total_error_mm_s=secs(err * 1000),
                    total_height_error_mm_s=secs(dz * 1000),
                )
            )
    return out


def hold_rows(root, run, workers):
    folder = run / "scans" / "fusion"
    files = read(folder / "checksums.json")
    jobs = []
    for r in frozen(run):
        if (
            r["source"] == "hold"
            and r["split"] in ("development", "calibration")
            and r["status"] == "ready"
            and r["family"] == "walk"
        ):
            name = "cache/" + r["id"] + ".b.npz"
            jobs.append((root, r, folder / name, files[name]))
    if len(jobs) != 54:
        raise ValueError("expected the complete 54-recording non-test walking cohort")
    records = [row for bunch in parallel(hold_proxy, jobs, workers) for row in bunch]
    for d in grouped(records, ("split", "floor", "back_mm")):
        if not np.isclose(d["heel_s"], d["missed_s"] + d["same_side_s"] + d["wrong_side_only_s"]):
            raise ValueError("HOLD marker balance")
        for k in ("error", "height_error"):
            d[k + "_mm"] = d.pop("total_" + k + "_mm_s") / d["side_s"] if d["side_s"] else ""
        yield {k: round(v, 6) if isinstance(v, float) else v for k, v in d.items()}


def cadence_row(trial, d, method):
    masks = trial.masks
    h = trial.signals
    raw = masks[BASE]
    alt = masks["reference", method, "source", "force"]
    dense = masks["reference", "toe", "dense", "force"]
    changed = masks["reference", method, "dense", "force"]
    cuts = segment_edges(d)
    extra = ~raw & alt
    lost = raw & ~alt
    out = dict(contact=method, frames=len(alt), added=int(extra.sum()), lost=int(lost.sum()))
    for what, z in [("added", extra), ("lost", lost)]:
        for a, b in product((False, True), repeat=2):
            out[f"{what}_dense_{int(a)}{int(b)}"] = int((z & (dense == a) & (changed == b)).sum())
    for key, z in [
        ("reference", raw),
        ("rebuilt", alt),
        ("wrench", masks["reference", method, "source", "wrench"]),
    ]:
        i, j = split(z, cuts)
        lens = j - i
        for min_size in (30, 60, 90, 150):
            out[f"{key}_len{min_size}"] = int(lens[lens >= min_size].sum())
    delta = h[method + "_cop_m"]
    out["added_cop_missing"] = int((extra & ~np.isfinite(delta)).sum())
    out["added_cop20"] = int((extra & (delta > 0.02)).sum())
    out["added_cop50"] = int((extra & (delta > 0.05)).sum())
    out["added_same_time"] = int((extra & h["sampled"] & h[method + "_sampled"]).sum())
    out["added_new_skip"] = int((extra & ~h[method + "_sampled"]).sum())
    out["added_reprobe"] = int((extra & ~h["sampled"] & h[method + "_sampled"]).sum())
    return out


def cadence_rows(candidate, experiment):
    verify(candidate)
    verify(experiment)
    if read(experiment / "params.json")["candidate"] != digest(candidate / "checksums.json"):
        raise ValueError("unpaired experiment")
    entries = []
    for m in rows(candidate / "takes.jsonl"):
        name = "masks/" + m["take"] + ".npz"
        t = unpack(experiment / name)
        d = load_arrays(candidate / name)
        np.testing.assert_array_equal(d["fusion"], t.masks[BASE])
        for method in ("heel", "screened"):
            value = cadence_row(t, d, method)
            for scope in (m["family"], "all"):
                entries.append(dict(scope=scope, **value))
    return grouped(entries, ("scope", "contact"))


def study(dest, workers=1, candidate=None, experiment=None, hold_run=None, hold_root=None):
    start = perf_counter()
    if (
        not 1 <= workers <= 4
        or (candidate is None) != (experiment is None)
        or (hold_run is None) != (hold_root is None)
    ):
        raise ValueError("expected paired inputs")
    dest.mkdir(parents=True, exist_ok=False)
    env = environment()
    if candidate:
        table(dest, "cadence", cadence_rows(candidate, experiment))
    if hold_run:
        table(dest, "heel_proxy", hold_rows(hold_root, hold_run, workers))
    table(dest, "pendulum", pendulum_rows())
    rows_, center = [], []
    jobs = list(control_cases())
    for i, (data, values) in enumerate(parallel(_control, jobs, workers), 1):
        rows_.extend(data)
        center.append(values)
        if i % 20 == 0:
            print(i, len(jobs), flush=True)
    table(dest, "center", center)
    table(dest, "rock", [r for r in rows_ if r["case"] == "rock"])
    table(dest, "controls", [r for r in rows_ if r["case"] != "rock"])
    summary = dict(
        environment=env,
        controls=len(jobs),
        rows=len(rows_),
        workers=workers,
        hold=digest(hold_run / "freeze.json") if hold_run else None,
        source=digest(experiment / "checksums.json") if experiment else None,
        wall_s=perf_counter() - start,
    )
    write(dest / "receipt.json", summary)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir()) if p.is_file()})
    print("done", len(jobs), len(rows_))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    for key in ("candidate", "experiment", "hold-run", "hold-root"):
        parser.add_argument("--" + key, type=Path)
    study(**vars(parser.parse_args()))
