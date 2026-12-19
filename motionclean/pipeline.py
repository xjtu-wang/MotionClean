"""Versioned execution. Each scan creates a new immutable candidate snapshot."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .build_views import build_views, unique_seconds, validate_indexes
from .core import digest, edge_mask, lines, read, write
from .inventory import environment, frozen, load_arrays, load_source, parallel
from .quality_scan import MODES, Thresholds, calibration_row, fit_calibration, quality_scan
from .rawclean import raw_scan
from .scene_scan import (
    B_ABLATIONS,
    B_VARIANTS,
    SceneConfig,
    classify,
    replay_dynamics,
    scene_intervals,
    scene_scan,
)

A_MODES = MODES + ("rawclean", "raw_adaptive", "fusion")


def _save(path, values):
    with path.open("xb") as f:
        np.savez_compressed(f, **values)


def _scan_one(item):
    root, run, out, meta, mode, levels, config, cal, base, variant = item
    uid = meta["id"]
    path = out / "records" / (uid + ".json")
    t0 = perf_counter()
    a = None
    try:
        if meta["status"] != "ready":
            raise ValueError(meta["reason"])
        a_path = run / "cache" / (uid + ".a.npz")
        if digest(a_path) != meta["cache_sha256"]:
            raise ValueError("frozen A cache changed")
        af = load_arrays(a_path)
        motion = None
        if mode in MODES:
            a = quality_scan(af, mode, levels, cal)
        else:
            motion = load_source(root, meta)
            if (
                not np.array_equal(motion.frames, af["frame"])
                or not np.array_equal(motion.time, af["time"])
                or not np.array_equal(motion.valid, af["valid"])
            ):
                raise ValueError("cached source differs from decoded human observations")
            a, diagnostics = raw_scan(motion, mode, cal, thresholds=levels)
            _save(out / "cache" / (uid + ".raw.npz"), diagnostics)
        mask = a.pop("mask")
        cuts = edge_mask(af["frame"], a["cut_edges"])
        ta = perf_counter() - t0
        # An A change that adds/removes a corrupt cut invalidates derivative windows.
        previous = None if base is None else read(base / "records" / path.name)
        reuse = False
        if previous and previous["status"] == "passed":
            old_cfg = read(base / "params.json")["scene"]
            prev = load_arrays(base / "cache" / (uid + ".b.npz"))
            reuse = bool(
                np.array_equal(prev["quality"] == 2, mask == 2)
                and "cut_edges" in prev
                and np.array_equal(prev["cut_edges"], cuts)
                and read(base / "params.json").get("geometry_version") == GEOMETRY_VERSION
                and all(
                    old_cfg.get(k) == asdict(config)[k]
                    for k in (
                        "speed_limit",
                        "min_contact_s",
                        "tolerance",
                        "smooth_s",
                        "transition_s",
                        "bridge_s",
                        "min_sole_up",
                        "terrain_mode",
                    )
                )
            )
        if reuse:
            previous_config = SceneConfig.from_snapshot(old_cfg)
            reschedule = (config.guard_empty and "d_empty_extra" not in prev) or any(
                getattr(previous_config, key) != getattr(config, key)
                for key in ("friction", "dynamics_hz", "verify_empty")
            )
            bf = prev
            bf["quality"] = mask
            evidence = previous["scene"]
            if reschedule:
                bf.update(replay_dynamics(bf, config))
            else:
                bf["d_elapsed"] = np.array(0.0)
            bf.update(classify(bf, config, variant))
            evidence["scene_intervals"] = scene_intervals(bf, evidence["assets"])
            evidence["time_s"] = dict(G=0.0, V=0.0, HOI_v4=0.0, centroidal=0.0, D=float(bf["d_elapsed"]))
        else:
            if motion is None:
                motion = load_source(root, meta)
            bf, evidence = scene_scan(motion, mask, config, False, cuts)
            if variant != "G+D+V":
                bf.update(classify(bf, config, variant))
                evidence["scene_intervals"] = scene_intervals(bf, evidence["assets"])
        bf["valid"] = af["valid"]
        b_only = None
        b_errors = []
        if (mask == 2).any() or cuts.any():
            # B-only deliberately does not receive the A mask. Failures stay in the denominator.
            try:
                if reuse:
                    b_only = load_arrays(base / "cache" / (uid + ".b_only.npz"))
                    if reschedule:
                        b_only.update(replay_dynamics(b_only, config))
                else:
                    b_only, _ = scene_scan(motion, np.zeros_like(mask), config)
                b_only.update(classify(b_only, config, variant))
                if not af["valid"].all():
                    b_errors.append("malformed_input")
                _save(out / "cache" / (uid + ".b_only.npz"), b_only)
            except (ValueError, OSError, RuntimeError, FloatingPointError) as exc:
                b_errors.append(str(exc))
                b_only = {**bf, "support": np.zeros_like(bf["support"])}
        views = build_views(meta, bf, b_only=b_only)
        _save(out / "cache" / (uid + ".b.npz"), bf)
        elapsed = perf_counter() - t0
        result = dict(
            id=uid,
            status="passed",
            sha256=meta["sha256"],
            quality=a,
            scene=evidence,
            views=views,
            reused_geometry=reuse,
            elapsed_s=elapsed,
            a_time_s=ta,
            b_only_errors=b_errors,
            mask_counts=np.bincount(mask, minlength=3),
            support_counts=np.bincount(bf["support"], minlength=4),
        )
    except (ValueError, OSError, IndexError, RuntimeError, AssertionError, FloatingPointError) as exc:
        result = dict(
            id=uid,
            sha256=meta["sha256"],
            status="failed" if meta["status"] != "missing_data" else "missing_data",
            reason=f"{type(exc).__name__}: {exc}",
            views=[],
            b_only_errors=[str(exc)],
            scene={
                "scene_intervals": [
                    dict(
                        start=0,
                        end=meta.get("frame_range", [None, None])[-1],
                        flat_support="unassessed",
                        terrain="unknown",
                        interaction=["unknown"],
                        reason="read_or_scan_error",
                    )
                ]
            },
        )
        if a is not None:
            # Scene failures must never overwrite already computed A intervals.
            zeros = np.zeros_like(mask)
            fallback = {
                **af,
                "quality": mask,
                "cut_edges": cuts,
                "support": zeros,
                "terrain": zeros,
                "interaction_bits": zeros,
                "plane": np.full(len(mask), np.nan),
                "conflict": zeros.astype(bool),
            }
            result.update(
                quality=a,
                mask_counts=np.bincount(mask, minlength=3),
                support_counts=[len(mask), 0, 0, 0],
                views=build_views(meta, fallback),
                elapsed_s=perf_counter() - t0,
                a_time_s=ta,
            )
            result["scene"]["time_s"] = {}
    write(path, result)
    return uid, result["status"], result.get("reason", "")


GEOMETRY_VERSION = 4


def scan(
    root,
    run,
    tag,
    workers=1,
    mode="A1",
    config=SceneConfig(),
    levels=Thresholds(),
    previous=None,
    variant="G+D+V",
):
    if variant not in B_VARIANTS + B_ABLATIONS:
        raise ValueError("unknown scene variant")
    if variant.startswith("HOI_"):
        raise ValueError(
            "HOI document vetoes are only available in the benchmark, not physical support predictions"
        )
    if mode not in A_MODES or not tag or Path(tag).name != tag or tag in {".", ".."}:
        raise ValueError("invalid mode or snapshot")
    run = Path(run)
    records = frozen(run)
    start = perf_counter()
    out = run / "scans" / tag
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("records", "cache"):
        (out / sub).mkdir()
    base = run / "scans" / previous if previous else None
    if base is not None:
        if Path(previous).name != previous or base == out:
            raise ValueError("bad base")
        verify_snapshot(base)
        calibration = read(base / "calibration.json")
    else:
        calibration = fit_calibration(
            calibration_row(
                m["split"], m["parent_take"], load_arrays(run / "cache" / (m["id"] + ".a.npz"))
            )
            for m in records
            if m["split"] == "calibration" and m["status"] == "ready"
        )
    write(out / "calibration.json", calibration)
    write(
        out / "params.json",
        dict(
            **environment(),
            mode=mode,
            geometry_version=GEOMETRY_VERSION,
            index_version=2,
            variant=variant,
            thresholds=asdict(levels),
            scene=asdict(config),
            parent=previous,
            source_freeze=digest(run / "freeze.json"),
            authority="review",
            workers=workers,
            schedule="all frames for geometry and semantics, sampled force checks plus landing events",
        ),
    )
    tasks = [
        (Path(root), run, out, m, mode, levels, config, calibration, base, variant) for m in records
    ]
    for i, (uid, status, reason) in enumerate(parallel(_scan_one, tasks, workers)):
        if i % 10 == 0 or status != "passed":
            print(i + 1, len(tasks), uid, status, reason, flush=True)
    outputs = []
    quality = []
    scene = []
    events = []
    hints = []
    boundaries = []
    views = []
    errors = []
    elapsed = Counter()
    by_view = defaultdict(list)
    for m in records:
        uid = m["id"]
        r = read(out / "records" / (uid + ".json"))
        ref = {
            k: m[k]
            for k in ("id", "source", "take", "parent_take", "sha256", "split", "family", "difficulty")
        }
        outputs.append(
            dict(
                ref,
                status=r["status"],
                elapsed_s=r.get("elapsed_s"),
                quality_frames=r.get("mask_counts"),
                support_frames=r.get("support_counts"),
                reused_geometry=r.get("reused_geometry"),
            )
        )
        scene.extend({**ref, **x} for x in r["scene"]["scene_intervals"])
        if r["status"] != "passed":
            errors.append(
                dict(
                    ref,
                    module="scene_or_export" if "quality" in r else "ingest_or_quality",
                    reason=r["reason"],
                    status=r["status"],
                )
            )
        if "quality" not in r:
            quality.append(
                dict(
                    ref,
                    status="corrupt" if m["status"] == "failed" else "uncertain",
                    start=0,
                    end=m.get("frame_range", [None, None])[-1],
                    reasons=["unreadable_or_failed"],
                    parts=["unknown"],
                    evidence=[],
                )
            )
            continue
        quality.extend({**ref, **x} for x in r["quality"]["quality_intervals"])
        events.extend({**ref, **x} for x in r["quality"]["events"])
        hints.extend({**ref, **x} for x in r["quality"]["hints"])
        boundaries.append(
            {**ref, **{k: r["quality"][k] for k in ("invalid_frames", "cut_edges", "review_intervals")}}
        )
        for err in r["b_only_errors"]:
            errors.append(dict(ref, module="B_only", reason=err, status="failed"))
        elapsed.update(r["scene"]["time_s"])
        elapsed.update(A=r["a_time_s"], task=r["elapsed_s"])
        for v in r["views"]:
            views.append(v)
            by_view[v["view"]].append(v)
    validate_indexes(views, records)
    for key, data in (
        ("quality_intervals", quality),
        ("scene_intervals", scene),
        ("quality_events", events),
        ("quality_hints", hints),
        ("quality_boundaries", boundaries),
        ("views", views),
        ("errors", errors),
        ("results", outputs),
    ):
        lines(out / (key + ".jsonl"), data)
    seconds = sum(m["duration_s"] or 0 for m in records)
    report = dict(
        source_takes=len(records),
        source_seconds_known=seconds,
        unknown_duration=sum(m["duration_s"] is None for m in records),
        status=Counter(o["status"] for o in outputs),
        error_records=len(errors),
        diagnostic_hints=Counter(h["reason"] for h in hints),
        quality_s={
            k: sum(
                (r["end"] - r["start"]) * m["dt"]
                for m in records
                if "dt" in m
                for r in quality
                if r["id"] == m["id"] and r["status"] == k and r["end"] is not None
            )
            for k in ("pass", "uncertain", "corrupt")
        },
        views={
            k: dict(
                takes=len({r["parent_take"] for r in v}),
                intervals=len(v),
                seconds=unique_seconds(v),
                single_frame_intervals=sum(r["end"] - r["start"] == 1 for r in v),
            )
            for k, v in by_view.items()
        },
        module_s=elapsed,
        wall_s=perf_counter() - start,
        approved_training_seconds=0,
        authority="review",
    )
    write(out / "summary.json", report)
    write(
        out / "checksums.json",
        {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )
    print("scan", report["status"], report["quality_s"], report["wall_s"], flush=True)
    return report


def verify_snapshot(out):
    for name, sha in read(out / "checksums.json").items():
        if digest(out / name) != sha:
            raise ValueError("snapshot changed " + name)
    if digest(out.parents[1] / "freeze.json") != read(out / "params.json")["source_freeze"]:
        raise ValueError("inventory mismatch")
    return True
