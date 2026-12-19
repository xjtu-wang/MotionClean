"""Paired A and B diagnostics without opening or changing any blind test labels."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import maximum_filter1d

from .build_views import flat_mask
from .controls import synthetic_controls
from .core import digest, interval, lines, ranges, read, stable_seed, write
from .evaluate import FAULTS, center_cost, event_metrics, inject, routing_metrics
from .inventory import environment, frozen, load_arrays, load_source, parallel
from .pipeline import verify_snapshot
from .quality_scan import MODES, Thresholds, features, quality_scan
from .scene_scan import VARIANTS, SceneConfig, classify, replay_dynamics, scene_features
from .training import Windows

SENSITIVITY = ((0.025, 0.65), (0.05, 0.5), (0.10, 0.35))


def alarms(a, level):
    # One alarm per overlapping cluster. The detailed detector records are kept separately.
    rows = [
        e
        for e in a["events"]
        if e["status"] == "corrupt" or (level == "alert" and e["status"] == "uncertain")
    ]
    out = []
    for e in rows:
        if out and e["start"] < out[-1]["end"]:
            prev = out[-1]
            if prev["score"] < e["score"]:
                prev.update(peak=e["peak"], score=e["score"])
            prev["end"] = max(prev["end"], e["end"])
        else:
            out.append(e.copy())
    return out


def _scores(m, truth, f, cal, record, group):
    w = Windows.from_seconds(m.dt)
    limits = (int(m.frames[0]), int(m.frames[-1]) + 1)
    # An exclusion removes centers F+D before it and H+D after it.
    guard = (w.future + w.derivative, w.history + w.derivative)
    for mode in MODES:
        for factor in (1.0,) if mode == "A0" else (0.7, 1.0, 1.4):
            thresholds = Thresholds(
                jump_m=0.10 * factor,
                prediction_m=0.064 * factor,
                local_step_rad=1.1 * factor,
                local_speed_rad_s=28 * factor,
                drift_m=0.065 * factor,
                catchup_m=0.024 * factor,
                catchup_rad=0.07 * factor,
            )
            tick = perf_counter()
            a = quality_scan(f, mode, thresholds, cal)
            cost = perf_counter() - tick
            for level in ("alert", "corrupt"):
                pred = alarms(a, level)
                for tol, iou in SENSITIVITY if factor == 1.0 and truth else [(0.05, 0.5)]:
                    metric = event_metrics(truth, pred, limits, m.dt, guard, tol, iou)
                    unguarded = event_metrics(truth, pred, limits, m.dt, (0, 0), tol, iou)
                    active = [
                        e
                        for e in a["events"]
                        if e.get("action") not in ("hint",)
                        and (level == "alert" or e["action"] != "review")
                    ]
                    metric.update(center_cost(truth, active, limits, guard))
                    yield dict(
                        **record,
                        method=mode,
                        factor=factor,
                        action=level,
                        tolerance_s=tol,
                        iou=iou,
                        sensor_group=group,
                        active_adaptation=a["adaptive_active"],
                        rule_seconds=cost,
                        raw_missed_s=unguarded["missed_s"],
                        raw_normal_lost_s=unguarded["normal_lost_s"],
                        alarms=len(pred),
                        **metric,
                    )


def _injections(job):
    meta, root, seed, cal, out = job
    key = meta["id"]
    motion = load_source(root, meta)
    if not motion.valid.all() or len(motion.frames) * motion.dt < 1.3:
        return key, [], [], "insufficient contiguous frames"
    n = min(len(motion.frames), int(5 / motion.dt))
    # Select a moving region once per take. All methods see the same untouched source.
    pace = np.linalg.norm(np.diff(motion.xyz[:, motion.root], axis=0), axis=1)
    start = int(np.clip(int(np.argmax(pace)) - n // 2, 0, len(motion.frames) - n))
    clean = motion.select(slice(start, start + n))
    if (
        motion.source == "synthetic"
        and motion.sha256 == "489eb7ac45dcd605f266e955f7b21f8b7c627fafedff12ad7aa02b019e97e1d1"
    ):
        # The supplied demo is already corrupted. Use its analytic clean counterpart for injection.
        clean.xyz[clean.frames == 145, :, 1] -= 0.27
        clean = replace(clean, raw=None)
    context = dict(
        id=key,
        source=meta["source"],
        family=meta["family"],
        difficulty=meta["difficulty"],
        split=meta["split"],
        dt=motion.dt,
        scope="real_base_injected" if motion.source == "hold" else "synthetic",
    )
    f = features(clean)
    sensor_group = str(f["group"])
    scores = list(_scores(clean, [], f, cal, dict(**context, fault="untouched_proxy"), sensor_group))
    keys = []
    for kind in FAULTS:
        seed_i = stable_seed((key, kind), seed)
        severity = (
            (0.55, 1.0, 1.25)[seed_i % 3] if kind in ("pulse", "step", "knee", "wrist", "drift") else 1.0
        )
        sample, keyrow = inject(clean, kind, seed_i, severity=severity)
        keys.append(
            dict(id=key, clip_start=int(clean.frames[0]), clip_end=int(clean.frames[-1]) + 1, **keyrow)
        )
        fi = features(sample)
        # Use the deployed intensity estimator on the perturbed input. Record the original stratum too.
        scores.extend(_scores(sample, [keyrow], fi, cal, dict(**context, fault=kind), sensor_group))
    return key, scores, keys, None


def summarize_quality(scores):
    groups = defaultdict(list)
    for r in scores:
        for fault in [r["fault"], "all_injected"] if r["fault"] != "untouched_proxy" else [r["fault"]]:
            for scope in ("all", r["sensor_group"]):
                groups[
                    (
                        r["split"],
                        scope,
                        fault,
                        r["method"],
                        r["factor"],
                        r["action"],
                        r["tolerance_s"],
                        r["iou"],
                    )
                ].append(r)
    for key, values in sorted(groups.items()):
        split, group, fault, method, factor, level, tol, iou = key
        total = {
            k: sum(r[k] for r in values)
            for k in (
                "event_count",
                "matches",
                "missed_s",
                "raw_missed_s",
                "normal_s",
                "normal_lost_s",
                "raw_normal_lost_s",
                "false_alarms",
                "rule_seconds",
            )
        }
        yield dict(
            split=split,
            sensor_group=group,
            fault=fault,
            method=method,
            factor=factor,
            action=level,
            tolerance_s=tol,
            iou=iou,
            takes=len({r["id"] for r in values}),
            **total,
            recall=total["matches"] / total["event_count"] if total["event_count"] else None,
            normal_loss_proxy=total["normal_lost_s"] / total["normal_s"] if total["normal_s"] else None,
            extra_alarm_proxy_h=3600 * total["false_alarms"] / total["normal_s"]
            if total["normal_s"]
            else None,
        )


def paired_quality(scores):
    baseline = {}
    cols = ("id", "fault", "action", "tolerance_s", "iou")
    for r in scores:
        if r["method"] == "A1" and r["factor"] == 1:
            baseline[tuple(r[k] for k in cols)] = r
    for r in scores:
        if r["method"] == "A1" or r["factor"] != 1 or r["tolerance_s"] != 0.05:
            continue
        ref = baseline[tuple(r[k] for k in cols)]
        yield dict(
            **{k: r[k] for k in ("id", "source", "family", "split", "fault", "method", "action")},
            delta_guarded_normal_loss_proxy_s=r["normal_lost_s"] - ref["normal_lost_s"],
            delta_leak_s=r["missed_s"] - ref["missed_s"],
            corrected_event=r["matches"] > ref["matches"],
            new_miss=r["matches"] < ref["matches"],
            delta_compute_s=r["rule_seconds"] - ref["rule_seconds"],
        )


def budget_curve(summary):
    pts = [
        r
        for r in summary
        if r["sensor_group"] == "all"
        and r["fault"] == "all_injected"
        and r["tolerance_s"] == 0.05
        and r["split"] == "development"
    ]
    for level in ("alert", "corrupt"):
        budgets = sorted(
            {
                r["normal_loss_proxy"]
                for r in pts
                if r["action"] == level and r["normal_loss_proxy"] is not None
            }
        )
        for budget in budgets:
            for method in MODES:
                ok = [
                    r
                    for r in pts
                    if r["method"] == method
                    and r["action"] == level
                    and r["normal_loss_proxy"] <= budget + 1e-12
                ]
                best = max(ok, key=lambda x: (x["recall"], -x["normal_loss_proxy"])) if ok else {}
                yield dict(
                    proxy_budget=budget,
                    action=level,
                    method=method,
                    factor=best.get("factor"),
                    recall=best.get("recall"),
                    scope="diagnostic sweep, no selected deployment budget",
                )


def _decision(pred, q):
    """Hypothetical candidate routing. Unknown asset evidence is counted independently."""
    ok = flat_mask(pred) & (q == 0)
    review = (q == 1) | pred.get("asset_review", False) | pred.get("policy_review", False)
    return np.select(
        [
            (pred["support"] == 0) | (q == 2),
            review,
            ok,
            (pred["support"] == 3) | (pred["interaction_bits"] != 0),
        ],
        ["unassessed", "review", "flat", "reject"],
        default="review",
    )


def execution_mask(f, centers, half_s):
    """Conservative cost mask for persistence, differentiation and nearby score lookups."""
    expanded = np.zeros_like(centers, dtype=bool)
    width = 2 * int(np.ceil(half_s / float(f["dt"]))) + 1
    cuts = np.r_[False, np.diff(f["span"]) != 0]
    for a, b in ranges(f["span"] >= 0, f["frame"], f["time"], float(f["dt"]), cuts):
        expanded[a:b] = maximum_filter1d(centers[a:b].astype(np.uint8), width) > 0
    return expanded


def interaction_effects(base, d, v, both, dt):
    """Quantify paired routing changes, not the correctness of a decision."""
    dc = d != base
    vc = v != base
    return dict(
        only_D_s=float((dc & ~vc).sum() * dt),
        only_V_s=float((vc & ~dc).sum() * dt),
        same_change_s=float((dc & vc & (d == v)).sum() * dt),
        conflicting_change_s=float((dc & vc & (d != v)).sum() * dt),
        joint_only_s=float(((both != base) & ~dc & ~vc).sum() * dt),
        unchanged_s=float(((both == base) & ~dc & ~vc).sum() * dt),
    )


def cost_lineage(scan):
    """Verify each parent once before using the stored costs of cached modules."""
    chain = []
    while True:
        if scan in chain:
            raise ValueError("cyclic scan lineage")
        verify_snapshot(scan)
        chain.append(scan)
        parent = read(scan / "params.json").get("parent")
        if parent is None:
            return tuple(chain)
        if not parent or Path(parent).name != parent or parent in (".", ".."):
            raise ValueError("bad cost parent")
        scan = scan.parent / parent


def module_costs(chain, uid, sha256):
    """Latest actual evaluation per module. Cache hits are not free cold runs."""
    found = {}
    sources = {}
    for scan in chain:
        case = read(scan / "records" / (uid + ".json"))
        if case.get("status") != "passed" or case["sha256"] != sha256 or case["id"] != uid:
            raise ValueError("cost parent source differs")
        times = case["scene"]["time_s"]
        for key in ("D", "centroidal", "V"):
            seconds = times[key]
            if not np.isfinite(seconds) or seconds < 0:
                raise ValueError("invalid module duration")
            # G, V and centroidal are reused together. Friction and sampling
            # may change independently, in which case D was recomputed.
            if key in found or (case["reused_geometry"] and (key != "D" or seconds == 0)):
                continue
            found[key] = seconds
            sources[key] = scan.name
        if len(found) == 3:
            return found, sources
    raise ValueError("missing measured module costs for cached run")


def _scene(job):
    m, chain, out, seed = job
    scan = chain[0]
    uid = m["id"]
    f = load_arrays(scan / "cache" / (uid + ".b.npz"))
    costs, cost_sources = module_costs(chain, uid, m["sha256"])
    cfg = SceneConfig.from_snapshot(read(scan / "params.json")["scene"])
    q = f["quality"]
    g = classify(f, cfg, "G")
    s = classify(f, cfg, "S")
    ref = _decision({**f, **g}, q)
    # G and S alone define the gate. Force errors and semantic flags are hidden until scoring.
    gate = (
        (g["support"] == 1)
        | (g["support"] != s["support"])
        | (np.abs(f["static_margin"]) < 0.035)
        | (q == 1)
    )
    gate &= g["support"] != 0
    rng = np.random.default_rng(stable_seed(uid, seed))
    groups = np.floor((f["time"] - f["time"][0]) / 2).astype(int)
    audit = (rng.random(groups[-1] + 1)[groups] < 0.10) & (~gate) & (g["support"] != 0)
    dt = m["dt"]
    results = []
    differences = []
    interactions = []
    full = _decision({**f, **classify(f, cfg, "G+D+V")}, q)
    for schedule, trigger in (
        ("all", np.ones(len(q), bool)),
        ("disputed", gate),
        ("off", np.zeros(len(q), bool)),
    ):
        # A center may need neighboring samples. Charge these even when only the center is emitted.
        d_work = execution_mask(f, trigger, max(cfg.smooth_s, 0.035) + 1 / cfg.dynamics_hz)
        v_work = execution_mask(f, trigger, 0.09 + 0.072)
        choices = {}
        for v in VARIANTS:
            tic = perf_counter()
            pred = {**f, **classify(f, cfg, v, trigger)}
            route = _decision(pred, q)
            choices[v] = route
            cost = perf_counter() - tic
            rate = trigger.mean()
            estimates = (d_work.mean() * (costs["D"] + costs["centroidal"]) if "+D" in v else 0) + (
                v_work.mean() * costs["V"] if "+V" in v else 0
            )
            # Time for cached execution is measured. Gated cost is a linear projection only.
            metric = routing_metrics([None] * len(q), route, dt)
            results.append(
                dict(
                    id=uid,
                    source=m["source"],
                    split=m["split"],
                    family=m["family"],
                    variant=v,
                    schedule=schedule,
                    trigger_fraction=float(rate),
                    unknown_candidate_s=float(
                        ((route == "flat") & ~pred["interaction_observed"]).sum() * dt
                    ),
                    asset_review_s=float(pred["asset_review"].sum() * dt),
                    policy_review_s=float(pred["policy_review"].sum() * dt),
                    replayed_s=cost,
                    projected_extra_s=float(estimates),
                    projected_sources=cost_sources,
                    D_coverage_fraction=float(d_work.mean()) if "+D" in v else 0,
                    V_coverage_fraction=float(v_work.mean()) if "+V" in v else 0,
                    audit_seconds=float(audit.sum() * dt),
                    audited_full_difference_s=float((audit & (route != full)).sum() * dt),
                    added_flat_s=float(((ref != "flat") & (route == "flat")).sum() * dt),
                    removed_flat_s=float(((ref == "flat") & (route != "flat")).sum() * dt),
                    **metric,
                )
            )
            if v == "G+D+V" and schedule == "all":
                for a, b in ranges(route != ref, f["frame"], f["time"], dt, f.get("cut_edges")):
                    start, end = interval(f["frame"], a, b)
                    differences.append(
                        dict(
                            id=uid,
                            source=m["source"],
                            split=m["split"],
                            family=m["family"],
                            start=start,
                            end=end,
                            seconds=(b - a) * dt,
                            from_G=decision_counts(ref[a:b]),
                            to_full=decision_counts(route[a:b]),
                            new_false_reject_s=None,
                            corrected_leak_s=None,
                            unresolved=True,
                            reason="unlabeled_observations",
                        )
                    )
        interactions.append(
            dict(
                id=uid,
                split=m["split"],
                source=m["source"],
                family=m["family"],
                schedule=schedule,
                source_s=len(q) * dt,
                **interaction_effects(
                    choices["G"], choices["G+D"], choices["G+V"], choices["G+D+V"], dt
                ),
            )
        )
    with (out / "gates" / (uid + ".npz")).open("xb") as stream:
        np.savez_compressed(
            stream,
            frame=f["frame"],
            disputed=gate,
            audit=audit,
            full=full,
            geometry=ref,
            static=_decision({**f, **s}, q),
            D_context=execution_mask(f, gate, max(cfg.smooth_s, 0.035) + 1 / cfg.dynamics_hz),
            V_context=execution_mask(f, gate, 0.09 + 0.072),
        )
    return results, differences, interactions


def decision_counts(arr):
    names, n = np.unique(arr, return_counts=True)
    return dict(zip(names.tolist(), n.tolist()))


def _sensitivity(item):
    meta, root, out, scan = item
    uid = meta["id"]
    m = load_source(root, meta)
    source = load_arrays(scan / "cache" / (uid + ".b.npz"))
    q = source["quality"]
    # A predeclared 4 s mid-take window, not cherry-picked according to the outcome.
    n = min(len(m.frames), round(4 / m.dt))
    j = (len(m.frames) - n) // 2
    m = m.select(slice(j, j + n))
    results = []
    for scale in (0.075, 0.135):
        for tol in (0.035, 0.065):
            cfg = SceneConfig(smooth_s=scale, tolerance=tol)
            f, e = scene_features(m, q[j : j + n], cfg, source["cut_edges"][j : j + n])
            for mu in (0.35, 0.6):
                c = replace(cfg, friction=mu)
                d = replay_dynamics(f, c, every_frame=True)
                f.update(d)
                y = classify(f, c)
                vals = f["dynamic"]
                good = np.isfinite(vals)
                results.append(
                    dict(
                        id=uid,
                        source=meta["source"],
                        family=meta["family"],
                        mu=mu,
                        smooth_s=scale,
                        contact_tolerance_m=tol,
                        frames=n,
                        evaluated=int(good.sum()),
                        p95=float(np.quantile(vals[good], 0.95)) if good.any() else None,
                        force_conflict_s=float(y["conflict"].sum() * m.dt),
                        solver_s=float(f["d_elapsed"]),
                        motion_seconds=n * m.dt,
                        force_only=True,
                    )
                )
                with (out / "sensitivity" / f"{uid}-{scale}-{tol}-{mu}.npz").open("xb") as file:
                    np.savez_compressed(
                        file,
                        frame=f["frame"],
                        dynamic=vals,
                        status=f["d_status"],
                        impact=f["impact"],
                        semantics=f["semantics"],
                        contacts=f["grounded"],
                        conflict=y["conflict"],
                    )
    return results


def experiment(run, root, tag, out, workers=1):
    out.mkdir(exist_ok=False, parents=True)
    for d in ("gates", "sensitivity", "evaluation_only"):
        (out / d).mkdir(mode=0o700)
    scan = run / "scans" / tag
    chain = cost_lineage(scan)
    inventory = frozen(run)
    seed = read(run / "protocol.json")["seed"]
    ready = {
        v["id"] for v in (read(p) for p in (scan / "records").glob("*.json")) if v["status"] == "passed"
    }
    eligible = [m for m in inventory if m["id"] in ready and m["split"] != "test"]
    groups = defaultdict(list)
    for m in eligible:
        groups[(m["split"], m["family"], m["difficulty"])].append(m)
    subset = []
    real = []
    seen = set()
    for key, group in sorted(groups.items()):
        ordered = sorted(group, key=lambda m: stable_seed(m["sha256"], seed))
        subset.extend(ordered[:2])
        if key[0] == "development" and key[1] not in seen:
            real.append(ordered[0])
            seen.add(key[1])
    write(
        out / "protocol.json",
        dict(
            **environment(),
            snapshot=digest(scan / "checksums.json"),
            cost_inputs={s.name: digest(s / "checksums.json") for s in chain},
            seed=seed,
            injection_takes=[m["id"] for m in subset],
            sensitivity_takes=[m["id"] for m in real],
            default_tolerance=[0.05, 0.5],
            sensitivity=SENSITIVITY,
            untriggered_audit_probability=0.1,
            real_prevalence=None,
            independent_labels=False,
            authority="review",
            modes=MODES,
            limitations=[
                "Untouched HOLD frames are a proxy only. Pre-existing defects may remain.",
                "No human or force labels in real routing metrics. Reject is a hypothetical flat exclusion.",
                "Gated cost extrapolates continuous full cache timings, not a measured deployment cost.",
            ],
        ),
    )
    lines(out / "analytic_controls.jsonl", synthetic_controls())
    cal = read(scan / "calibration.json")
    scores = []
    keys = []
    skipped = []
    for i, (uid, stats, key, err) in enumerate(
        parallel(_injections, [(m, root, seed, cal, out) for m in subset], workers)
    ):
        scores.extend(stats)
        keys.extend(key)
        if err:
            skipped.append(dict(id=uid, reason=err))
        if i % 10 == 0:
            print("inject", i + 1, len(subset), flush=True)
    lines(out / "evaluation_only/injections.jsonl", keys)
    lines(out / "evaluation_only/measurements.jsonl", scores)
    lines(out / "skipped.jsonl", skipped)
    agg = list(summarize_quality(scores))
    lines(out / "A_curves.jsonl", agg)
    lines(out / "A_paired.jsonl", paired_quality(scores))
    lines(out / "budget_curve.jsonl", budget_curve(agg))
    results = []
    diffs = []
    effects = []
    for data, changes, pairs in parallel(_scene, [(m, chain, out, seed) for m in eligible], workers):
        results.extend(data)
        diffs.extend(changes)
        effects.extend(pairs)
    lines(out / "B_paired.jsonl", results)
    lines(out / "B_disagreements.jsonl", diffs)
    lines(out / "B_interactions.jsonl", effects)
    sensitivities = []
    for row in parallel(_sensitivity, [(m, root, out, scan) for m in real], workers):
        sensitivities.extend(row)
    lines(out / "B_sensitivity.jsonl", sensitivities)
    report = dict(
        injections=len(keys),
        injection_takes=len(subset) - len(skipped),
        analytic_controls=9,
        real_scene_takes=sum(m["source"] == "hold" for m in eligible),
        disagreements=len(diffs),
        sensitivity_runs=len(sensitivities),
        held_out_used_for_selection=0,
    )
    write(out / "summary.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 13))
    a = p.parse_args()
    experiment(a.run, a.root, a.tag, a.out, a.workers)
