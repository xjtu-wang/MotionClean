"""Reconcile the frozen denominator, pair changes by take and keep unknown labels unknown."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .build_views import unique_seconds, validate_indexes
from .core import digest, read, rows, write
from .inventory import environment, frozen, load_arrays
from .pipeline import verify_snapshot


def csv_table(path, records):
    records = list(records)
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        if not records:
            return
        out = csv.DictWriter(f, fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)


def by(records, *keys):
    groups = defaultdict(list)
    for r in records:
        groups[tuple(r[k] for k in keys)].append(r)
    return sorted(groups.items())


def coverage(meta, views):
    for (source, split, family), takes in by(meta, "source", "split", "family"):
        known = sum(m["duration_s"] or 0 for m in takes)
        cell = [v for v in views if (v["source"], v["split"], v["family"]) == (source, split, family)]
        row = dict(
            source=source,
            split=split,
            family=family,
            recordings=len(takes),
            independent_takes=len({m["parent_take"] for m in takes}),
            original_s=known,
            unreadable=sum(m["status"] != "ready" for m in takes),
        )
        for k in (
            "minimum",
            "quality_pool",
            "b_only",
            "flat_candidate",
            "hoi_candidate",
            "terrain_candidate",
            "review",
        ):
            items = [v for v in cell if v["view"] == k]
            row[k + "_s"] = unique_seconds(items)
            if row[k + "_s"] > known + 1e-6:
                raise ValueError("duration exceeds frozen denominator")
            row[k + "_fraction"] = row[k + "_s"] / known if known else None
            if k in ("minimum", "quality_pool", "b_only", "flat_candidate"):
                row[k + "_center_s"] = unique_seconds(items, True)
        yield row


def routing(records, groups):
    for key, items in by(records, *groups):
        route = Counter()
        for item in items:
            route.update(item["durations_s"])
        seconds = sum(route.values())
        if not seconds:
            continue
        # No confirmed counterfactual labels are present in this diagnostic population.
        if any(r["R"] is not None or r["F"] is not None or r["pollution"] is not None for r in items):
            raise ValueError("use the separate human/reference evaluator for labeled data")
        yield dict(
            zip(groups, key),
            recordings=len(items),
            original_s=seconds,
            **{k + "_s": route[k] for k in ("flat", "review", "reject", "unassessed")},
            U=(route["review"] + route["unassessed"]) / seconds,
            flat_fraction=route["flat"] / seconds,
            R=None,
            F=None,
            pollution=None,
            missing_labels_s=sum(r["missing_labels_s"] for r in items),
            **{
                k: sum(r[k] for r in items)
                for k in (
                    "audit_seconds",
                    "audited_full_difference_s",
                    "added_flat_s",
                    "removed_flat_s",
                    "projected_extra_s",
                    "replayed_s",
                )
            },
        )


def paired_a(records):
    for key, items in by(records, "source", "split", "family", "method", "action"):
        changes = [r for r in items if r["fault"] != "untouched_proxy"]
        controls = [r for r in items if r["fault"] == "untouched_proxy"]
        yield dict(
            zip(("source", "split", "family", "method", "action"), key),
            takes=len({r["id"] for r in changes}),
            injections=len(changes),
            recovered_vs_A1=sum(r["corrected_event"] for r in changes),
            lost_vs_A1=sum(r["new_miss"] for r in changes),
            delta_missed_s=sum(r["delta_leak_s"] for r in changes),
            delta_normal_guard_proxy_s=sum(r["delta_guarded_normal_loss_proxy_s"] for r in changes),
            delta_untouched_guard_proxy_s=sum(r["delta_guarded_normal_loss_proxy_s"] for r in controls),
            delta_compute_s=sum(r["delta_compute_s"] for r in items),
            real_false_rejection_s=None,
            real_corrected_leak_s=None,
        )


def bootstrap(records, seed, n=2000):
    """Resample entire take clusters, preserving paired fault vectors. No blind data."""
    focus = [r for r in records if r["fault"] != "untouched_proxy"]
    for (split, action, method), items in by(focus, "split", "action", "method"):
        grouped = by(items, "id")
        delta = np.asarray(
            [
                [
                    sum(r["corrected_event"] - r["new_miss"] for r in group),
                    len(group),
                    sum(r["delta_guarded_normal_loss_proxy_s"] for r in group),
                    sum(r["delta_leak_s"] for r in group),
                ]
                for _, group in grouped
            ]
        )
        point = delta.sum(0)
        lower = upper = None
        if len(grouped) > 1:
            rng = np.random.default_rng(seed)
            sample = delta[rng.integers(len(grouped), size=(n, len(grouped)))].sum(1)
            lower, upper = np.quantile(sample[:, 0] / sample[:, 1], [0.025, 0.975])
        yield dict(
            split=split,
            action=action,
            method=method,
            take_clusters=len(grouped),
            injected=int(point[1]),
            paired_recall_delta_vs_A1=point[0] / point[1],
            take_ci_low=lower,
            take_ci_high=upper,
            paired_guard_proxy_s=point[2],
            paired_missed_s=point[3],
            replicates=n if lower is not None else 0,
        )


def compare_scans(meta, base, scan):
    for m in meta:
        if m["split"] == "test" or m["status"] != "ready":
            continue
        uid = m["id"]
        records = [read(root / "records" / (uid + ".json")) for root in (base, scan)]
        if not all(r["status"] == "passed" for r in records):
            continue
        old, new = [load_arrays(root / "cache" / (uid + ".b.npz")) for root in (base, scan)]
        if not np.array_equal(old["frame"], new["frame"]):
            raise ValueError("cannot pair different source times")
        dt = m["dt"]
        before, after = (a["support"] == 2 for a in [old, new])

        def flat(r):
            return unique_seconds([v for v in r["views"] if v["view"] == "flat_candidate"])

        yield dict(
            id=uid,
            source=m["source"],
            split=m["split"],
            family=m["family"],
            take=m["take"],
            seconds=m["duration_s"],
            A_changed_s=float(np.sum(old["quality"] != new["quality"]) * dt),
            terrain_changed_s=float(np.sum(old["terrain"] != new["terrain"]) * dt),
            interaction_changed_s=float(np.sum(old["interaction_bits"] != new["interaction_bits"]) * dt),
            gained_compatible_s=float(np.sum(~before & after) * dt),
            lost_compatible_s=float(np.sum(before & ~after) * dt),
            flat_before_s=flat(records[0]),
            flat_after_s=flat(records[1]),
            before_planes=sum(len(r.get("levels", [])) for r in records[0]["scene"]["fits"]),
            after_planes=sum(len(r.get("levels", [])) for r in records[1]["scene"]["fits"]),
            new_false_reject_s=None,
            corrected_leak_s=None,
            evidence="paired_original_trajectory_no_independent_labels",
        )


def reconcile(meta, scan):
    """Check complete, gap-free A/B partitions, cache identity and label conservation."""
    ready = {m["id"]: m for m in meta if m["status"] == "ready"}
    for module in ("quality", "scene"):
        covered = set()
        for (uid,), spans in by(rows(scan / (module + "_intervals.jsonl")), "id"):
            if uid not in ready:
                continue
            lo, hi = ready[uid]["frame_range"]
            for r in spans:
                if r["start"] != lo or r["end"] <= lo or r["sha256"] != ready[uid]["sha256"]:
                    raise ValueError("incorrect interval partition " + uid)
                lo = r["end"]
            if lo != hi:
                raise ValueError("incomplete take " + uid)
            covered.add(uid)
        if covered != set(ready):
            raise ValueError("missing interval for readable source")
    for uid, m in ready.items():
        if digest(scan.parents[1] / "cache" / (uid + ".a.npz")) != m["cache_sha256"]:
            raise ValueError("feature cache mismatch " + uid)
    return len(ready)


def capacity(scan, run, summary):
    seconds = summary["source_seconds_known"]
    inventory = read(run / "inventory_cost.json")
    measures = dict(**inventory["worker_seconds"], **summary["module_s"])
    note = dict(
        inventory_wall_s=inventory["wall_s"],
        scan_wall_s=summary["wall_s"],
        source_hours=seconds / 3600,
        summed_worker_s=measures,
        worker_s_per_source_h={k: v * 3600 / seconds if seconds else None for k, v in measures.items()},
        representative_wall_s_per_source_h=(inventory["wall_s"] + summary["wall_s"]) * 3600 / seconds
        if seconds
        else None,
        source_cache_bytes=sum(p.stat().st_size for p in (run / "cache").glob("*.npz")),
        scan_cache_bytes=sum(p.stat().st_size for p in (scan / "cache").glob("*.npz")),
        timing_notes="task includes other scan components, wall includes parallelism. No throughput extrapolation to GPUs.",
    )
    return note


def make_report(run, tag, experiments, plans, out, previous=None):
    source = read(run / "protocol.json")
    scan = run / "scans" / tag
    verify_snapshot(scan)
    meta = frozen(run)
    n = reconcile(meta, scan)
    views = list(rows(scan / "views.jsonl"))
    validate_indexes(views, meta)
    if read(experiments / "protocol.json")["snapshot"] != digest(scan / "checksums.json"):
        raise ValueError("different ablation snapshot")
    if read(plans / "preflight.json")["view_hash"] != digest(scan / "views.jsonl"):
        raise ValueError("different policy denominator")
    summary = read(scan / "summary.json")
    out.mkdir(exist_ok=False, parents=True)
    csv_table(out / "retention.csv", coverage(meta, views))
    paired = list(rows(experiments / "A_paired.jsonl"))
    curves = list(rows(experiments / "A_curves.jsonl"))
    scene = list(rows(experiments / "B_paired.jsonl"))
    if any(r["split"] == "test" for r in paired + curves + scene):
        raise ValueError("held-out selection data")
    csv_table(out / "A_by_family.csv", paired_a(paired))
    csv_table(out / "A_paired_ci.csv", bootstrap(paired, source["seed"]))
    csv_table(
        out / "A_fixed.csv",
        (
            r
            for r in curves
            if r["sensor_group"] == "all" and r["factor"] == 1 and r["tolerance_s"] == 0.05
        ),
    )
    csv_table(out / "A_budget.csv", rows(experiments / "budget_curve.jsonl"))
    csv_table(out / "B_variants.csv", routing(scene, ("source", "split", "variant", "schedule")))
    csv_table(
        out / "B_by_family.csv", routing(scene, ("source", "split", "family", "variant", "schedule"))
    )
    synergy = []
    for (split, schedule), items in by(rows(experiments / "B_interactions.jsonl"), "split", "schedule"):
        synergy.append(
            dict(
                split=split,
                schedule=schedule,
                **{k: sum(r[k] for r in items) for k in items[0] if k.endswith("_s")},
            )
        )
    csv_table(out / "B_overlap.csv", synergy)
    drift = {}
    if previous:
        base = run / "scans" / previous
        verify_snapshot(base)
        diff = list(compare_scans(meta, base, scan))
        csv_table(out / "versions.csv", diff)
        drift = (
            {k: sum(r[k] for r in diff) for k in diff[0] if k.endswith("_s") and diff[0][k] is not None}
            if diff
            else {}
        )
        drift["paired_non_test_takes"] = len(diff)
        drift["changed_takes"] = sum(
            r["terrain_changed_s"] > 0 or r["gained_compatible_s"] > 0 or r["lost_compatible_s"] > 0
            for r in diff
        )
    pipeline = capacity(scan, run, summary)
    write(out / "costs.json", pipeline)
    jobs = list(rows(plans / "matrix.jsonl"))
    csv_table(
        out / "downstream.csv",
        (
            {k: r[k] for k in ("budget", "arm", "seed", "clips", "takes", "sample_center_s", "status")}
            | r["metrics"]
            for r in jobs
        ),
    )
    write(
        out / "authority.json",
        dict(
            source=source["source"],
            tag=tag,
            previous=previous,
            modules=dict(
                A0="record",
                A1="review",
                A2="record",
                A3="record",
                A4="record",
                A4sim="record",
                S="record",
                G="review",
                D="review",
                V="review",
                robot_eval="record",
                policy="record",
            ),
            budget=source["budgets"],
            promoted=False,
            missing=[
                "independent quality and support labels",
                "individual inertia and external loads",
                "confirmed robot and policy evaluation",
                "pre-agreed utility and coverage margins",
            ],
            fallback=[
                "preserve the A-passing timeline on B failure",
                "mark unsupported inference as unknown",
                "do not infer ground from wrist or foot height alone",
                "no change to the default training set",
            ],
            rollback_triggers=[
                "source identity or frame coverage failure",
                "leak across recording partitions",
                "increased confirmed leakage, false exclusion or review cost beyond agreed limits",
                "loss of long-tail coverage or paired downstream regression",
            ],
            restore="verify the previous snapshot and use its manifest path explicitly; never rewrite a snapshot",
        ),
    )
    result = dict(
        environment=environment(),
        source=source["source"],
        source_commit=source["source_commit"],
        tag=tag,
        previous=previous,
        source_takes=len(meta),
        checked_takes=n,
        scans=summary["status"],
        errors=summary["error_records"],
        seconds=summary["source_seconds_known"],
        quality_s=summary["quality_s"],
        views=summary["views"],
        diagnostics=read(experiments / "summary.json"),
        changes=drift,
        plan_count=len(jobs),
        sample_rates={
            str(k): v
            for k, v in Counter(
                round(m["nominal_fps"], 4) for m in meta if m["status"] == "ready"
            ).items()
        },
        partitions=Counter(m["split"] for m in meta),
        prediction_hash=digest(scan / "checksums.json"),
        config_hash=digest(scan / "params.json"),
        inventory_hash=digest(run / "freeze.json"),
        training_launched=False,
    )
    write(out / "summary.json", result)
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    print("coverage", n, len(meta), "plans", len(jobs), "version changes", drift, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("tag")
    for arg in ("experiments", "plans", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--previous")
    make_report(**vars(p.parse_args()))
