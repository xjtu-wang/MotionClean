"""Generate aggregate-only tables from the paired evaluation ledgers.

Run on the evaluation host. Individual files, identities, ballots, case IDs,
world coordinates and per-record data are deliberately outside this interface.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .core import digest, read, rows, write
from .inventory import environment, frozen
from .pipeline import verify_snapshot
from .score_a import verify

SPLITS = ("development", "calibration")
PRIMARY = ("A0", "A1", "A2", "A3", "A4", "A4sim", "rawclean", "raw_adaptive", "fusion")
STUDIES = (
    "a-v3",
    "b-v1",
    "a-controls",
    "coverage-v1",
    "contact-v1",
    "wrench-v1",
    "risk-v1",
    "contact-review-v1",
    "tempo-v1",
    "interp-v4",
    "assets-v1",
    "matching-v1",
    "gaps-v1",
    "fast-v1",
)
TAGS = ("baseline", "v3", "pairedA1", "fusion", "fusion035", "fusion_cold")
REPLAY_FILES = (
    "quality_intervals.jsonl",
    "quality_events.jsonl",
    "quality_hints.jsonl",
    "quality_boundaries.jsonl",
    "scene_intervals.jsonl",
    "views.jsonl",
)


def fields(r, keys):
    return {k: r[k] for k in keys.split()}


def triplets(r, keys):
    return {
        k + suffix: v for k in keys.split() for suffix, v in zip(("", "_lo", "_hi"), r[k], strict=True)
    }


def subset(p, partitions=("all",)):
    for r in rows(p):
        if r["split"] not in SPLITS:
            raise ValueError("held out row in development results")
        if r["stratum"] in partitions:
            yield r


def _rounded(v):
    if v is None:
        return None
    if isinstance(v, (int, np.integer, bool)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            raise ValueError("nonfinite evidence")
        return round(float(v), 7)
    if (
        isinstance(v, str)
        and not any(c in v for c in ("\n", "\r", "/", "\\", "@", ":", "?"))
        and not v.startswith(("=", "+", "-"))
    ):
        return v
    raise ValueError("unsafe or non-scalar table cell")


def table(out, name, entries):
    items = list(entries)
    if not items:
        raise ValueError("empty table " + name)
    keys = list(items[0])
    with (out / (name + ".csv")).open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        for r in items:
            if set(r) != set(keys):
                raise ValueError("nonuniform table " + name)
            writer.writerow({k: _rounded(v) for k, v in r.items()})
    return len(items)


def _quality(c):
    a = c / "a-v3-report"
    yield (
        "quality",
        (
            fields(
                r,
                "split method takes source_s direct_s review_s short_s after_1s_s alerts alerts_proxy_h cuts segment_guard_s cut_or_level_guard_s long_no_center_s base_center_s center_s lost_center_s center_loss_proxy review_rate",
            )
            for r in subset(a / "original.jsonl")
        ),
    )
    # Losses refer to unique source centers, no repeated-window summation.
    by_fault = []
    by_group = []
    for r in subset(a / "metrics.jsonl", ("all", "family", "difficulty", "rate")):
        data = fields(
            r,
            "split method fault takes event_count matches prior_hit new_hit strict exact same_part same_cause same_action raw_missed_s raw_normal_loss_s guarded_leak_s required_blocked_s unsafe_centers_s excess_lost_centers_s review_cost_centers_s",
        )
        if r["stratum"] == "all":
            by_fault.append(data)
        elif r["fault"] in ("all_injected", "hidden") and r["method"] in ("A1", "rawclean", "fusion"):
            by_group.append(dict(**fields(r, "stratum group"), **data))
    yield "faults", by_fault
    yield "fault_groups", by_group
    yield (
        "quality_subgroups",
        (
            dict(
                **fields(r, "split stratum group method reference fault takes gains losses"),
                **triplets(
                    r,
                    "new_hit strict unsafe_centers_s excess_lost_centers_s original_center_s original_review_s",
                ),
            )
            for r in subset(a / "paired.jsonl", ("source", "family", "difficulty", "rate"))
            if r["fault"] == "all_injected" and r["method"] in PRIMARY
        ),
    )
    yield (
        "quality_paired",
        (
            dict(
                **fields(r, "split method reference fault takes gains losses"),
                **triplets(r, "new_hit strict unsafe_centers_s excess_lost_centers_s"),
            )
            for r in subset(a / "paired.jsonl")
            if r["fault"] == "all_injected"
            or (
                r["method"] in ("rawclean", "raw_adaptive", "fusion")
                and r["fault"]
                in (
                    "hidden",
                    "explicit",
                    "artifacts",
                    "small",
                    "jitter",
                    "drift",
                    "local_freeze",
                    "hidden1",
                )
            )
        ),
    )
    yield (
        "proxy_budget",
        (
            dict(
                **fields(r, "split center_loss_cap review_cap family method eligible"),
                **{
                    k: (r["results"] or {}).get(k)
                    for k in ("center_loss_proxy", "review_rate", "new_recall", "unsafe_centers_s")
                },
            )
            for r in subset(a / "budget.jsonl")
        ),
    )
    controls = defaultdict(list)
    for r in rows(c / "a-controls/clean.jsonl"):
        controls[r["method"]].append(r)
    yield (
        "record_controls",
        (
            dict(
                method=k,
                cases=len(v),
                affected=sum(z["center_s"] < z["base_center_s"] - 1e-8 for z in v),
                **{
                    w: sum(z[w] for z in v)
                    for w in ("base_center_s", "center_s", "direct_s", "review_s", "short_s", "cuts")
                },
            )
            for k, v in controls.items()
        ),
    )
    yield (
        "tempo",
        (
            fields(
                r,
                "split group study observed_hz sigma_deg skip arm takes draws sites hit prior added added_per_site added_per_take delta_vs_vote ci_low ci_high uncut_proxy_lost_center_s",
            )
            for r in subset(c / "tempo-v1/strata.jsonl", ("rate",))
        ),
    )
    yield (
        "interpolation",
        (
            fields(
                r,
                "split method arm sigma count takes positive events exact prior added unsafe_takes at_least_cm unsafe_at_least_cm peak_median_m peak_p95_m base_centers_s required_blocked_s unsafe_centers_s excess_lost_centers_s",
            )
            for r in subset(c / "interp-v4/strata.jsonl")
        ),
    )
    controls = defaultdict(list)
    for r in rows(c / "interp-v4/controls.jsonl"):
        controls[r["arm"]].append(r)
    yield (
        "interpolation_controls",
        (
            dict(
                arm=k,
                cases=len(v),
                positive=sum(z["positive"] for z in v),
                sinusoid_positive=sum(z["positive"] and z["case"] == "sinusoid" for z in v),
                center_loss_s=sum(z["dt"] * z["excess_lost_centers"] for z in v),
            )
            for k, v in controls.items()
        ),
    )


def _scene(c):
    b = c / "b-v1-report"

    def arm(r):
        return dict(
            **fields(
                r,
                "split variant takes eligible_a_s detector_pass_s detector_veto_s interaction_s unknown_s unknown_in_flat_s observed_negative_s risk_review_s policy_review_s v4_review_s conflict_s R F U pollution missing_labels_s",
            ),
            **fields(
                r["common"],
                "source_s base_center_s kept_s center_s short_s segment_guard_s cut_or_level_guard_s",
            ),
            **{k + "_s": v for k, v in fields(r["routes_s"], "unassessed reject review").items()},
        )

    yield "scene", (arm(r) for r in subset(b / "arms.jsonl"))
    yield (
        "scene_subgroups",
        (
            dict(
                **fields(r, "split stratum group method reference takes more_centers fewer_centers"),
                **triplets(
                    r,
                    "flat_s center_s review_s rejected_s unassessed_s unknown_in_flat_s asset_review_s",
                ),
            )
            for r in subset(b / "paired.jsonl", ("source", "family", "difficulty", "rate", "assets"))
            if r["method"] in ("fusion", "G+v4", "HOI_v4", "G+D+V", "G+D", "G+V")
        ),
    )
    yield (
        "scene_paired",
        (
            dict(
                **fields(r, "split method reference takes more_centers fewer_centers"),
                **triplets(r, "flat_s center_s review_s rejected_s unassessed_s"),
            )
            for r in subset(b / "paired.jsonl")
        ),
    )
    yield (
        "scene_groups",
        (
            dict(
                **fields(r, "split stratum group variant takes U missing_labels_s"),
                **fields(r["common"], "source_s kept_s center_s"),
            )
            for r in subset(b / "arms.jsonl", ("family", "difficulty", "rate", "assets"))
            if r["variant"] in ("HOI_v4", "G", "G+D+V", "fusion")
        ),
    )
    yield (
        "scene_controls",
        (
            fields(
                r,
                "case fps variant samples compatible interacting push pull carry asset_review policy_review conflict v4_seat v4_step v4_jump v4_platform terrain terrain_transition flat_s centers center_s",
            )
            for r in rows(c / "b-v1/controls.jsonl")
        ),
    )
    legacy = list(subset(b / "legacy.jsonl"))
    yield (
        "legacy",
        (
            fields(
                r,
                "split takes input_s observed_assets direct_s review_s cuts short_a_s after_a_s after_a_center_s semantic_s kinematic_s short_b_s after_b_s after_b_center_s joint_center_s",
            )
            for r in legacy
        ),
    )
    yield (
        "changes",
        (
            dict(
                split=r["split"],
                pair=k,
                **fields(v, "old_s new_s agree_keep_s agree_out_s gained_s lost_s"),
            )
            for r in legacy
            for k, v in r["pairs"].items()
        ),
    )
    yield (
        "context",
        (
            dict(
                split=r["split"],
                view=key,
                event=name,
                **fields(h, "total whole available context insufficient_context"),
            )
            for r in legacy
            for key, series in r["context"].items()
            for name, h in series.items()
        ),
    )
    asset = list(subset(c / "assets-v1/strata.jsonl"))
    yield (
        "assets",
        (
            fields(
                r,
                "split observation takes arm takes_with_stance takes_with_constructed_box original_s reference_s eligible_s review_s kept_s lost_original_s added_s tracked_exposure_s lost_remote_s uncovered_remote_s stance_s added_stance_s constructed_box_s gained_n gained_unknown_n gained_center_in_original_core gained_window_touches_original_core max_overlap_frames",
            )
            for r in asset
            if "arm" in r
        ),
    )
    yield (
        "review_budget",
        (
            dict(
                **fields(
                    r,
                    "split takes fraction centers review zero_priority reference eligible_s review_s reference_s protected_s random_expected_s center_expected_s window_expected_s",
                ),
                **{
                    f"vs_{k}_{m}": r[f"paired_vs_{k}_s"][m]
                    for k in ("random", "center")
                    for m in ("delta", "lo", "hi")
                },
            )
            for r in asset
            if "fraction" in r
        ),
    )
    risk = list(subset(c / "risk-v1/strata.jsonl"))
    yield (
        "risk",
        (
            dict(
                **fields(
                    r,
                    "split condition observed_takes reference_s native_center_s raw_pass_s A1_pass_s G_flat_s G_D_flat_s joint_flat_s G_window_s G_D_window_s joint_window_s",
                ),
                **{
                    k + "_center_s": r["center_s"][k]
                    for k in ("raw", "quality", "legacy", "G", "G+D", "G+D+V", "fusion", "joint")
                },
            )
            for r in risk
            if r["condition"] != "raw_policies"
        ),
    )
    yield (
        "slip",
        (
            dict(
                **fields(r, "split takes slips opposite_most_of_event"),
                arm=k,
                **fields(d, "centers_s review_s"),
            )
            for r in risk
            if r["condition"] == "raw_policies"
            for k, d in r["policies"].items()
        ),
    )
    yield (
        "contact_review",
        (
            fields(
                r,
                "split variant arm takes seconds retained_s centers_s added_center_s removed_center_s conflict_s no_contact_conflict_s fast_centers_s fast_window_s fast_new_window_s low_review_window_s flight_new_window_s no_contact_new_window_s impulse_unknown_new_window_s hover_like_new_window_s",
            )
            for r in subset(c / "contact-review-v1/strata.jsonl")
        ),
    )
    yield (
        "yaw",
        (
            dict(
                **fields(r, "amplitude_g expected headings misses_interval"),
                **{
                    f"{k}_{m}": r[k][m]
                    for k in ("circular", "pyramid")
                    for m in ("mismatches", "unresolved")
                },
                max_error_1e15=r["max_circular_error"] * 1e15,
            )
            for r in read(c / "wrench-v1/summary.json")["rotation"]
        ),
    )
    yield (
        "scripted_contact",
        (
            dict(
                setting=k,
                **fields(t, "frames observed contact_errors"),
                mode=mode,
                **fields(t[mode], "paired_n unpaired_n known_vs_analytic"),
                **fields(t[mode]["conflict"], "added lost"),
                **{
                    key: t[mode].get("vs_default", {}).get(key)
                    for key in ("shared", "default_flips", "variant_flips", "lost_default_flips")
                },
            )
            for k, t in read(c / "contact-v1/summary.json")["settings"].items()
            for mode in ("force_only", "known_moment", "strict_static")
        ),
    )


def _coverage(c):
    d = c / "coverage-v1"
    yield (
        "coverage",
        (
            dict(
                reference=base,
                **fields(
                    r,
                    "split view weight metric part bins reference_s selected_s reference_cells selected_cells shared_cells reference_weight selected_weight reference_missing selected_missing reference_outside selected_outside spatial_coverage mass_coverage overlap mass_lower_bound overlap_lower_bound status",
                ),
            )
            for base, views in (
                ("raw", ("raw_pass", "raw_kept", "quality", "legacy_kept", "joint", "scene_union")),
                (
                    "center",
                    (
                        "raw_centers",
                        "quality_centers",
                        "legacy_centers",
                        "HOI_v4_centers",
                        "G_centers",
                        "G+D+V_centers",
                        "joint_centers",
                    ),
                ),
            )
            for r in rows(d / (base + ".jsonl"))
            if r["view"] in views and (r["weight"] == "seconds" or r["view"].startswith("joint"))
        ),
    )
    yield (
        "family",
        (
            fields(
                r,
                "split view family known tail reference_parents selected_parents reference_s selected_s retained_s_fraction parent_coverage",
            )
            for r in rows(d / "center_families.jsonl")
            if r["view"] in ("legacy_centers", "G_centers", "G+D+V_centers", "joint_centers")
        ),
    )
    yield (
        "sampling",
        (
            dict(
                budget_s=item["budget_s"],
                **fields(
                    r,
                    "method weight metric part bins matched_trials spatial_coverage mass_coverage overlap",
                ),
            )
            for item in [read(p) for p in sorted(d.glob("sampling-*.json"))]
            for r in item["comparisons"]
        ),
    )


def _extra(c):
    with (c / "matching-v1/sensitivity.csv").open() as src:
        values = list(csv.DictReader(src))
    for row in values:
        if row["split"] not in SPLITS or row["method"] not in PRIMARY:
            raise ValueError("unrecognized matching row")
        for k, v in row.items():
            if k not in ("split", "method", "policy", "fault"):
                row[k] = float(v) if "." in v or "e" in v else int(v)
    yield "matching", values
    yield (
        "gaps",
        (
            {
                **fields(r, "split anchor length arm tracked_takes evaluated_takes"),
                "placements": r["placements"].get("evaluated", 0),
                **fields(r, "any_loss_takes any_new_core_takes"),
                **fields(r["totals_s"], "original_s lost_original_s new_core_s restored_s added_core_s"),
            }
            for r in subset(c / "gaps-v1/strata.jsonl")
        ),
    )
    yield (
        "gap_controls",
        (
            {
                **fields(r, "fps offset_m moving generated_peak_m_s"),
                "arm": arm,
                **fields(m, "kept_n lost_original_n new_core_n restored_n added_core_n"),
            }
            for r in rows(c / "gaps-v1/controls.jsonl")
            for arm, m in r["arms"].items()
        ),
    )
    fast = list(subset(c / "fast-v1/strata.jsonl"))
    for section, name in (("arms", "fast"), ("paired", "fast_paired")):
        yield (
            name,
            (
                {**fields(r, "split takes fast_takes arm against"), **r["metrics"]}
                for r in fast
                if r["section"] == section
            ),
        )
    yield (
        "fast_reasons",
        (
            {**fields(r, "split section arm against"), "unit": key, "reason": reason, "seconds": seconds}
            for r in fast
            for key in (
                "loss_sets_s",
                "touch_loss_sets_s",
                "phases_s",
                "contacts_s",
                "overlap_s",
                "all_conflicts_s",
            )
            for reason, seconds in sorted(r.get(key, {}).items())
        ),
    )


def _auxiliary(run):
    e = run / "experiments-fusion-costed"
    yields = defaultdict(list)
    for r in rows(e / "B_sensitivity.jsonl"):
        p = (r["contact_tolerance_m"], r["mu"], r["smooth_s"])
        yields[p].append(r)
    yield (
        "dynamics",
        (
            dict(
                sole_m=p[0],
                mu=p[1],
                smooth_s=p[2],
                samples=len(items),
                clips_with_estimate=sum(bool(x["evaluated"]) for x in items),
                **{
                    k: sum(r[k] for r in items)
                    for k in ("frames", "evaluated", "motion_seconds", "force_conflict_s", "solver_s")
                },
            )
            for p, items in sorted(yields.items())
        ),
    )
    for filename, columns in (
        (
            "B_variants",
            "split variant schedule recordings original_s flat_s review_s reject_s unassessed_s U missing_labels_s audit_seconds audited_full_difference_s added_flat_s removed_flat_s projected_extra_s replayed_s",
        ),
        (
            "B_overlap",
            "split schedule conflicting_change_s joint_only_s only_D_s only_V_s same_change_s source_s unchanged_s",
        ),
        (
            "downstream",
            "budget arm seed clips takes sample_center_s status MPKPE_m SR abnormal_seconds contact_offset_s early_stop_rate retarget_success",
        ),
    ):
        with (run / "report-fusion-costed" / (filename + ".csv")).open(encoding="utf-8-sig") as stream:
            yield filename, [fields(r, columns) for r in csv.DictReader(stream)]


def provenance(run, c):
    manifest = frozen(run)
    split = Counter(r["split"] for r in manifest)
    n = sum(split[k] for k in SPLITS)
    freeze = digest(run / "freeze.json")
    if not manifest or any(r["source"] != "hold" or r["status"] != "ready" for r in manifest):
        raise ValueError("aggregate requires verified HOLD originals")
    if len({m["parent_take"] for m in manifest}) != len(manifest):
        raise ValueError("recordings cross groups")
    tags = {}
    for name in TAGS:
        base = run / "scans" / name
        verify_snapshot(base)
        cfg = read(base / "params.json")
        summary = read(base / "summary.json")
        if summary["status"].get("passed") != len(manifest) or summary["approved_training_seconds"] != 0:
            raise ValueError("missing coverage or unexpected training permission")
        tags[name] = dict(
            **fields(cfg, "code mode parent"),
            variant=cfg.get("variant", "G+D+V" if name in ("baseline", "v3") else None),
            sha256=digest(base / "checksums.json"),
            wall_s=summary["wall_s"],
            module_s=summary["module_s"],
        )
    replay = {}
    for name in REPLAY_FILES:
        sha = digest(run / "scans/fusion" / name)
        if sha != digest(run / "scans/fusion_cold" / name):
            raise ValueError("cache replay differs in " + name)
        replay[name] = sha
    studies = {}
    for study in STUDIES:
        base = c / study
        verify(base)
        path = base / "protocol.json" if (base / "protocol.json").exists() else base / "summary.json"
        doc = read(path)
        if study in ("contact-review-v1", "gaps-v1", "fast-v1"):
            if (
                doc["scan"]["source_freeze"] != freeze
                or doc["scan"]["eligible_takes"] != n
                or doc["scan"]["scan"] != tags["pairedA1"]["sha256"]
                or doc["scan"]["unavailable"]
            ):
                raise ValueError("contact audit mismatch")
        if "source_freeze" in doc and doc["source_freeze"] != freeze:
            raise ValueError("inventory mismatch")
        info = read(base / "summary.json") if (base / "summary.json").exists() else {}
        status = info.get("status")
        if isinstance(status, dict) and status.get("passed") != n:
            raise ValueError("incomplete non-blind parent coverage")
        studies[study] = dict(
            code=doc["environment"]["code"],
            sha256=digest(base / "checksums.json"),
            wall_s=info.get("wall_s", info.get("elapsed_s")),
        )
    matching = read(c / "matching-v1/protocol.json")
    if matching["input_sha256"] != studies["a-v3"]["sha256"] or matching[
        "matched_original_rows"
    ] != n * len(matching["keys"]) * len(PRIMARY):
        raise ValueError("matching replay incomplete")
    for study in ("a-v3", "b-v1"):
        info = read(c / (study + "-report") / "report.json")
        if info["input_sha256"] != studies[study]["sha256"] or info["skipped"]:
            raise ValueError("incomplete pairing " + study)
        if info.get("complete", info.get("paired")) != n:
            raise ValueError("different cohort " + study)
    if read(c / "b-v1/protocol.json")["quality"] != studies["a-v3"]["sha256"]:
        raise ValueError("different quality experiment")
    report = run / "report-fusion-costed"
    verify(report)
    stats = read(report / "summary.json")
    if stats["prediction_hash"] != tags["fusion"]["sha256"] or stats["inventory_hash"] != freeze:
        raise ValueError("wrong paired report")
    if stats["training_launched"] or stats["diagnostics"]["held_out_used_for_selection"]:
        raise ValueError("unexpected change to evaluation scope")
    costs = read(run / "experiments-fusion-costed/protocol.json")
    if costs["cost_inputs"] != {k: tags[k]["sha256"] for k in ("pairedA1", "fusion")}:
        raise ValueError("unverified module timing ancestry")
    desk = read(run / "desk/report.json")
    if desk["prior"] != "v3" or desk["tag"] != "fusion" or desk["overlay_errors"]:
        raise ValueError("unexpected desk inputs or render failures")
    receipt = read(run / "release" / "receipt.json")
    if not receipt["partitions_disjoint"]:
        raise ValueError("review samples must be disjoint")
    for name in ("blind", "development"):
        if (
            digest(run / "release" / ("MotionClean-" + name + ".zip"))
            != receipt["batches"][name]["sha256"]
        ):
            raise ValueError("package digest mismatch")
    return dict(
        collector=environment(),
        source="hold",
        source_commit=stats["source_commit"],
        freeze_sha256=freeze,
        recordings=len(manifest),
        frames=sum(r["samples"] for r in manifest),
        partitions=split,
        seconds_by_partition={
            k: sum(r["samples"] * r["dt"] for r in manifest if r["split"] == k) for k in split
        },
        scans=tags,
        replayed_files=replay,
        studies=studies,
        **fields(
            stats,
            "sample_rates seconds quality_s views diagnostics changes plan_count training_launched",
        ),
        timing=fields(
            read(report / "costs.json"),
            "inventory_wall_s source_cache_bytes scan_cache_bytes representative_wall_s_per_source_h",
        ),
        cost_inputs=costs["cost_inputs"],
        cost_report=digest(report / "checksums.json"),
        cost_code=costs["code"],
        review=fields(
            desk,
            "counts estimated_review_min optional_extended_seconds player_seconds overlay_errors overlay_seconds",
        ),
        packages=receipt["batches"],
        packages_code=receipt["environment"]["code"],
        authority="review",
        independent_labels=0,
        R=None,
        F=None,
        pollution=None,
        kuopio=None,
        robot=None,
        RL=None,
    )


def build(run, comparison, out):
    if out.exists():
        raise FileExistsError(out)
    summary = provenance(run, comparison)
    out.mkdir(parents=True)
    sizes = {}
    for section, path in (
        (_quality, comparison),
        (_scene, comparison),
        (_coverage, comparison),
        (_auxiliary, run),
        (_extra, comparison),
    ):
        for name, entries in section(path):
            sizes[name] = table(out, name, entries)
    summary["tables"] = sizes
    write(out / "provenance.json", summary)
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir())})
    print(len(sizes), "tables", sum(sizes.values()), "aggregate rows")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "comparison", "out"):
        parser.add_argument(name, type=Path)
    build(**vars(parser.parse_args()))
