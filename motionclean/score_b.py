"""Paired descriptive scene results. There is no independent support truth in original HOLD."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .compare import strata
from .core import digest, lines, read, rows, write
from .inventory import environment
from .score_a import bootstrap_delta, verify


def _num(table, keys):
    return {k: sum(t[k] for t in table) for k in keys}


def _event_rows(data):
    by_kind = defaultdict(Counter)
    for d in data:
        for kind, counts in d.items():
            by_kind[kind].update(counts)
    return {
        kind: dict(
            counts,
            whole_rate=counts["whole"] / counts["total"] if counts["total"] else None,
            context_rate=counts["context"] / counts["available"] if counts["available"] else None,
            insufficient_context=counts["total"] - counts["available"],
        )
        for kind, counts in by_kind.items()
    }


def _metrics(records):
    roll = _num(records, [k for k in records[0] if k.endswith("_s")])
    w = _num([r["common"] for r in records], records[0]["common"].keys())
    routes = _num(
        [r["route"]["durations_s"] for r in records], ["flat", "review", "reject", "unassessed"]
    )
    if not np.isclose(sum(routes.values()), w["source_s"]) or not np.isclose(
        routes["flat"], w["kept_s"]
    ):
        raise AssertionError("routing lost source time")
    return dict(
        **roll,
        common=w,
        routes_s=routes,
        U=(routes["review"] + routes["unassessed"]) / w["source_s"],
        R=None,
        F=None,
        pollution=None,
        missing_labels_s=w["source_s"],
        dependent_confirmed_s=0,
        flat_confirmed_s=0,
        event_survival=_event_rows(r["core_survival"] for r in records),
    )


def _combine_control(rows):
    keys = [k for k in rows[0] if k not in ("max_overlap_frames", "seconds")]
    return dict(_num(rows, keys), max_overlap_frames=max(x["max_overlap_frames"] for x in rows))


def _curves(group, baseline, rows):
    if not rows:
        return
    for index, row in enumerate(rows[0]):
        boundary = row["seconds"]
        select = [r[index] for r in rows]
        if any(r["seconds"] != boundary for r in select):
            raise ValueError("mismatched protection widths")
        yield dict(**group, scope=baseline, seconds=boundary, n=len(select), **_combine_control(select))


def _legacy(group, reports):
    details = [r["legacy"] for r in reports]
    keys = [k for k in details[0] if k.endswith("_s") or k == "cuts"]
    full = {
        pair: _num([r["pairs"][pair] for r in reports], reports[0]["pairs"][pair].keys())
        for pair in reports[0]["pairs"]
    }
    contexts = {
        name: _event_rows(r["event_survival"][name] for r in reports)
        for name in reports[0]["event_survival"]
    }
    return dict(
        **group,
        **_num(details, keys),
        pairs=full,
        context=contexts,
        semantic_coverage=Counter(d["semantic_source"] for d in details),
        semantic_votes=Counter(d["semantic_rule"] for d in details if d["semantic_rule"]),
        legacy_match_s=_num([r["v4_s"] for r in reports], reports[0]["v4_s"].keys()),
        observed_assets=sum(r["tracked_props"] > 0 for r in reports),
        available_s=sum(r["kinematic_available_s"] for r in reports),
        joint_center_s=sum(r["joint_center_s"] for r in reports),
    )


def contrasts(variants):
    comparisons = []
    for name in variants:
        if name.startswith("fusion-no-"):
            comparisons.append((name, "fusion"))
        elif name != "G":
            comparisons.append((name, "G"))
    for name, ref in (
        ("HOI_v4", "HOI_kin"),
        ("HOI_v4", "HOI_sem"),
        ("fusion", "G+D+V"),
        ("fusion", "HOI_v4"),
        ("G+v4", "HOI_v4"),
        ("G+D+V", "G+D"),
        ("G+D+V", "G+V"),
    ):
        comparisons.append((name, ref))
    return comparisons


def _paired(data, group, variants):
    keys = (
        "flat_s",
        "center_s",
        "review_s",
        "rejected_s",
        "unassessed_s",
        "unknown_in_flat_s",
        "asset_review_s",
    )

    def vector(r):
        t = r["route"]["durations_s"]
        return [
            t["flat"],
            r["common"]["center_s"],
            t["review"],
            t["reject"],
            t["unassessed"],
            r["unknown_in_flat_s"],
            r["risk_review_s"],
        ]

    deltas = np.array(
        [
            [np.subtract(vector(d[name]), vector(d[ref])) for name, ref in contrasts(variants)]
            for d in data
        ]
    )
    avg, lo, hi = bootstrap_delta(deltas, group["seed"])
    for j, (name, ref) in enumerate(contrasts(variants)):
        yield dict(
            **group,
            method=name,
            reference=ref,
            more_centers=int((deltas[:, j, 1] > 1e-8).sum()),
            fewer_centers=int((deltas[:, j, 1] < -1e-8).sum()),
            **{k: [avg[j, i], lo[j, i], hi[j, i]] for i, k in enumerate(keys)},
        )


def score(folder, out):
    verify(folder)
    protocol = read(folder / "protocol.json")
    all_results = list(rows(folder / "results.jsonl"))
    if len(all_results) != protocol["n"] or len(
        {(r["source"], r["parent_take"]) for r in all_results}
    ) != len(all_results):
        raise ValueError("incomplete or duplicate denominator")
    eligible = [
        dict(r, assets="tracked" if r["tracked_props"] else "absent")
        for r in all_results
        if r["status"] == "passed"
    ]
    if not eligible or any(r["split"] not in ("development", "calibration") for r in all_results):
        raise ValueError("empty or unauthorized evaluation split")
    variants = protocol["variants"]
    raw = {}
    for entry in eligible:
        uid = entry["id"]
        results = {r["variant"]: r for r in rows(folder / "takes" / uid / "arms.jsonl")}
        if set(results) != set(variants):
            raise ValueError("missing variant")
        raw[uid] = results
    out.mkdir(parents=True, exist_ok=False)
    arms, docs, pairs, guard, interventions = [], [], [], [], []
    for group, reports in strata(eligible, fields=("source", "family", "assets", "difficulty", "rate")):
        g = dict(**group, takes=len(reports))
        data = [raw[r["id"]] for r in reports]
        for name in variants:
            arms.append(dict(**g, variant=name, **_metrics([d[name] for d in data])))
        docs.append(_legacy(g, reports))
        pairs.extend(_paired(data, g, variants))
        if group["stratum"] in ("assets", "source", "all", "difficulty"):
            present = [r for r in reports if r["tracked_props"]]
            if present:
                for arm in ("G", "G+D", "G+V", "G+D+V", "fusion"):
                    sample = [next(x for x in r["hidden"] if x["variant"] == arm) for r in present]
                    interventions.append(
                        dict(
                            **g,
                            variant=arm,
                            n=len(present),
                            original=_combine_control([x["original"] for x in sample]),
                            hidden=_combine_control([x["hidden"] for x in sample]),
                        )
                    )
                    if arm == "fusion":
                        guard.extend(_curves(g, "hidden", [x["guard_curve"] for x in sample]))
            guard.extend(
                _curves(g, "absent", [r["no_assets_curve"] for r in reports if not r["tracked_props"]])
            )
    for name, table in (
        ("arms", arms),
        ("legacy", docs),
        ("paired", pairs),
        ("missing", interventions),
        ("guard", guard),
    ):
        lines(out / (name + ".jsonl"), table)
    report = dict(
        environment=environment(),
        input_sha256=digest(folder / "checksums.json"),
        variants=variants,
        takes=len(all_results),
        paired=len(eligible),
        skipped=[r for r in all_results if r["status"] != "passed"],
        status="insufficient_labels",
        confidence="paired mean seconds per take, bootstrap 2000 percentile 95%; one take has no interval",
        meaning="routing and retention only, no measured dependency or false rejection rate",
        common="A1 inputs, uniform v3 terrain and plane gates, same source windows",
        original="documented Rawclean then HOI v4 subset, independent length gates before and after scene filtering",
        reference_core="G+D+V object proxy with original assets, never an independent interaction label",
        overlap="gained_window_overlap_s counts the duration of centers whose full window touches the original proxy",
        proxies=["track", "seat", "step", "jump", "terrain"],
        events="shared anchors from A1 inputs, scored on cores and complete two-sided 2s context",
    )
    write(out / "report.json", report)
    print(report["paired"], "paired takes", len(variants), "variants")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    p = parser.parse_args()
    score(p.folder, p.out)
