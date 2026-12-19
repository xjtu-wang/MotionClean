"""Summarize a completed intervention run without touching the scanner or its inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .compare import strata
from .core import digest, lines, read, rows, write
from .inventory import environment

EVENT_FIELDS = (
    "event_count",
    "matches",
    "prior_hit",
    "new_hit",
    "same_part",
    "same_cause",
    "same_action",
    "strict",
    "exact",
    "direct_matches",
    "false_alarms",
    "normal_s",
    "raw_missed_s",
    "raw_normal_loss_s",
    "guarded_leak_s",
    "guarded_proxy_lost_s",
)
CENTER_FIELDS = (
    "base_centers",
    "required_blocked",
    "unsafe_centers",
    "excess_lost_centers",
    "direct_excess",
    "direct_unsafe",
    "review_cost_centers",
    "usable_centers",
)
COLUMNS = EVENT_FIELDS + tuple(k + "_s" for k in CENTER_FIELDS)
ORIGINAL = (
    "source_s",
    "direct_s",
    "review_s",
    "kept_s",
    "after_1s_s",
    "short_s",
    "long_no_center_s",
    "base_center_s",
    "segment_guard_s",
    "cut_or_level_guard_s",
    "center_s",
    "after_1s_center_s",
    "fragments",
    "cuts",
    "hints",
    "alerts",
)
GROUPS = {
    "explicit": ("drop1", "drop3", "drop6"),
    "hidden": ("hidden1", "hidden3", "hidden6"),
    "filled": ("fill1", "fill3", "fill6"),
    "rounded": ("rounded1", "rounded3", "rounded6"),
    "noisy": ("noisy1", "noisy3", "noisy6"),
    "small": ("pulse15", "pulse30", "pulse60"),
    "artifacts": ("jitter", "twist"),
}
PAIRED_FIELDS = (
    "matches",
    "new_hit",
    "strict",
    "unsafe_centers_s",
    "excess_lost_centers_s",
    "review_cost_centers_s",
)


def verify(folder):
    for key, sha in read(folder / "checksums.json").items():
        if digest(folder / key) != sha:
            raise ValueError("changed evaluation file " + key)


def _load(folder, record, methods, faults):
    base = folder / "takes" / record["id"]
    original = {r["method"]: r for r in rows(base / "original.jsonl")}
    x = np.array([[original[k][f] for f in ORIGINAL] for k in methods], float)
    measurements = {(r["method"], r["fault"]): r for r in rows(base / "metrics.jsonl")}

    def vector(r):
        return [r[f] for f in EVENT_FIELDS] + [r[f] * record["dt"] for f in CENTER_FIELDS]

    y = np.array([[vector(measurements[k, f]) for k in methods] for f in faults], float)
    return x, y


def _metrics(v):
    r = dict(zip(COLUMNS, v))
    n = r["event_count"]
    denom = r["base_centers_s"] - r["required_blocked_s"]
    r["recall"] = r["matches"] / n if n else None
    r["new_recall"] = r["new_hit"] / n if n else None
    r["strict_recall"] = r["strict"] / n if n else None
    r["excess_rate"] = r["excess_lost_centers_s"] / denom if denom > 0 else None
    r["unsafe_rate"] = (
        r["unsafe_centers_s"] / r["required_blocked_s"] if r["required_blocked_s"] > 0 else None
    )
    r["extra_alarms_proxy_h"] = 3600 * r["false_alarms"] / r["normal_s"] if r["normal_s"] else None
    return r


def _original(v):
    d = dict(zip(ORIGINAL, v))
    d["lost_center_s"] = d["base_center_s"] - d["center_s"]
    d["center_loss_proxy"] = d["lost_center_s"] / d["base_center_s"] if d["base_center_s"] else None
    d["review_rate"] = d["review_s"] / d["source_s"]
    d["alerts_proxy_h"] = 3600 * d["alerts"] / d["source_s"]
    return d


def bootstrap_delta(values, seed, n=2000):
    """Use the same resampled takes for every method and endpoint in one stratum."""
    size = len(values)
    shape = values.shape[1:]
    avg = values.mean(axis=0)
    if size < 2:
        return avg, np.full(shape, None), np.full(shape, None)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(size, np.ones(size) / size, size=n) / size
    estimates = weights @ values.reshape(size, -1)
    lo, hi = np.quantile(estimates, [0.025, 0.975], axis=0).reshape((2, *shape))
    return avg, lo, hi


def contrasts(methods):
    pairs = []
    for m in methods:
        if m != "A1":
            pairs.append((m, "A1"))
        if m.startswith("raw-") or m in ("raw_adaptive", "fusion"):
            pairs.append((m, "rawclean"))
        if m.startswith("fusion-"):
            pairs.append((m, "fusion"))
    return pairs


def budgets(stats, methods):
    """Operating points under identical proxy caps. Do not interpolate or infer a release threshold."""
    options = {
        "v3": [m for m in methods if m.startswith("A")],
        "raw": [m for m in methods if m.startswith("raw")],
        "fusion": [m for m in methods if m.startswith("fusion")],
    }
    for cap in (0, 0.0001, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 1):
        for review in (0, 0.001, 0.01, 0.05, 1):
            for family, names in options.items():
                candidates = [
                    m
                    for m in names
                    if stats[m]["center_loss_proxy"] is not None
                    and stats[m]["center_loss_proxy"] <= cap + 1e-10
                    and stats[m]["review_rate"] <= review + 1e-10
                ]
                k = (
                    min(
                        candidates,
                        key=lambda m: (
                            -stats[m]["new_recall"],
                            stats[m]["unsafe_centers_s"],
                            stats[m]["center_loss_proxy"],
                        ),
                    )
                    if candidates
                    else None
                )
                yield dict(
                    center_loss_cap=cap,
                    review_cap=review,
                    family=family,
                    eligible=len(candidates),
                    method=k,
                    results=stats[k] if k else None,
                )


def aggregate(folder, out):
    verify(folder)
    protocol = read(folder / "protocol.json")
    report = list(rows(folder / "results.jsonl"))
    if len(report) != protocol["source_n"] or len(
        {(r["source"], r["parent_take"]) for r in report}
    ) != len(report):
        raise ValueError("missing or duplicate paired take")
    if any(r["split"] not in ("development", "calibration") for r in report):
        raise ValueError("unapproved split")
    methods = protocol["methods"]
    faults = ["unchanged", *protocol["challenges"]]
    samples = [r for r in report if r["status"] == "passed"]
    if not samples:
        raise ValueError("no complete pairs")
    out.mkdir(parents=True, exist_ok=False)
    data = [_load(folder, r, methods, faults) for r in samples]
    ox, iy = map(np.stack, zip(*data))
    order = {r["id"]: i for i, r in enumerate(samples)}
    arms = contrasts(methods)
    left, right = [np.array([methods.index(k) for k in v]) for v in zip(*arms)]
    report_o, report_y, report_ci, curves = [], [], [], []
    by_take = []
    for r, (x, y) in zip(samples, data):
        for k, m in enumerate(methods):
            by_take.append(
                dict(
                    id=r["id"],
                    split=r["split"],
                    method=m,
                    original=_original(x[k]),
                    injected=_metrics(y[1:, k].sum(axis=0)),
                )
            )
    lines(out / "by_take.jsonl", by_take)
    for group, records in strata(samples):
        ids = [order[r["id"]] for r in records]
        g = dict(**group, takes=len(ids))
        original = ox[ids]
        injected = iy[ids]
        wide = g["stratum"] == "all"
        for k, m in enumerate(methods):
            report_o.append(dict(**g, method=m, **_original(original.sum(axis=0)[k])))
        cases = {"all_injected": list(range(1, len(faults)))}
        cases.update(
            {k: [faults.index(f) for f in v] for k, v in GROUPS.items() if set(v) <= set(faults)}
        )
        if wide or g["stratum"] in ("difficulty", "rate"):
            cases.update({f: [i] for i, f in enumerate(faults)})
        for kind, indices in cases.items():
            counts = injected[:, indices].sum(axis=1)
            stats = counts.sum(axis=0)
            for k, m in enumerate(methods):
                report_y.append(dict(**g, fault=kind, method=m, **_metrics(stats[k])))
            if wide and kind == "all_injected":
                summary = {}
                for k, m in enumerate(methods):
                    o = _original(original[:, k].sum(axis=0))
                    y = _metrics(stats[k])
                    summary[m] = {v: o[v] for v in ("center_loss_proxy", "review_rate")}
                    summary[m].update(
                        {
                            v: y[v]
                            for v in (
                                "new_recall",
                                "recall",
                                "unsafe_centers_s",
                                "strict_recall",
                                "excess_rate",
                            )
                        }
                    )
                curves.extend(dict(**g, **r) for r in budgets(summary, methods))
            if not wide and kind != "all_injected":
                continue
            per_take = counts[:, :, [COLUMNS.index(f) for f in PAIRED_FIELDS]] / len(indices)
            per_take = np.concatenate(
                (per_take, original[:, :, [ORIGINAL.index(f) for f in ("center_s", "review_s")]]),
                axis=-1,
            )
            delta = per_take[:, left] - per_take[:, right]
            mid, lo, hi = bootstrap_delta(delta, g["seed"])
            for i, (m, base) in enumerate(arms):
                if not wide and m not in protocol["primary"]:
                    continue
                report_ci.append(
                    dict(
                        **g,
                        method=m,
                        reference=base,
                        fault=kind,
                        **{
                            v: [mid[i, j], lo[i, j], hi[i, j]]
                            for j, v in enumerate(
                                (*PAIRED_FIELDS, "original_center_s", "original_review_s")
                            )
                        },
                        gains=int((delta[:, i, 0] > 0).sum()),
                        losses=int((delta[:, i, 0] < 0).sum()),
                    )
                )
    for name, table in (
        ("original", report_o),
        ("metrics", report_y),
        ("paired", report_ci),
        ("budget", curves),
    ):
        lines(out / (name + ".jsonl"), table)
    report = dict(
        environment=environment(),
        input_sha256=digest(folder / "checksums.json"),
        source=len(report),
        complete=len(samples),
        skipped=[r for r in report if r["status"] != "passed"],
        ci="paired mean per original take, percentile 95%, 2000 replicates; null for one take",
        budget="descriptive envelope within each partition; no release selection, no interpolation",
        limits="timing != reason != action; untreated time and unchanged clips are proxy controls",
        profiles=Counter(r["split"] for r in samples),
    )
    write(out / "report.json", report)
    print(report["profiles"], len(report_ci), flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    aggregate(args.folder, args.out)
