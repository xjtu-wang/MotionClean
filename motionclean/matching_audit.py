"""Re-score saved primary A predictions with three matching rules and two review policies."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .ablate import SENSITIVITY
from .build_views import Windows
from .compare import clusters
from .core import digest, read, rows, write
from .evaluate import center_cost, match_events
from .inventory import environment
from .public_results import table
from .score_a import GROUPS, verify


def _costs(key, events, control, limits, dt):
    w = Windows.from_seconds(dt)
    actual = [r for r in events if r["action"] != "hint"]
    prior = [r for r in control if r["action"] != "hint"]
    for policy in ("include_review", "direct_only"):
        if policy == "direct_only":
            actual = [r for r in actual if r["action"] != "review"]
            prior = [r for r in prior if r["action"] != "review"]
        risk = center_cost([key], actual, limits, (w.future + w.derivative, w.history + w.derivative))
        for tolerance, iou in SENSITIVITY:
            hit = bool(match_events([key], clusters(actual), dt, tolerance, iou))
            earlier = bool(match_events([key], clusters(prior), dt, tolerance, iou))
            unsafe = risk["unsafe_centers"]
            yield dict(
                policy=policy,
                peak_ms=round(tolerance * 1000),
                iou=iou,
                events=1,
                matches=int(hit),
                prior=int(earlier),
                added=int(hit and not earlier),
                unsafe=int(unsafe > 0),
                hit_still_unsafe=int(hit and unsafe > 0),
                fully_blocked_without_hit=int(not hit and unsafe == 0 and risk["required_blocked"] > 0),
                required_s=risk["required_blocked"] * dt,
                unsafe_s=unsafe * dt,
                excess_s=risk["excess_lost_centers"] * dt,
                usable_s=risk["usable_centers"] * dt,
            )


def replay(folder, meta, methods, challenges):
    if meta["split"] not in ("development", "calibration") or meta["status"] != "passed":
        raise ValueError("missing or held out parent")
    primary = {(r["method"], r["fault"]): r["events"] for r in rows(folder / "predictions.jsonl")}
    previous = {
        (r["method"], r["fault"]): r for r in rows(folder / "metrics.jsonl") if r["method"] in methods
    }
    keys = {r["fault"]: r for r in rows(folder / "interventions.jsonl")}
    if set(keys) != set(challenges) or len(primary) != len(methods) * (len(keys) + 1):
        raise ValueError("incomplete cohort")
    a, b = meta["clip"]
    for fault, key in keys.items():
        dt = key["dt"]
        if key["sha256"] != meta["sha256"] or dt != meta["dt"]:
            raise ValueError("mismatched source")
        # Explicit missing IDs remain on their original clock. A hidden
        # omission reassigns the tail to a shorter contiguous observation.
        end = b if fault.startswith("drop") else a + key["observed_n"]
        for m in methods:
            events = primary[m, fault]
            reference = previous[m, fault]
            for r in _costs(key, events, primary[m, "unchanged"], (a, end), dt):
                if r["peak_ms"] == 50 and r["policy"] == "include_review":
                    pairs = {
                        "matches": reference["matches"],
                        "added": reference["new_hit"],
                        "unsafe_s": dt * reference["unsafe_centers"],
                        "excess_s": dt * reference["excess_lost_centers"],
                        "usable_s": dt * reference["usable_centers"],
                    }
                    if not all(np.isclose(r[k], v, rtol=0, atol=1e-10) for k, v in pairs.items()):
                        raise AssertionError("cannot reproduce original match or window count")
                yield dict(split=meta["split"], method=m, fault=fault, **r)


def experiment(folder, out):
    verify(folder)
    protocol = read(folder / "protocol.json")
    methods = protocol["primary"]
    challenges = protocol["challenges"]
    records = list(rows(folder / "results.jsonl"))
    if len({r["parent_take"] for r in records}) != len(records) or len(records) != protocol["source_n"]:
        raise ValueError("denominator changed")
    totals = defaultdict(Counter)
    mapping = {name: group for group, faults in GROUPS.items() for name in faults}
    keys = ("split", "method", "policy", "peak_ms", "iou")
    for r in records:
        for row in replay(folder / "takes" / r["id"], r, methods, challenges):
            fault = row.pop("fault")
            k = tuple(row.pop(key) for key in keys)
            totals[k + ("all_injected",)].update(row)
            totals[k + (mapping.get(fault, fault),)].update(row)
    out.mkdir(parents=True, exist_ok=False)

    def summary():
        for key, counts in sorted(totals.items()):
            yield dict(zip((*keys, "fault"), key), **counts)

    results = list(summary())
    table(out, "matching", results)
    table(out, "sensitivity", [r for r in results if r["fault"] == "all_injected"])
    pair_count = len(records) * len(challenges) * len(methods)
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            input_sha256=digest(folder / "checksums.json"),
            source_freeze=protocol["source_freeze"],
            takes=len(records),
            matched_original_rows=pair_count,
            sensitivity=SENSITIVITY,
            methods=methods,
            keys=challenges,
            grouping=GROUPS,
            same_observed_clock=True,
            note="Each challenge starts from a fresh copy. Repetitions are not independent parents.",
        ),
    )
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir())})
    print("verified", pair_count, len(results))
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    experiment(**vars(p.parse_args()))
