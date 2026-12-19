"""Build the local, CSP-restricted LAFAN1 comparison from checked numeric tables."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

if __package__:
    from .check_bridge import evidence as bridge_evidence
    from .check_lafan import ROOT, evidence, table
else:
    from check_bridge import evidence as bridge_evidence
    from check_lafan import ROOT, evidence, table


def pack():
    counts, _ = evidence()
    counts["bridge"] = bridge_evidence()
    payload = {}

    def compact(name, paths, keys, *, subset=lambda r: True):
        fields = keys.split()
        group = []
        for src in paths.split():
            for row in table(src):
                if not subset(row):
                    continue
                vals = [row.get(k, "all") for k in fields]
                for k, value in zip(fields, vals):
                    if k not in row and k != "family":
                        raise KeyError(k)
                    if not re.fullmatch(r"[A-Za-z0-9_+.\-]+", value):
                        raise ValueError((k, value))
                group.append([int(v) if re.fullmatch(r"-?\d+", v) else v for v in vals])
        if not group:
            raise ValueError(paths)
        payload[name] = [fields, group]

    base = "family takes frames quality raw_a document global_kept local_kept gained lost net global_clips local_clips global_empty local_empty"
    compact("overall", "results/overall results/by_family", base)
    compact(
        "takes",
        "results/by_take",
        "family take frames quality global_kept local_kept",
    )
    compact(
        "sampling",
        "results/sampling results/sampling_family",
        "family version mode frames clips under_one_second starts clips_without_start",
    )
    compact(
        "dynamic",
        "results/dynamics results/dynamics_family",
        "family eligible sampled removed free contact_gap contact neighbor added_flight",
    )
    compact(
        "arms",
        "results/arms results/arms_family",
        "family variant kept",
        subset=lambda r: r["version"] == "local",
    )
    compact(
        "contact",
        "empty/stats empty/family",
        "family contact check mode kept clips short at_least_60 gain loss vs_source_gain vs_source_loss gained_despite_dense",
        subset=lambda r: r["mode"] in {"source", "dense", "verify", "guard"},
    )
    compact(
        "refs",
        "results/references",
        "cohort kind intervals frames document global_kept local_kept gained strict_new_center strict_new_touch return_new_touch",
    )
    compact(
        "proxy",
        "results/proxies",
        "kind frames global_kept local_kept gained",
        subset=lambda r: r["kind"] in {"three_up", "three_down", "split_raw_35_10"},
    )
    compact(
        "steps",
        "shallow/sweep",
        "kind levels fps rise_mm in_transfer in_mixed kept mixed_kept remaining_8 remaining_20",
        subset=lambda r: r["contact"] == "toe" and r["kind"] in {"step", "slope"},
    )
    compact(
        "pressure",
        "transfer/stress",
        "target_mm cadence method tested before after",
        subset=lambda r: r["cadence"] in {"source", "dense"},
    )
    compact(
        "guarded",
        "empty/stress",
        "target_mm cadence method tested before after",
        subset=lambda r: r["cadence"] == "source",
    )
    compact(
        "budget",
        "review/budget",
        "scope tier budget episodes takes possible_frames fewer_clips coverage_60",
    )
    main = {"toe", "screened", "heel", "bridge", "limit4", "limit1", "upper5", "consensus", "moment"}
    compact(
        "gaps",
        "bridge/stats bridge/family",
        "family arm kept clips short two_seconds at_least_60 old_short_now_two new_now_two old_clips_now_two",
        subset=lambda r: r["arm"] in main,
    )
    compact(
        "gapStarts",
        "bridge/sampling bridge/sampling_family",
        "family arm mode starts new_starts lost_starts touches_added old_start_touches_added",
        subset=lambda r: r["arm"] in main,
    )
    compact(
        "gapTake",
        "bridge/by_take",
        "take family arm kept clips short two_seconds",
        subset=lambda r: r["arm"] in main,
    )
    compact(
        "knownHeight",
        "bridge-checks/controls",
        "height_mm tilt estimated_mm demand_mg center_toe center_screened center_heel center_bridge center_local400",
        subset=lambda r: (
            r["kind"] == "rock" and r["fps"] == "30" and r["duration"] == "0.12" and not float(r["hold"])
        ),
    )
    compact(
        "knownRisk",
        "bridge-checks/summary",
        "height_mm tilt test_center challenge_screened challenge_heel challenge_bridge challenge_added_bridge challenge_added_limit4 challenge_added_local400",
        subset=lambda r: r["kind"] == "rock" and not float(r["hold"]) and int(r["height_mm"]) > 10,
    )
    compact(
        "gapStress",
        "bridge-stress/stats",
        "target_mm cases screened heel bridge extra_bridge full_bridge",
        subset=lambda r: r["panel"] == "extra" and r["scope"] == "challenge",
    )
    compact("queue", "review/queue", "take family start end left right tier")
    return counts, json.dumps(payload, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")


def html():
    template = Path(__file__).with_name("lafan.html").read_text()
    if template.count("<!--MEASUREMENTS-->") != 1:
        raise ValueError("missing data slot")
    counts, payload = pack()
    result = template.replace("<!--MEASUREMENTS-->", payload)
    if len(result.encode()) > 995000:
        raise ValueError("unexpected page size")
    return counts, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    counts, page = html()
    target = ROOT / "index.html"
    if opts.check:
        if target.read_text() != page:
            raise SystemExit("index.html differs from the audited source")
    else:
        target.write_text(page)
    print(counts, len(page.encode()), "bytes")
