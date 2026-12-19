"""Check published Run fragment counts. Optional server replay from the original four sources."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .check_lafan import ROOT, digest, distinct, need, read, table, verify
else:
    from check_lafan import ROOT, digest, distinct, need, read, table, verify

DIRS = {
    "run": "run-audit-r1",
    "run-intervention": "run-intervention-r1",
    "run-smooth": "run-smooth-r1",
    "run-sensitivity": "run-sensitivity-r1",
}
CAUSES = "quality terrain plane edge guard policy asset slide nearby empty supported spread".split()
CASES = {
    "run-intervention": ("source", "gravity", "half", "linear", "kink"),
    "run-smooth": ("source", "gravity", "lat20", "lat30", "lat40", "lift25"),
}
TAKES = ("run1_subject2", "run1_subject5", "run2_subject1", "run2_subject4")
KEY = ("take", "start", "end", "core_start", "core_end")


def matching(data, **keys):
    return [r for r in data if all(r[k] == str(v) for k, v in keys.items())]


def check_sums(items, totals, keys):
    index = distinct(totals, keys)
    families = defaultdict(list)
    for d in items:
        families[tuple(d[k] for k in keys)].append(d)
    need(set(index) == set(families), "aggregation groups")
    for group, records in families.items():
        for k, v in index[group].items():
            if k not in keys:
                need(sum(int(q[k]) for q in records) == int(v), str(group) + " " + k)


def check_timeline(rec, spans, gaps, events, channels):
    """Reconstruct each original frame once from run-length data."""
    name = rec["take"]
    n = int(rec["frames"])
    codes = []
    retained = []
    splits = set()
    for r in spans:
        a, b = int(r["start"]), int(r["end"])
        need(a == len(codes) and b - a == int(r["frames"]) > 0, "broken spans")
        need(r["reason"] in ["keep", *CAUSES], "unexpected frame reason")
        if r["cut"] == "1":
            splits.add(a)
        if r["reason"] == "keep":
            retained.append((a, b))
        codes.extend([r["reason"]] * (b - a))
    counts = Counter(codes)
    need(len(codes) == n and len(retained) == int(rec["clips"]), "frame or clip total")
    need(all(counts[k] == int(rec[k]) for k in ["keep", *CAUSES]), "frame tally")
    lost = sum(int(g["frames"]) for g in gaps)
    need(len(gaps) == len(retained) - 1 == int(rec["internal"]), name + " gap count")
    need(lost + counts["keep"] + int(rec["head"]) + int(rec["tail"]) == n, "margins")
    for (i, a), (b, j), g in zip(retained, retained[1:], gaps):
        need(
            (a, b, b - a, a - i, j - b)
            == tuple(int(g[k]) for k in ("start", "end", "frames", "left", "right")),
            "gap",
        )
        counts = Counter(codes[a:b])
        need(all(counts[k] == int(g[k]) for k in CAUSES), "gap attribution")
        need(int(g["only_empty"]) == (b > a and counts["empty"] == b - a), "exclusive rule")
        need(int(g["break_inside"]) == any(p in splits for p in range(a, b + 1)), "gap cut")
    need(sum(g["only_empty"] == "1" for g in gaps) == int(rec["gaps_only_empty"]), "empty gaps")
    need(sum(int(g["empty"]) > 0 for g in gaps) == int(rec["gaps_with_empty"]), "mixed gaps")
    need(len(events) == int(rec["empty_episodes"]), "event denominator")
    end = 0
    totals = Counter()
    for e in events:
        a, b = int(e["start"]), int(e["end"])
        need(0 <= end <= a < b <= n and b - a == int(e["frames"]), "episode overlap")
        end = b
        need(not any(p in splits for p in range(a + 1, b)), "contact episode crosses break")
        need(codes[a:b].count("keep") == int(e["kept"]), "episode retention")
        need(codes[a:b].count("empty") == int(e["lost_empty"]), "episode exclusions")
        totals["empty"] += int(e["lost_empty"])
        if int(e["opposite"]):
            need({e["prev"], e["next"]} == {"1", "2"} and int(e["bounded"]), "unbounded foot switch")
            totals["opposite"] += 1
            totals["opposite_empty"] += int(e["lost_empty"])
            totals["opposite_short"] += b - a < 8
            if int(e["core_n"]) >= 4:
                u, v = int(e["core_start"]), int(e["core_end"])
                need(a <= u < v <= b and v - u == int(e["core_n"]), "core")
                need(codes[u:v].count("keep") == int(e["core_kept"]), "core tally")
                totals["core_events"] += 1
                totals["core_frames"] += v - u
    need(all(int(rec[k]) == v for k, v in totals.items()), name + " event sums")
    need(int(channels["frames"]) == int(rec["empty"]), "channel denominator")
    for cols in (
        "missing below20 near20 over20",
        "speed slow no_point45",
        "vertical_only tangent_only both combined",
    ):
        need(sum(int(channels[k]) for k in cols.split()) == int(rec["empty"]), cols)
    return codes


def check_base():
    recs = table("run/takes")
    need(tuple(sorted(r["take"] for r in recs)) == TAKES, "cohort")
    fields = {k: table("run/" + k) for k in ("spans", "gaps", "events", "channels")}
    for r in recs:
        spans, gaps, events, channels = [matching(q, take=r["take"]) for q in fields.values()]
        check_timeline(r, spans, gaps, events, channels[0])
    totals = {
        k: sum(int(r[k]) for r in recs)
        for k in ("frames", "keep", "clips", "internal", "empty", "gaps_only_empty", "core_events")
    }
    need(tuple(totals.values()) == (28960, 20795, 1902, 1898, 7481, 1589, 96), "version mismatch")
    arms = table("run/arms")
    check_sums(arms, table("run/summary"), ("method",))
    old = distinct(table("bridge/by_take"), ("take", "arm"))
    for r in arms:
        k = r["take"], r["method"]
        if k in old:
            need(all(r[f] == old[k][f] for f in r.keys() & old[k].keys()), "bridge mismatch")
    controls = table("run/analytic")
    exact = [
        r
        for r in controls
        if int(r["fps"]) == 30 and float(r["gravity"]) == 1 and float(r["noise_mm"]) == 0
    ]
    need(
        len(exact) == 9 and all(r["sg_fail"] == "2" and r["short_fail"] == "0" for r in exact),
        "analytic counterexample",
    )
    noisy = [dict(r, cases=1) for r in controls if float(r["noise_mm"]) > 0]
    need(len(noisy) == 2400 and len(controls) == 2508, "noise denominator")
    check_sums(noisy, table("run/noise"), ("fps", "gravity", "noise_mm"))
    return totals, distinct(
        [r for r in fields["events"] if r["opposite"] == "1" and int(r["core_n"]) >= 4], KEY
    )


def check_trials(name, selected):
    arms = CASES[name]
    data = table(name + "/paired")
    stats = table(name + "/summary")
    idx = distinct(data, (*KEY, "mode"))
    need(set(idx) == {k + (arm,) for arm in arms for k in selected}, "intervention coverage")
    expanded = []
    exact = {
        "gravity": 0,
        "half": 0.5,
        "linear": 1,
        "lift25": 0.25,
        "lat20": 0.2,
        "lat30": 0.3,
        "lat40": 0.4,
    }
    for coord, e in selected.items():
        group = [idx[coord + (m,)] for m in arms]
        common = all(int(r["comparable"]) for r in group)
        stable = all(int(r["same_phase"]) for r in group)
        for r in group:
            mode = r["mode"]
            need((int(r["shared"]), int(r["shared_phase"])) == (common, stable), "common cohort")
            need(int(r["air_samples"]) == int(e["core_n"]) == int(r["interior"]) + 2, "interior")
            if mode == "source":
                need(
                    r["rms_mm"] == e["raw_rms_mm"],
                    "source fit",
                )
                need(int(r["bridge_full"]) == (e["kept"] == e["frames"]), "source lookup")
            elif mode in exact:
                value = exact[mode]
                need(float(r["min_demand"]) == float(r["max_demand"]) == value, "analytic force")
                need(int(r["three_high"]) == int(r["interior"]) * (value > 0.14), "analytic threshold")
            elif mode == "kink":
                need(float(r["min_demand"]) > 0.14, "weak kink")
            for k, v in r.items():
                if k.endswith("_inner"):
                    need(int(r["bridge_inner"]) <= int(v) <= int(r["interior"]), "interior inheritance")
                if k.endswith("_full"):
                    need(int(r["bridge_full"]) <= int(v) <= 1, "whole inheritance")
            expanded.append(dict(r, scope="all"))
            if common:
                expanded.append(dict(r, scope="shared"))
            if common and stable:
                expanded.append(dict(r, scope="stable"))
    check_sums(expanded, stats, ("scope", "mode"))
    return idx


def check_sensitivity(selected):
    r = table("run-sensitivity/priors")
    index = distinct(r, KEY)
    need(set(index) == set(selected), "alternate prior coverage")
    for coord, v in index.items():
        need(
            v["anchored"] == selected[coord]["arc_flanks"]
            and v["arc_reference"] == selected[coord]["arc_review"],
            "reference changed",
        )
    data = table("run-sensitivity/by_take")
    check_sums(data, table("run-sensitivity/summary"), ("method",))
    prior = distinct(table("run/arms"), ("take", "method"))
    for item in data:
        k = (item["take"], item["method"])
        ref = prior[k[0], "bridge"]
        need(
            int(item["clips"]) == int(ref["clips"]) - int(item["joined"]) + int(item["islands"]),
            "islands",
        )
        need(
            int(item["kept"]) - int(ref["kept"])
            == int(item["gain"])
            == sum(int(item[x]) for x in ("join_frames", "partial_frames", "outskirts")),
            "added frames",
        )
        if k in prior:
            need(all(item[f] == prior[k][f] for f in item.keys() & prior[k].keys()), "frozen treatment")
        if k[1].endswith("_whole"):
            need(item["partial"] == item["islands"] == item["outskirts"] == "0", "partial join")
    return len(data)


def evidence():
    hashes = {}
    for folder in DIRS:
        verify(ROOT / folder, public=True)
        hashes[folder] = read(ROOT / folder / "receipt.json")
    parent = read(ROOT / "bridge/receipt.json")
    for folder, r in hashes.items():
        expected = parent["source"] if folder == "run" else digest(ROOT / "run/checksums.json")
        need(r["archive_sha256"] == parent["archive_sha256"] and r["source"] == expected, "provenance")
        for name, size in r.get("tables", {}).items():
            need(len(table(folder + "/" + name)) == size, "table size")
    totals, selected = check_base()
    a, b = (check_trials(x, selected) for x in CASES)
    common = set(a) & set(b)
    need(len(common) == 192, "paired controls")
    for k in common:
        need(
            all(v == b[k][name] for name, v in a[k].items() if name not in {"shared", "shared_phase"}),
            "changed common reference",
        )
    return dict(**totals, paired=len(a) + len(b), comparisons=check_sensitivity(selected))


def server(runs, archive):
    for name, folder in DIRS.items():
        verify(runs / folder, public=True)
        need(
            digest(runs / folder / "checksums.json") == digest(ROOT / name / "checksums.json"),
            name + " remote tables",
        )
    verify(runs / "bridge-r1")
    need(
        digest(runs / "bridge-r1/checksums.json") == read(ROOT / "run/receipt.json")["source"],
        "changed parent",
    )
    if not archive:
        return 0
    sys.path.insert(0, str(ROOT.parents[1]))
    from motionclean.bridge_report import validate
    from motionclean.inventory import load_arrays
    from motionclean.lafan import load, members
    from motionclean.run_audit import analyze
    from motionclean.run_flight import trace
    from motionclean.run_sensitivity import one

    meta = validate(runs)
    need(members(archive) == {name: row["member"] for name, row in meta.items()}, "archive member names")
    n = 0
    for name in TAKES:

        def match_file(key, rows):
            fixed = matching(table(key), take=name)
            serialized = [{k: str(v) for k, v in r.items()} for r in rows]
            need(fixed == serialized, name + " replay " + key)

        record = meta[name]
        for key, data in analyze(archive, runs, record).items():
            match_file("run/" + key, data)
        motion, _ = load(archive, record["member"])
        frozen = load_arrays(runs / "bridge-r1/masks" / (name + ".npz"))
        data, priors = one(motion, trace(motion, frozen))
        match_file("run-sensitivity/by_take", data)
        match_file("run-sensitivity/priors", priors)
        n += len(motion.frames)
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    if args.archive and not args.runs:
        p.error("use --runs with --archive")
    result = evidence()
    if args.runs:
        result["source_frames"] = server(args.runs, args.archive)
    print(json.dumps(result, sort_keys=True))
