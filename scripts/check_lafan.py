"""Validate published counts and optionally replay their evidence chain on server 62.

The repository contains compact numeric comparisons and review coordinates.
The --runs option additionally rehashes all listed server-only artifacts,
rebuilds clean A/B interval masks and checks both optional sampling adapters.
No motion files are downloaded or rewritten.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evidence" / "lafan"
FOLDERS = {
    "results": "report-r1",
    "wrench": "wrench-report-r1",
    "controls": "wrench-controls-r1",
    "transfer": "transfer-r1",
    "empty": "empty-audit-r1",
    "shallow": "shallow-r2",
    "review": "queue-r1",
}
SAMPLES = {"minimum": "valid", "quality_pool": "a_pass", "b_only": "b_only", "flat_candidate": "fusion"}
FORBIDDEN = {"windows", "guard", "center_start", "center_end", "sampling_mode", "shorter_than_three"}
N = 496672


def need(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text("utf-8"))


def digest(path):
    h = sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(folder, *, public=False):
    files = read(folder / "checksums.json")
    if public:
        need(
            set(files) == {p.name for p in folder.iterdir() if p.name != "checksums.json"},
            "unexpected published file",
        )
    for k, v in files.items():
        path = folder / k
        need(
            folder.resolve() in path.resolve().parents and path.is_file() and digest(path) == v,
            str(path),
        )
    return files


def table(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def distinct(items, fields):
    lookup = {tuple(row[k] for k in fields): row for row in items}
    need(len(items) == len(lookup), "duplicate " + repr(fields))
    return lookup


def compare(lower, upper, keys, metrics, unit="family"):
    top = distinct(table(upper), keys)
    groups = defaultdict(list)
    for d in table(lower):
        groups[tuple(d[k] for k in keys)].append(d)
    for k, items in groups.items():
        need(k in top and len({d[unit] for d in items}) == len(items), "group " + repr(k))
        for name in metrics:
            need(sum(int(x[name]) for x in items) == int(top[k][name]), f"{lower} {name} {k}")


def evidence():
    receipts = {}
    total = 0
    for family in FOLDERS:
        folder = ROOT / family
        files = verify(folder, public=True)
        need(
            "receipt.json" in files and all(p.endswith(".csv") or p == "receipt.json" for p in files),
            "non-tabular payload",
        )
        total += len(files) - 1
        receipts[family] = read(folder / "receipt.json")
    r, w = receipts["results"], receipts["wrench"]
    for name, v in r["references"].items():
        need(digest(ROOT / name) == v == w["references"][name], name)
    need(r["archive_sha256"] == w["archive_sha256"], "source archive")
    ids = {k + "-r1": ref["manifest"] for k, ref in r["inputs"].items() if k != "local"}
    ids["local-r2"] = r["inputs"]["local"]["manifest"]
    ids["wrench-r1"] = w["inputs"]["experiment"]["manifest"]
    need(
        w["inputs"]["candidate"] == r["inputs"]["local"]
        and w["inputs"]["probes"] == r["inputs"]["probes"],
        "source replay",
    )
    for name in ("controls", "transfer"):
        need(receipts[name]["source"] == ids["wrench-r1"], "mixed treatment sources")
    need(receipts["shallow"]["candidate"] == ids["local-r2"], "incompatible shallow scan")
    for name in ("empty", "review"):
        for key, v in receipts[name]["inputs"].items():
            need(ids.setdefault(key, v) == v, "inconsistent manifest " + key)
    need(ids["transfer-r1"] == digest(ROOT / "transfer/checksums.json"), "paired injections")
    published = read(ROOT / "source_replay.json")
    replay = published["replay"]
    need(replay["archive_sha256"] == r["archive_sha256"], "replay archive")
    cohort = ("global-r1", "local-r2", "check-empty-r1", "guard-empty-r1", "wrench-r1")
    need(replay["inputs"] == {k: ids[k] for k in cohort}, "archived replay inputs")
    counts = replay["counts"]
    need(
        counts["takes"] == published["takes"] == 77
        and counts["frames"] == published["frames"] == N
        and counts["boundaries"] == 3 * counts["takes"]
        and counts["paired_masks"] == published["settings"] * counts["takes"]
        and counts["paired_frame_decisions"] == published["settings"] * N
        and published["partitions"]["local-r2"] == r["clean_index"],
        "replay counts",
    )
    (summary,) = table("results/overall")
    for k, v in r["counts"].items():
        need(int(summary[k]) == v, "overall " + k)
    all_takes = table("results/by_take")
    need(
        len(distinct(all_takes, ("take",))) == 77 and len({x["actor"] for x in all_takes}) == 5, "cohort"
    )
    need(len({x["family"] for x in all_takes}) == 15 and int(summary["frames"]) == N, "strata")
    cols = "frames valid raw_pass raw_a raw_short legacy_semantic legacy_kinematic legacy_short document quality invalid review cuts global_b local_b global_kept local_kept gained lost net shared elevated new_elevated global_clips local_clips".split()
    compare("results/by_take", "results/by_family", ("family",), cols, "take")
    compare("results/by_family", "results/overall", (), cols)
    for t in all_takes:
        x = {k: int(t[k]) for k in cols}
        need(x["quality"] + x["review"] + x["invalid"] == x["frames"], "A partition")
        need(
            x["local_kept"] == x["shared"] + x["gained"] == x["global_kept"] + x["net"]
            and x["lost"] + x["shared"] == x["global_kept"],
            "paired change",
        )
        need(
            x["document"] + x["legacy_semantic"] + x["legacy_kinematic"] + x["legacy_short"]
            == x["raw_a"]
            == x["raw_pass"] - x["raw_short"],
            "document baseline",
        )
    compare(
        "results/arms_family",
        "results/arms",
        ("version", "variant"),
        ("frames", "kept", "extra", "missing"),
    )
    compare(
        "results/sampling_family",
        "results/sampling",
        ("version", "mode"),
        ("frames", "starts", "source", "clips_without_start", "clips", "under_one_second"),
    )
    stats = table("wrench/stats")
    key = ("prior", "contact", "cadence", "check")
    index = distinct(stats, key)
    need(len(index) == 214 and len({x["prior"] for x in stats}) == 9, "factorial")
    for row in stats:
        base = int(summary["local_kept"])
        y = int(row["kept"])
        need(y - base == int(row["net"]) == int(row["gain"]) - int(row["loss"]), "paired wrench totals")
        need(y == int(row["short_frames"]) + int(row["full_second_frames"]) <= N, "length partition")
        if row["check"] == "wrench":
            pair = index[tuple(row[k] for k in key[:3]) + ("force",)]
            need(y <= int(pair["kept"]), "moment relaxation")
    metrics = ("frames", "clips", "kept", "gain", "loss", "short", "strict", "return_starts")
    compare("wrench/by_take", "wrench/stats", key, metrics, "take")
    compare("wrench/by_family", "wrench/stats", key, metrics)
    empty_key = ("contact", "check", "mode")
    compare("empty/by_take", "empty/stats", empty_key, metrics, "take")
    compare("empty/family", "empty/stats", empty_key, metrics)
    audit = distinct(table("empty/stats"), empty_key)
    for (foot, check, mode), r0 in audit.items():
        if mode in ("source", "dense"):
            ref = index["reference", foot, mode, check]
            need(all(ref[m] == r0[m] for m in metrics), "frozen arm differs")
        if mode == "guard":
            need(int(r0["vs_source_gain"]) == 0, "not one-way")
            pair = audit[foot, check, "verify"]
            need(int(pair["kept"]) - int(pair["vs_source_gain"]) == int(r0["kept"]), "different guard")
    scans = table("shallow/cases")
    need(
        len(scans) == receipts["shallow"]["paired_arms"] == 3 * receipts["shallow"]["synthetic"],
        "shallow cases",
    )
    for case in scans:
        left, mid, right = (int(case["remaining_" + s]) for s in ("8", "20", "40"))
        need(0 <= left <= mid <= right <= int(case["kept"]) <= int(case["in_transfer"]), "witnesses")
    queue = table("review/queue")
    tiers = "observed_gap nominal screened stable stable_moment stable_pressure".split()
    need(len(distinct(queue, ("take", "start", "end"))) == receipts["review"]["episodes"], "queue size")
    (counts,) = table("review/totals")
    for name in tiers:
        need(int(counts[name]) == sum(int(q[name]) for q in queue), "queue " + name)
    for q in queue:
        flags = [int(q[f]) for f in tiers]
        need(
            flags == sorted(flags, reverse=True) and q["tier"] == tiers[sum(flags) - 1],
            "non-nested tier",
        )
        need(
            q["decision"] == "unreviewed"
            and q["authority"] == "review_only"
            and 0 < int(q["end"]) - int(q["start"]) <= 3,
            "review authority",
        )
    return dict(tables=total, takes=77, frames=N, settings=len(stats), review_gaps=len(queue)), ids


def server(folder, inputs):
    """Cryptographic file list validation plus independent count and slice comparisons."""
    import sys
    from itertools import zip_longest

    sys.path.insert(0, str(ROOT.parents[1]))
    import numpy as np

    from motionclean.core import rows
    from motionclean.inventory import load_arrays
    from motionclean.lafan_report import verify_index
    from motionclean.lafan_wrench import unpack

    checked = 0
    for name, manifest in inputs.items():
        path = folder / name
        need(digest(path / "checksums.json") == manifest, "source manifest " + name)
        checked += len(verify(path))
    for kind, name in FOLDERS.items():
        repo = ROOT / kind / "checksums.json"
        need(digest(folder / name / "checksums.json") == digest(repo), name)
        if name not in inputs:
            checked += len(verify(folder / name, public=True))
    scans = ("local-r2", "check-empty-r1", "guard-empty-r1")
    index_totals = {name: Counter() for name in scans}
    stats = Counter()
    who = list(rows(folder / "local-r2/takes.jsonl"))
    for meta in who:
        take = meta["take"]
        path = Path("masks") / (take + ".npz")
        d, v, g = (load_arrays(folder / name / path) for name in scans)
        for name, data in zip(scans, (d, v, g)):
            entries = rows(folder / name / "indexes" / (take + ".jsonl"))
            index_totals[name].update(verify_index(data, meta, entries))
        for key in ("quality", "a_pass", "cut_edges", "plane", "terrain", "fusion-no-D"):
            np.testing.assert_array_equal(d[key], v[key])
            np.testing.assert_array_equal(d[key], g[key])
        for key in ("b_only", "fusion", "G+D+V", "G+D"):
            np.testing.assert_array_equal(g[key], d[key] & v[key])
        original = load_arrays(folder / "global-r1" / path)
        for key in ("valid", "a_pass", "quality", "raw_cut", "cut_edges", "legacy_kept"):
            np.testing.assert_array_equal(original[key], d[key])
        trial = unpack(folder / "wrench-r1" / path)
        need(len(trial.masks) == 214, "arm denominator")
        np.testing.assert_array_equal(trial.masks["reference", "toe", "source", "force"], d["fusion"])
        for key, y in trial.masks.items():
            stats[key] += int(y.sum())
    need(
        dict(index_totals["local-r2"]) == read(ROOT / "results/receipt.json")["clean_index"],
        "index sizes",
    )
    for name in scans:
        p = folder / name
        index = (v for meta in who for v in rows(p / "indexes" / (meta["take"] + ".jsonl")))
        need(all(x == y for x, y in zip_longest(index, rows(p / "views.jsonl"))), name + " merged index")
    need(
        stats
        == {
            (r["prior"], r["contact"], r["cadence"], r["check"]): int(r["kept"])
            for r in table("wrench/stats")
        },
        "packed trial summaries",
    )
    counts = {}
    for mode in ("strict", "return"):
        p = folder / ("starts-" + mode + "-r1")
        info = read(p / "summary.json")
        views = folder / "local-r2/views.jsonl"
        sampled = p / "starts.jsonl"
        need(
            info["mode"] == mode
            and info["authority"] == "diagnostic_only"
            and digest(views) == info["source_sha256"]
            and digest(sampled) == info["starts_sha256"],
            "separate adapter",
        )
        count = Counter()
        for a, b in zip_longest(rows(views), rows(sampled)):
            need(
                a is not None
                and b is not None
                and not FORBIDDEN.intersection(a)
                and all(b[k] == v for k, v in a.items()),
                "changed clean row",
            )
            i, j = a["start"], a["end"]
            if mode == "strict":
                lo, hi = i + 12, j - 20
            else:
                lo, hi = i, max(i + 1, j - 2)
            if a["view"] not in SAMPLES or hi <= lo:
                lo, hi = None, None
            need(
                b["sampling_mode"] == mode and (b["center_start"], b["center_end"]) == (lo, hi),
                "read crossed boundary",
            )
            if lo is not None:
                count[a["view"]] += hi - lo
        for view, n in count.items():
            need(
                math.isclose(n * 0.033333, info["views"][view]["center_s"], abs_tol=1e-6),
                "adapter denominator",
            )
        counts[mode] = count["flat_candidate"]
        entry = next(
            x for x in table("results/sampling") if x["version"] == "local" and x["mode"] == mode
        )
        need(counts[mode] == int(entry["starts"]), "sampling table")
    return dict(artifacts_checked=checked, partitions=index_totals, starts=counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, help="add the published server artifacts, e.g. runs/lafan")
    p.add_argument(
        "--archive",
        type=Path,
        help="also recompute four scans and all 214 arms in memory from the original ZIP",
    )
    p.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = p.parse_args()
    if args.archive and not args.runs:
        p.error("--archive requires --runs")
    document, ids = evidence()
    if args.runs:
        document.update(server(args.runs, ids))
    if args.archive:
        from motionclean.lafan_replay import replay

        document["replay"] = replay(args.archive, args.runs, args.workers)
        published = read(ROOT / "source_replay.json")["replay"]
        for key in ("inputs", "counts", "archive_sha256"):
            need(published[key] == document["replay"][key], "recomputed " + key)
    print(json.dumps(document, sort_keys=True))
