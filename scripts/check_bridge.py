"""Audit the signed whole-interval heel study. Offline by default.

--runs also unpacks and checks the three parents, every extra source index,
sampling statistics and contiguous durations against the original frozen R2.
No motion, calibration result or accepted clip is written.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .check_lafan import ROOT, N, compare, digest, distinct, need, read, table, verify
else:
    from check_lafan import ROOT, N, compare, digest, distinct, need, read, table, verify

FOLDERS = {
    "bridge": "bridge-report-r1",
    "bridge-checks": "bridge-checks-r1",
    "bridge-stress": "bridge-stress-r1",
}
ARMS = ("toe", "screened", "heel", "bridge")
# Older empty-audit tables used tiny <3. Bridge tables count <=3.
GUARD_METRICS = "frames clips kept short single short_frames empty at_least_60".split()
SHARED = GUARD_METRICS + ["tiny", "two_seconds"]


def verify_stress(public, extra):
    raw = table("bridge-stress/by_gap")
    idx = distinct(raw, ("panel", "take", "frame", "target_mm"))
    need(len(idx) == public["samples"] == 145 + 4 * len(extra), "stress denominator")
    originals = table("empty/clearance")
    for r in originals:
        row = idx["walk29", r["take"], r["frame"], r["target_mm"]]
        suffix = "" if r["cadence"] == "source" else "_dense"
        need(all(r[k + "_force"] == row[k + suffix] for k in ARMS[:3]), "walk probe drift")
        for key in (
            "eligible",
            "challenge",
            "plane",
            "delta_mm",
            "needed_mg",
            "recomputed_gap_mm",
            "quality_pass",
        ):
            need(r[key] == row[key], "walk " + key)
    for (take, start, end), r in extra.items():
        i = str((int(start) + int(end) - 1) // 2)
        for mm in ("-1", "3", "12", "24"):
            q = idx["extra", take, i, mm]
            need((q["start"], q["end"]) == (start, end), "target moved")
            if mm == "-1":
                need(
                    q["full_bridge"] == q["bridge"] == q["extra_bridge"] == "1" and q["screened"] == "0",
                    "counterfactual source",
                )
            else:
                need(
                    abs(float(q["delta_mm"]) + float(q["original_gap_mm"]) - float(mm)) < 1e-6,
                    "vertical delta",
                )
    metrics = table("bridge-stress/stats")
    keys = ("panel", "target_mm", "scope")
    compare(
        "bridge-stress/family", "bridge-stress/stats", keys, [k for k in metrics[0] if k not in keys]
    )
    groups = defaultdict(Counter)
    for row in raw:
        for arm in ("bridge", "limit4", "upper5", "local400", "local600"):
            need(int(row[arm]) == int(row["screened"]) + int(row["extra_" + arm]), "inheritance")
        for name in ("all", "challenge", "fixed_challenge", "above10"):
            if name != "all" and not int(row[name]):
                continue
            g = groups[row["panel"], row["target_mm"], name]
            for k in metrics[0]:
                if k not in keys:
                    g[k] += 1 if k == "cases" else int(row[k])
    need(set(distinct(metrics, keys)) == set(groups), "stress strata")
    for r in metrics:
        sums = groups[tuple(r[k] for k in keys)]
        need(all(int(r[k]) == n for k, n in sums.items()), "stress sums")
    return len(idx)


def joined_durations(episodes):
    """Rebuild the components of accepted gaps linked by a shared strict clip.

    Two strict clips can touch across a cut. Only a gap with two explicit
    endpoints forms a link. Count a shared flank only once.
    """
    links = {}
    incoming = set()
    for (take, a, b), info in episodes.items():
        a, b = int(a), int(b)
        left = take, a - int(info["left"]), a
        right = take, b, b + int(info["right"])
        need(0 <= left[1] < a < b < right[2], "broken flank")
        need(left not in links and right not in incoming, "branch in gap links")
        links[left] = right
        incoming.add(right)
    changed = Counter()
    for first in links.keys() - incoming:
        old, extra = [first[2] - first[1]], 0
        pos = first
        while pos in links:
            after = links[pos]
            extra += after[1] - pos[2]
            old.append(after[2] - after[1])
            pos = after
        if pos[2] - first[1] >= 61:
            changed["added_frames"] += extra
            for length in old:
                if length < 61:
                    k = "under_one" if length <= 30 else "one_to_two"
                    changed[k + "_clips"] += 1
                    changed[k + "_frames"] += length
    return changed


def evidence():
    refs = read(ROOT / "empty/receipt.json")
    archive = read(ROOT / "results/receipt.json")["archive_sha256"]
    info = {}
    total = 0
    for key in FOLDERS:
        directory = ROOT / key
        checks = verify(directory, public=True)
        need(
            "receipt.json" in checks and all(k.endswith(".csv") or k == "receipt.json" for k in checks),
            "unlisted payload",
        )
        info[key] = read(directory / "receipt.json")
        total += len(checks) - 1
    v = info["bridge"]
    need(
        all(r["source"] == v["source"] and r["archive_sha256"] == archive for r in info.values()),
        "mixed bridge runs",
    )
    need(all(refs["inputs"][k] == val for k, val in v["inputs"].items()), "bridge parent inputs")
    need(all(digest(ROOT / k) == val for k, val in v["references"].items()), "reference drift")
    need(info["bridge-stress"]["baseline"] == digest(ROOT / "empty/checksums.json"), "unpaired baseline")
    all_takes = distinct(table("bridge/by_take"), ("take", "arm"))
    index = distinct(table("bridge/stats"), ("arm",))
    need(len(all_takes) == v["takes"] * len(index) == 77 * v["settings"] and v["frames"] == N, "cohort")
    need(
        all(int(x["frames"]) == N and int(x["takes"]) == 77 for x in index.values()), "missing recording"
    )
    for key in ("family", "actor"):
        upper = "bridge/family" if key == "family" else "bridge/actors"
        names = [n for n in next(iter(index.values())) if n != "arm"]
        compare("bridge/by_take", upper, (key, "arm"), names, "take")
        compare(upper, "bridge/stats", ("arm",), names, key)
    compare("bridge-checks/by_take", "bridge-checks/stats", ("arm",), SHARED, "take")
    compare("bridge-checks/family", "bridge-checks/stats", ("arm",), SHARED)
    for (name, k), r in all_takes.items():
        strict = all_takes[name, "screened"]
        for ref in ARMS[:3]:
            need(
                int(r["kept"]) - int(all_takes[name, ref]["kept"])
                == int(r["gain_" + ref]) - int(r["loss_" + ref]),
                "nonconserving gain",
            )
        need(
            int(r["two_seconds"]) - int(strict["two_seconds"])
            == int(r["old_short_now_two"]) + int(r["new_now_two"]) - int(r["lost_from_two"]),
            "duration gain",
        )
        need(
            int(r["two_seconds"]) <= int(r["at_least_60"]) <= int(r["kept"]) <= int(r["frames"]),
            "duration hierarchy",
        )
    for r in table("empty/by_take"):
        if r["mode"] == "guard" and r["check"] == "force":
            row = all_takes[r["take"], r["contact"]]
            need(all(row[k] == r[k] for k in GUARD_METRICS), "guard replay")
    for r in table("bridge-checks/by_take"):
        k = r["arm"]
        if k == "drop_low_top":
            k = "bridge"
        if k == "drop_low_bottom":
            k = "no_low"
        if (r["take"], k) in all_takes:
            need(all(r[f] == all_takes[r["take"], k][f] for f in SHARED), "ablation agreement")
    sampling = ("arm", "mode")
    cols = [k for k in table("bridge/sampling")[0] if k not in sampling]
    compare("bridge/training", "bridge/sampling_family", ("family", *sampling), cols, "take")
    compare("bridge/sampling_family", "bridge/sampling", sampling, cols)
    roles = distinct(table("bridge/episodes"), ("take", "start", "end"))
    selected = {k: r for k, r in roles.items() if r["bridge"] == "1"}
    need(len(roles) == v["episodes"] and len(selected) == v["bridges"], "episode count")
    joined = joined_durations(selected)
    bridge = index["bridge",]
    need(
        joined["added_frames"] == int(bridge["new_now_two"])
        and joined["under_one_frames"] + joined["one_to_two_frames"] == int(bridge["old_short_now_two"])
        and joined["under_one_clips"] + joined["one_to_two_clips"] == int(bridge["old_clips_now_two"]),
        "two-second bridge contributions",
    )
    counts = defaultdict(Counter)
    for (name, a, b), row in roles.items():
        need(
            0 <= int(a) < int(b) <= int(all_takes[name, "toe"]["frames"])
            and int(b) - int(a) == int(row["frames"]),
            "episode coordinates",
        )
        pass_all = all(int(row[k]) for k in ("known", "flanked", "low", "anchored", "dense", "common"))
        need(pass_all == bool(int(row["bridge"])), "gate mismatch")
        if pass_all:
            need(min(int(row["left"]), int(row["right"])) > 0, "missing flank")
        for k in ("bridge", "limit4", "limit1", "same_side", "upper5"):
            counts[name][k] += int(row[k])
            counts[name][k + "_frames"] += int(row[k]) * int(row["frames"])
    for (name, k), row in all_takes.items():
        if k in ("bridge", "limit4", "limit1", "same_side", "upper5"):
            strict = all_takes[name, "screened"]
            need(
                row["loss_screened"] == "0"
                and int(row["gain_screened"]) == counts[name][k + "_frames"]
                and int(strict["clips"]) - int(row["clips"]) == counts[name][k],
                "whole-clip accounting",
            )
    local = distinct(table("bridge-checks/local"), ("take", "start", "end", "horizon_ms"))
    need(set(local) == {(*k, w) for k in selected for w in ("400", "600")}, "secondary fit coverage")
    for r in table("bridge-checks/calibration"):
        event = [q for i, q in local.items() if i[-1] == r["horizon_ms"]]
        need(
            int(r["keep"]) == sum(int(q["kept"]) for q in event)
            and int(r["kept_frames"]) == sum(int(q["kept"]) * int(q["frames"]) for q in event),
            "fit count",
        )
    controls = table("bridge-checks/controls")
    fields = tuple("kind fps mode levels period height_mm tilt duration hold".split())
    need(len(distinct(controls, fields)) == info["bridge-checks"]["synthetic"], "control schedule")
    for r in controls:
        for group in ("broad", "core", "loaded", "center"):
            for arm in ("bridge", "limit4", "local400", "local600", "upper5"):
                n = int(r[group + "_" + arm])
                need(
                    n == int(r[group + "_screened"]) + int(r[group + "_extra_" + arm])
                    and n <= int(r[group + "_frames"]),
                    "risk partition",
                )
    stress = verify_stress(info["bridge-stress"], selected)
    return dict(
        tables=total,
        takes=77,
        frames=N,
        controls=len(controls),
        stress_rows=stress,
        parents=v["source"],
        episodes=len(roles),
        bridge=len(selected),
        kept=int(bridge["kept"]),
        joined=dict(joined),
    )


def server(root, archive, doc):
    """Independent, scalar source-time gap enumeration. No call to the proposer."""
    sys.path.insert(0, str(ROOT.parents[1]))
    import numpy as np

    from motionclean.core import rows
    from motionclean.inventory import load_arrays
    from motionclean.lafan import load, members
    from motionclean.lafan_wrench import unpack
    from motionclean.shallow_audit import landmarks

    scan = root / "bridge-r1"
    need(digest(scan / "checksums.json") == doc["parents"], "bridge scan")
    checked = len(verify(scan))
    for name, folder in FOLDERS.items():
        need(
            digest(root / folder / "checksums.json") == digest(ROOT / name / "checksums.json"),
            "summary " + name,
        )
        checked += len(verify(root / folder, public=True))
    for key, value in read(scan / "params.json")["inputs"].items():
        need(digest(root / key / "checksums.json") == value, "parent " + key)
        verify(root / key)
    loaded = members(archive) if archive else None
    guard = {
        (r["take"], r["contact"]): r
        for r in table("empty/by_take")
        if r["mode"] == "guard" and r["check"] == "force"
    }
    stats = distinct(table("bridge/by_take"), ("take", "arm"))
    trained = distinct(table("bridge/training"), ("take", "arm", "mode"))
    episode = distinct(table("bridge/episodes"), ("take", "start", "end"))
    count = Counter()
    for v in rows(scan / "takes.jsonl"):
        name = v["take"]
        path = Path("masks") / (name + ".npz")
        x = load_arrays(scan / path)
        d = load_arrays(root / "local-r2" / path)
        t = unpack(root / "wrench-r1" / path)
        n = v["frames"]
        count["source_frames"] += n
        count["takes"] += 1
        level = d["plane"]
        stop = d["cut_edges"].copy()
        stop[1:] |= ~np.isclose(level[:-1], level[1:], rtol=0, atol=1e-9, equal_nan=True)
        np.testing.assert_array_equal(x["cuts"], stop)
        if archive:
            m, _ = load(archive, loaded[name])
            need(m.take == name and m.sha256 == v["sha256"], "wrong source")
            toes = m.xyz[:, [j for i, j in landmarks(m)], 2] - level[:, None]
            np.testing.assert_array_equal(toes[np.isfinite(level)], x["toe_offset"][np.isfinite(level)])
        sig = t.signals
        for k in ARMS[:3]:
            empty = sig["no_contact"].copy()
            if k != "toe":
                empty &= ~sig["heel_on" if k == "heel" else "heel_strict"].any(1)
            source = t.masks["reference", k, "source", "force"]
            dense = t.masks["reference", k, "dense", "force"]
            np.testing.assert_array_equal(x[k], np.where(empty, source & dense, source))
            count["parent_decisions"] += n
        raw = x["toe"]
        strict = x["screened"]
        nominal = x["heel"]
        eligible = nominal & ~strict & ~raw
        lo = np.min(np.c_[x["toe_offset"], sig["heel_offset"]], axis=1)
        keep = strict.copy()
        limited = strict.copy()
        i = 0
        while i < n:
            if not eligible[i]:
                i += 1
                continue
            left = i
            i += 1
            while i < n and eligible[i] and not stop[i]:
                i += 1
            flags = episode[name, str(left), str(i)]
            count["candidates"] += 1
            ok = bool(
                left and i < n and strict[left - 1] and strict[i] and not stop[left] and not stop[i]
            )
            same = {0, 1}
            for j in range(left, i):
                live = {
                    k
                    for k in (0, 1)
                    if sig["heel_on"][j, k] and -0.02 <= sig["heel_offset"][j, k] <= 0.01
                }
                same.intersection_update(live)
                ok &= bool(
                    -0.02 <= lo[j] <= 0.01
                    and any(sig["heel_anchor"][j, k] for k in live)
                    and t.masks["reference", "heel", "dense", "force"][j]
                )
            need(int(flags["bridge"]) == int(ok and bool(same)), "membership")
            if ok and same:
                count["verified_episodes"] += 1
                keep[left:i] = True
                if i - left <= 4:
                    limited[left:i] = True
                j = (left + i - 1) // 2
                need(j >= 5 and j + 5 < n, "stress width")
                count["taper_crossed_cut"] += int(stop[j - 3 : j + 5].any())
                count["taper_outside_bridge"] += int(not x["bridge"][j - 4 : j + 5].all())
        np.testing.assert_array_equal(x["bridge"], keep)
        np.testing.assert_array_equal(x["limit4"], limited)
        for k in (*ARMS, "limit4"):
            y = x[k]
            r = stats[name, k]
            sizes = []
            for j, flag in enumerate(y):
                if flag:
                    if j == 0 or not y[j - 1] or stop[j]:
                        sizes.append(0)
                    sizes[-1] += 1
            lens = np.asarray(sizes)
            if k in ARMS[:3]:
                need(int((lens < 3).sum()) == int(guard[name, k]["tiny"]), "old tiny definition")
            need(int((lens <= 3).sum()) == int(r["tiny"]), "new tiny definition")
            need(
                sum(sizes) == int(r["kept"])
                and len(sizes) == int(r["clips"])
                and int((lens <= 30).sum()) == int(r["short"])
                and int(lens[lens >= 61].sum()) == int(r["two_seconds"])
                and int(lens[lens >= 60].sum()) == int(r["at_least_60"]),
                "source lengths",
            )
            for mode in ("strict", "return"):
                starts = sum(max(0, n - 32) if mode == "strict" else max(1, n - 2) for n in sizes)
                need(starts == int(trained[name, k, mode]["starts"]), "training starts")
            count["verified_arms"] += 1
    need(
        count["candidates"] == doc["episodes"]
        and count["verified_episodes"] == doc["bridge"]
        and count["source_frames"] == N
        and count["takes"] == 77,
        "source denominator",
    )
    return dict(**count, artifacts=checked, raw_toes=bool(archive))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    if args.archive and not args.runs:
        p.error("use --runs with --archive")
    result = evidence()
    if args.runs:
        result["checked"] = server(args.runs, args.archive, result)
    print(json.dumps(result, sort_keys=True))
