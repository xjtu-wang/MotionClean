"""Verify the Run ablation, addition masks and matched controls offline, or replay from the ZIP."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

if __package__:
    from .check_lafan import ROOT, digest, distinct, need, read, table, verify
    from .check_run import TAKES, check_sums, matching
else:
    from check_lafan import ROOT, digest, distinct, need, read, table, verify
    from check_run import TAKES, check_sums, matching

GROUPS = ("run-phase", "run-balance", "run-phase-controls")
PANEL = ("run-phase-arc", "run-phase-step")
DIRS = (*GROUPS, *PANEL, "run-quality", "run-level")
EVENT = ("take", "start", "end")
PRIMARY = ("base", "R", "P", "RP", "E", "RE", "PE", "RPE")
TICK = 0.033333


def provenance():
    bridge = read(ROOT / "bridge" / "receipt.json")
    receipts = {}
    for label in DIRS:
        sub = ROOT / label
        files = verify(sub, public=True)
        need(all(k == "receipt.json" or k.endswith(".csv") for k in files), "unexpected data")
        r = read(sub / "receipt.json")
        need(
            r["archive_sha256"] == bridge["archive_sha256"] and r["source"] == bridge["source"],
            "input drift",
        )
        for k, h in r.get("parents", {}).items():
            need(
                k.endswith("-r1") and k[:-3] in DIRS and digest(ROOT / k[:-3] / "checksums.json") == h,
                "version chain",
            )
        for k, h in r.get("references", {}).items():
            need(digest(ROOT / k) == h, "changed annotation")
        receipts[label] = r
    need(receipts["run-balance"]["parent"] == digest(ROOT / "run-phase/checksums.json"), "wrong parent")
    need(tuple(receipts["run-phase"]["arms"]) == PRIMARY, "factorial missing")
    return receipts


def clips(y, cuts):
    """Enumerate every component independently of production ranges()."""
    pos = None
    for i, v in enumerate(y):
        if pos is not None and (i in cuts or not v):
            yield pos, i
            pos = None
        if v and pos is None:
            pos = i
    if pos is not None:
        yield pos, len(y)


def check_mask(original, y, cuts, events, r):
    before = list(clips(original, cuts))
    after = list(clips(y, cuts))
    lens = [j - i for i, j in after]
    islands = [j - i for i, j in after if not any(original[i:j])]
    joined = partial = both = part = 0
    for (_, a), (b, _) in zip(before, before[1:]):
        n = sum(y[a:b])
        if n == b - a and not cuts.intersection(range(a, b + 1)):
            joined += 1
            both += n
        elif n:
            partial += 1
            part += n
    gained = sum(y) - sum(original)
    stats = dict(
        takes=1,
        frames=len(y),
        kept=sum(y),
        clips=len(after),
        empty=int(not after),
        single=lens.count(1),
        tiny=sum(s <= 3 for s in lens),
        short=sum(s * TICK < 1 for s in lens),
        short_frames=sum(s for s in lens if s * TICK < 1),
        under_30=sum(s < 30 for s in lens),
        two_second_clips=sum(s * TICK >= 2 for s in lens),
        two_seconds=sum(s for s in lens if s * TICK >= 2),
        gain=gained,
        joined=joined,
        partial=partial,
        islands=len(islands),
        island_frames=sum(islands),
        join_frames=both,
        partial_frames=part,
        outskirts=gained - both - part,
        events=len(events),
        new_full=sum(all(y[a:b]) and not all(original[a:b]) for a, b in events),
    )
    stats.update({"at_least_" + str(k): sum(s for s in lens if s >= k) for k in (30, 60, 90, 150)})
    need(len(before) - joined + len(islands) == len(after), "nonconserving fragment change")
    need(
        int(r["added_near"]) + int(r["added_clear"]) == gained >= int(r["added_9"]) >= 0, "height counts"
    )
    for key, value in stats.items():
        need(int(r[key]) == value, f"{r['take']} {r['method']} {key} {value}")


def reconstruct():
    spans = table("run/spans")
    main = table("run-phase/events")
    second = table("run-balance/events")
    need(len(main) == len(second) == 1665, "event count")
    distinct(main, EVENT)
    for e, z in zip(main, second, strict=True):
        need(all(e[k] == z[k] for k in (*EVENT, "frames", "baseline", "flanked")), "changed exchange")
    raw = {}
    grouped = {}
    for name in TAKES:
        source = []
        cuts = set()
        for r in matching(spans, take=name):
            a, b = int(r["start"]), int(r["end"])
            need(a == len(source) and b - a == int(r["frames"]) > 0, "span count")
            if int(r["cut"]):
                cuts.add(a)
            source.extend([r["reason"]] * (b - a))
        keep = bytearray(q == "keep" for q in source)
        intervals = []
        last = 0
        for e in matching(main, take=name):
            a, b = int(e["start"]), int(e["end"])
            need(last < a < b < len(source) and b - a == int(e["frames"]), "overlapping phases")
            need(
                not cuts.intersection(range(a, b + 1)) and {e["previous"], e["following"]} == {"0", "1"},
                "edge",
            )
            need(sum(keep[a:b]) == int(e["baseline"]), "wrong parent")
            need(int(e["flanked"]) == int(keep[a - 1] and keep[b]), "changed endpoints")
            intervals.append((a, b))
            last = b
        eligible = {i for a, b in intervals for i in range(a, b)}
        raw[name] = dict(keep=keep, cuts=cuts, events=intervals, eligible=eligible, source=source)
        grouped[name] = {}
    for folder in GROUPS:
        per = table(folder + "/by_take")
        methods = table(folder + "/summary")
        check_sums(per, methods, ("method",))
        index = distinct(per, ("take", "method"))
        need(set(index) == {(name, r["method"]) for name in TAKES for r in methods}, "unpaired methods")
        adds = defaultdict(list)
        for row in table(folder + "/extra"):
            group = row["take"], row["method"]
            need(group in index, "unplanned mask")
            adds[group].append(row)
        for (name, method), r in index.items():
            data = raw[name]
            y = data["keep"].copy()
            last = 0
            for d in adds[name, method]:
                a, b = int(d["start"]), int(d["end"])
                need(last <= a < b <= len(y) and b - a == int(d["frames"]), "addition length")
                need(not data["cuts"].intersection(range(a + 1, b)), "crossed a cut")
                for i in range(a, b):
                    need(
                        i in data["eligible"] and data["source"][i] in ("empty", "spread"),
                        "unjustified gate",
                    )
                    y[i] = 1
                last = b
            check_mask(data["keep"], y, data["cuts"], data["events"], r)
            need(method not in grouped[name], "ambiguous method")
            grouped[name][method] = y
    for name, masks in grouped.items():
        need(masks["RE"] == masks["ref"] and masks["RPE"] == masks["phase"], "parent mismatch")
        for e in matching(main, take=name):
            a, b = int(e["start"]), int(e["end"])
            for k in PRIMARY:
                need(sum(masks[k][a:b]) == int(e[k + "_kept"]), "per-event total")
                if k.endswith("E"):
                    need(
                        masks[k][a:b]
                        == (b"\x01" * (b - a) if int(e[k + "_accept"]) else masks["base"][a:b]),
                        "partial event",
                    )
        for k, v in (
            ("sole3", "sole5"),
            ("sole5", "sole8"),
            ("sole8", "unloaded_attach"),
            ("rms14", "fit_restricted"),
            ("peak14", "rms14"),
        ):
            need(all(i <= j for i, j in zip(masks[k], masks[v], strict=True)), "nested " + k)
    return grouped


def common_groups(data, keys):
    sets = defaultdict(list)
    for row in data:
        sets[tuple(row[k] for k in keys)].append(row)
    return sets


def interventions(r, masks):
    count = 0
    for folder in PANEL:
        meta = r[folder]
        spec = (
            ("source", "gravity", "linear", "lat20", "lat30", "lift25", "kink")
            if folder.endswith("arc")
            else (
                "source",
                "up40",
                "down40",
                "up60",
                "down60",
                "up80",
                "down80",
                "up170",
                "down170",
                "loft3",
                "loft12",
                "loft24",
            )
        )
        data = table(folder + "/trials")
        groups = common_groups(data, EVENT)
        need(
            len(data) == meta["trials"] == len(spec) * len(groups) and len(groups) == meta["events"],
            "lost pair",
        )
        rows = []
        for (take, a, b), group in groups.items():
            a, b = int(a), int(b)
            need(tuple(d["mode"] for d in group) == spec, "changed trial order")
            shared = all(int(d["physics"]) and int(d["same"]) for d in group)
            for d in group:
                u, v = int(d["core_start"]), int(d["core_end"])
                need(
                    a <= u < v <= b
                    and int(d["frames"]) == b - a
                    and int(d["interior"]) == v - u - 2 > 0,
                    "interior",
                )
                need(int(d["common"]) == shared and int(d["cases"]) == 1, "mismatched eligibility")
                for k in meta["methods"]:
                    full, added, frames, inner = [
                        int(d[k + "_" + field]) for field in ("full", "new", "add", "inner")
                    ]
                    need(
                        0 <= inner <= frames <= v - u
                        and inner <= v - u - 2
                        and added == (full and not int(d["base_full"])),
                        "trial scope",
                    )
                    if d["mode"] == "source":
                        y = masks[take][k]
                        base = masks[take]["base"]
                        need(
                            full == all(y[a:b])
                            and frames == sum(y[u:v]) - sum(base[u:v])
                            and inner == sum(y[u + 1 : v - 1]) - sum(base[u + 1 : v - 1]),
                            "trial source drift",
                        )
                for mode, flag in (
                    ("all", True),
                    ("stable", shared),
                    ("eligible", int(d["physics"])),
                    ("exposed", int(d["opportunity"])),
                ):
                    if flag:
                        rows.append(dict(d, scope=mode))
        check_sums(rows, table(folder + "/strata"), ("group", "mode", "scope"))
        check_sums(rows, table(folder + "/summary"), ("mode", "scope"))
        count += len(data)
    return count


def control_tables(r):
    folder = "run-phase-controls"
    meta = r[folder]
    pairs = table(folder + "/matched")
    scenes = table(folder + "/scenes")
    footprints = common_groups(pairs, ("fps", "air30", "first_mm", "speed", "sweep"))
    need(len(footprints) == meta["footprints"] == 380, "paired footprints")
    need(len(pairs) == meta["paired_controls"] and len(scenes) == meta["scene_controls"], "controls")
    for (fps, n, *_), group in footprints.items():
        profiles = {"gravity", "uniform", "lateral"} | (
            {"cancel45", "cancel75"} if int(n) > 1 else set()
        )
        need(
            len(group) == len(profiles) and {d["profile"] for d in group} == profiles,
            "missing paired control",
        )
        need(
            len({d["actual_mm"] for d in group}) == 1 and float(group[0]["actual_mm"]) > 0,
            "footprints differ",
        )
        for d in group:
            need(int(d["frames"]) == (int(n) + 1) * int(fps) // 30 - 1, "wrong sampling rate")
            need((d["profile"] == "gravity") == (int(d["special"]) == 0), "load target")
    for d in pairs + scenes:
        base = int(d["baseline"])
        for k in meta["methods"]:
            added = int(d[k + "_add"])
            need(
                0
                <= int(d[k + "_special"])
                <= min(added, int(d["special"]) - int(d["inherited_special"])),
                "special-frame exposure",
            )
            need(
                base + added <= int(d["frames"])
                and int(d[k + "_full"]) == (base + added == int(d["frames"])),
                "control totals",
            )
            need(
                int(d[k + "_new"]) == int(added > 0 and base + added == int(d["frames"])),
                "added clearance",
            )
    check_sums(pairs, table(folder + "/profiles"), ("fps", "clearance", "profile"))
    check_sums(scenes, table(folder + "/topology"), ("scene", "levels", "rise_mm"))
    noise = table(folder + "/noise")
    distinct(noise, ("profile", "air", "sigma_mm"))
    for d in noise:
        need(int(d["samples"]) == (4096 if float(d["sigma_mm"]) else 1), "simulation denominator")
        need(
            0
            <= int(d["curve8"])
            <= int(d["curve10"])
            <= int(d["curve12"])
            <= int(d["quadratic"])
            <= int(d["samples"]),
            "arc threshold nesting",
        )
    return len(pairs) + len(scenes)


def quality(r):
    folder = "run-quality"
    meta = r[folder]
    per = table(folder + "/by_take")
    agg = table(folder + "/summary")
    check_sums(per, agg, ("method",))
    base = dict((d["take"], d) for d in matching(table("run-phase/by_take"), method="base"))
    for row in per:
        origin = base[row["take"]]
        if row["method"] == "base":
            need(
                all(row[k] == origin[k] for k in ("kept", "clips", "short", "two_seconds")),
                "quality parent",
            )
        need(
            int(row["kept"]) == int(origin["kept"]) + int(row["added"]) - int(row["lost"]), "unpaired B"
        )
    trials = table(folder + "/trials")
    groups = common_groups(trials, ("take", "source_frame"))
    need(len(groups) == meta["events"], "quality positions")
    for group in groups.values():
        need([d["mode"] for d in group] == meta["modes"], "incomplete quality injection")
        for d in group:
            for method in meta["methods"]:
                need(
                    int(d[method + "_hit"])
                    == (int(d[method + "_cut"]) + int(d[method + "_frames"]) > 0),
                    "A metric",
                )
            need(
                int(d["augmented"]) == max(int(d["osc_target"]), int(d["base_hit"])),
                "hint mixed into hard decision",
            )
    check_sums(trials, table(folder + "/injections"), ("mode",))
    return len(trials)


def levels(r):
    folder = "run-level"
    meta = r[folder]
    per = table(folder + "/by_take")
    check_sums(per, table(folder + "/summary"), ("family", "method", "review"))
    need(len({row["take"] for row in per}) == meta["recordings"] == 21, "obstacle cohort")
    baseline = distinct(matching(per, review="none"), ("take", "method"))
    for row in per:
        original = baseline[row["take"], row["method"]]
        need(
            int(row["kept"]) + int(row["inherited_review"]) + int(row["extra_review"])
            == int(original["kept"]),
            "review overlay",
        )
    refs = table(folder + "/references")
    check_sums(refs, table(folder + "/risk"), ("family", "method", "reference"))
    for row in refs:
        need(
            int(row["new_after"]) <= int(row["new"])
            and int(row["new_after"])
            <= int(row["after"])
            <= int(row["inherited"]) + int(row["new"])
            <= int(row["denominator"]),
            "reference counts",
        )
    tests = table(folder + "/trials")
    cases = table(folder + "/controls")
    check_sums(tests, table(folder + "/interventions"), ("cohort", "rise_mm"))
    check_sums(cases, table(folder + "/topology"), ("case", "rise_mm"))
    groups = common_groups(tests, EVENT)
    need(
        len(groups) == meta["locations"] == 128
        and len(tests) == meta["trials"] == 704
        and len(cases) == meta["controls"],
        "level trials",
    )
    frozen = distinct(table("run-phase-step/trials"), (*EVENT, "mode"))
    for key, group in groups.items():
        initial = group[0]["cohort"] == "initial"
        offsets = (30, 40) if initial else (20, 30, 40, 60)
        need(
            [(int(row["rise_mm"]), row["direction"]) for row in group]
            == [(mm, side) for mm in offsets for side in ("up", "down")],
            "paired step contrast",
        )
        for d in group:
            for k in ("base", "fit_support", "rms_attach", "fit_attach", "unloaded_attach"):
                retained = int(d[k + "_in"])
                need(int(d[k + "_added"]) == retained - int(d["base_in"]), "inherited frames")
                if initial and d["rise_mm"] == "40":
                    parent = frozen[(*key, d["direction"] + "40")]
                    need(
                        parent[k + "_add"] == d[k + "_added"] and parent[k + "_full"] == d[k + "_full"],
                        "changed initial step",
                    )
                need(
                    0 <= int(d[k + "_all_added"]) <= int(d[k + "_all_kept"]) <= retained,
                    "nonmonotone review",
                )
    return len(tests) + len(cases)


def server(root, archive, masks):
    for folder in DIRS:
        lab = root / (folder + "-r1")
        verify(lab, public=True)
        need(
            digest(lab / "checksums.json") == digest(ROOT / folder / "checksums.json"),
            "server mismatch " + folder,
        )
    if not archive:
        return 0
    sys.path.insert(0, str(ROOT.parents[1]))
    from motionclean.bridge_report import validate
    from motionclean.inventory import load_arrays
    from motionclean.lafan import load, members
    from motionclean.run_balance import refine
    from motionclean.run_bound import risk_variants
    from motionclean.run_constraints import constraints
    from motionclean.run_flight import trace
    from motionclean.run_phase import solve
    from motionclean.run_quality import study_take

    data = validate(root)
    need(members(archive) == {k: v["member"] for k, v in data.items()}, "archive")
    total = 0
    for take in TAKES:
        record = data[take]
        m, _ = load(archive, record["member"])
        t = trace(m, load_arrays(root / "bridge-r1/masks" / (take + ".npz")))
        main, details, broad = solve(m, t)
        other, records = refine(m, t)
        more = risk_variants(t, other)
        extra = constraints(t, other, more)
        replay = {**main, **{"unfiltered_" + k: v for k, v in broad.items()}, **other, **more, **extra}
        need(set(replay) == set(masks[take]), "methods")
        for k, y in replay.items():
            need(y.tobytes() == bytes(masks[take][k]), take + " " + k)
            total += len(y)
        for label, ev in (("run-phase", details), ("run-balance", records)):
            expected = matching(table(label + "/events"), take=take)
            need(
                [{k: str(v) for k, v in dict(take=take, **r).items()} for r in ev] == expected,
                "event drift " + take,
            )
        scores, tests = study_take((archive, root, record))
        for name, rows in (("by_take", scores), ("trials", tests)):
            expected = matching(table("run-quality/" + name), take=take)
            need(
                [{k: str(v) for k, v in r.items()} for r in rows] == expected, take + " quality " + name
            )
        print(take, "verified", len(replay), "methods", len(tests), "quality comparisons", flush=True)
    return total


def evidence(runs=None, archive=None):
    r = provenance()
    masks = reconstruct()
    result = dict(
        takes=len(masks),
        methods=len(masks[TAKES[0]]),
        edits=interventions(r, masks),
        flight_and_scene_controls=control_tables(r),
        quality_comparisons=quality(r),
        height_controls=levels(r),
    )
    if runs:
        result["replayed_decisions"] = server(runs, archive, masks)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    if args.archive and not args.runs:
        p.error("use --runs with --archive")
    print(json.dumps(evidence(args.runs, args.archive), sort_keys=True))
