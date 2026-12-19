"""Reconcile joint Run ablations, independent of the scoring implementation.

With --runs/--archive also replay every decision from the 21 source takes.
No poses, releases or training indexes are written.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__:
    from .check_lafan import ROOT, digest, distinct, need, read, table, verify
    from .check_phase import clips, reconstruct
    from .check_run import TAKES, check_sums, matching
else:
    from check_lafan import ROOT, digest, distinct, need, read, table, verify
    from check_phase import clips, reconstruct
    from check_run import TAKES, check_sums, matching

JOINT = "run-joint"
TRIALS = JOINT + "-trials"
CONTROLS = JOINT + "-controls"
NAMES = (JOINT, CONTROLS, TRIALS)
ARMS = ("base", "C", "J", "CJ", "H", "CH", "JH", "CJH")


def provenance():
    info = {}
    parent = read(ROOT / "bridge/receipt.json")
    for k in NAMES:
        folder = ROOT / k
        manifest = verify(folder, public=True)
        need(all(x.endswith(".csv") or x == "receipt.json" for x in manifest), "unplanned payload")
        r = read(folder / "receipt.json")
        need(r["authority"] == "review_only", "not a training export")
        need(all(r[n] == parent[n] for n in ("source", "archive_sha256")), "source chain")
        if k != TRIALS:
            need(r["parent"] == digest(ROOT / "run-phase-controls/checksums.json"), "parent fingerprint")
        else:
            lookup = {"arc": "run-phase-arc", "step": "run-phase-step", "selected": JOINT}
            need(
                r["parents"] == {a: digest(ROOT / b / "checksums.json") for a, b in lookup.items()},
                "trial lineage",
            )
        info[k] = r
    need(tuple(info[JOINT]["arms"]) == ARMS, "missing arm")
    return info


def internal(y, cuts):
    pieces = list(clips(y, cuts))
    for (_, a), (b, _) in zip(pieces, pieces[1:]):
        yield a, b, any(i in cuts for i in range(a, b + 1))


def recount(base, y, cuts):
    """Sweep the two interval lists and verify their overlap graph independently."""
    before = list(clips(base, cuts))
    after = list(clips(y, cuts))
    lengths = [b - a for a, b in after]
    i = 0
    overlap = Counter()
    islands = []
    merges = 0
    for a, b in after:
        while i < len(before) and before[i][1] <= a:
            i += 1
        j = i
        while j < len(before) and before[j][0] < b:
            overlap[j] += 1
            j += 1
        if j == i:
            islands.append(b - a)
        else:
            merges += j - i - 1
    complete = []
    incomplete = []
    for a, b, boundary in internal(base, cuts):
        if not boundary and all(y[a - 1 : b + 1]):
            complete.append(b - a)
        elif any(y[a:b]):
            incomplete.append(sum(y[a:b]))
    split = sum(v - 1 for v in overlap.values())
    gone = len(before) - len(overlap)
    need(len(after) == len(before) + split + len(islands) - gone - merges, "graph mismatch")
    # dt=0.033333, so the elapsed one/two second boundaries are at 31/61 frames.
    return dict(
        takes=1,
        frames=len(y),
        kept=sum(y),
        clips=len(after),
        empty=int(not after),
        single=lengths.count(1),
        tiny=sum(n <= 3 for n in lengths),
        short=sum(n <= 30 for n in lengths),
        short_frames=sum(n for n in lengths if n <= 30),
        under_30=sum(n < 30 for n in lengths),
        **{"at_least_" + str(z): sum(n for n in lengths if n >= z) for z in (30, 60, 90, 150)},
        two_second_clips=sum(n > 60 for n in lengths),
        two_seconds=sum(n for n in lengths if n > 60),
        gain=sum(1 for a, b in zip(base, y, strict=True) if b and not a),
        loss=sum(1 for a, b in zip(base, y, strict=True) if a and not b),
        joined=len(complete),
        join_frames=sum(complete),
        partial=len(incomplete),
        part_frames=sum(incomplete),
        islands=len(islands),
        island_frames=sum(islands),
        splits=split,
        vanished=gone,
        merges=merges,
    )


def decode():
    verify(ROOT / JOINT, public=True)
    previous = reconstruct()
    records = table(JOINT + "/by_take")
    summary = table(JOINT + "/summary")
    refs = table(JOINT + "/references")
    check_sums(records, summary, ("family", "arm"))
    check_sums(refs, table(JOINT + "/risk"), ("family", "arm", "reference"))
    for r in refs:
        need(
            int(r["kept"]) == int(r["baseline"]) + int(r["gain"]) - int(r["loss"]) <= int(r["frames"]),
            "reference counts",
        )
    idx = distinct(records, ("take", "arm"))
    arms = [r["arm"] for r in matching(summary, family="run")]
    spans = table("run/spans")
    changes = defaultdict(list)
    for r in table(JOINT + "/changes"):
        key = r["take"], r["arm"]
        need(key in idx, "orphan change")
        changes[key].append(r)
    gaps = table(JOINT + "/gaps")
    events = table(JOINT + "/events")
    need(len(events) == 1665 and len(idx) == 4 * len(arms) + 17 * len(ARMS), "cohort")
    decisions = {}
    for name in TAKES:
        base = previous[name]["rms_attach"]
        cuts = {int(r["start"]) for r in matching(spans, take=name, cut=1)}
        masks = {}
        for k in arms:
            y = base.copy()
            for row in changes[name, k]:
                a, b = int(row["start"]), int(row["end"])
                need(0 <= a < b <= len(y) and b - a == int(row["frames"]), "edit range")
                need(not any(z in cuts for z in range(a + 1, b)), "change crosses cut")
                value = {"gain": 1, "loss": 0}[row["action"]]
                need(
                    all(u == 1 - value for u in y[a:b]) and y[a:b] == base[a:b],
                    "overlap or cancellation",
                )
                y[a:b] = bytes([value]) * (b - a)
            metrics = recount(base, y, cuts)
            need(all(int(idx[name, k][q]) == v for q, v in metrics.items()), "tallies " + name + " " + k)
            need(len(metrics) + 3 == len(idx[name, k]), "unchecked statistic")
            masks[k] = y
        need(
            masks["base"] == base
            and masks["CJ"] == masks["joint_050"]
            and masks["J"] == masks["joint_zero"],
            "failed anchor",
        )
        # H is subtractive. For a newly accepted sample H is only observable
        # in an arm which would keep it. Every shared sample must agree.
        for i in range(len(base)):
            decisions_here = {
                masks[x][i] for x, y in zip(ARMS[4:], ARMS[:4], strict=True) if masks[y][i]
            }
            need(
                len(decisions_here) <= 1
                and all(masks[x][i] <= masks[y][i] for x, y in zip(ARMS[4:], ARMS[:4], strict=True)),
                "height interference",
            )
        for k in ("base", "CJH"):
            gs = matching(gaps, take=name, arm=k)
            for j, ((a, b, cut), g) in enumerate(zip(internal(masks[k], cuts), gs, strict=True)):
                need(
                    [j, a, b, b - a, int(cut)]
                    == [int(g[q]) for q in ("gap", "start", "end", "frames", "cut")],
                    "missing break",
                )
                need(
                    g["cause"] == g["reasons"].split("+")[0]
                    and int(g["empty"]) + int(g["supported"]) == b - a,
                    "gap causes",
                )
                for x in ARMS:
                    check = int(not cut and all(masks[x][a - 1 : b + 1]))
                    need(
                        check == int(g[x + "_joined"]) and sum(masks[x][a:b]) == int(g[x + "_kept"]),
                        "gap replay",
                    )
        results = {k: base.copy() for k in ("C", "J", "CJ", "time_grid", "time_shift")}
        for r in matching(events, take=name):
            a, b = int(r["start"]), int(r["end"])
            need(int(r["parent_kept"]) == sum(base[a:b]) and b - a == int(r["frames"]), "event replay")
            need((r["first"] == "pass") == bool(int(r["original_pass"])), "changed first reason")
            need(int(r["CJ_pass"]) == int(r["time_grid"]) * int(r["time_shift"]), "joint agreement")
            for x, y in results.items():
                if int(r[x if x.startswith("time_") else x + "_pass"]):
                    need(
                        int(r["prior"])
                        and not cuts.intersection(range(a, b + 1))
                        and base[a - 1]
                        and base[b],
                        "flanks",
                    )
                    y[a:b] = bytes([1]) * (b - a)
        need(all(y == masks[x] for x, y in results.items()), "partial additions")
        decisions[name] = (masks, cuts)
    by_reason = [
        dict(
            arm=r["arm"],
            cause=r["cause"],
            gaps=1,
            frames=r["frames"],
            multiple=r["multiple"],
            no_high=r["no_high"],
            sg_edge=int(int(r["sg_contact"]) > 0),
            **{k + "_joined": r[k + "_joined"] for k in ARMS},
        )
        for r in gaps
    ]
    check_sums(by_reason, table(JOINT + "/reasons"), ("arm", "cause"))
    return decisions


def frame_ledger(row, methods):
    n = int(row.get("core", row["frames"]))
    before = int(row["base_kept"])
    n_all = int(row["frames"])
    base_full = int(row["base_full"])
    risk = int(row["special"])
    for k in methods:
        y, plus, minus, hits, exposure, full, new = (
            int(row[k + "_" + field])
            for field in ("kept", "add", "lost", "special", "exposure", "full", "new")
        )
        need(0 <= y == before + plus - minus <= n <= n_all, "frame reconciliation")
        need(0 <= minus <= before and 0 <= plus <= n - before, "delta sizes")
        need(0 <= exposure <= hits <= min(risk, y) and exposure <= plus, "risk denominator")
        need(0 <= int(row["base_special"]) + exposure - hits <= minus, "risk changes")
        need(new == int(full and not base_full) and full in (0, 1), "new vs inherited")
        need((y == n or not full) and (n != n_all or int(y == n) == full), "full vs partial")


def controls(receipt, masks):
    files = {k: table(CONTROLS + "/" + k) for k in receipt["rows"]}
    need({k: len(v) for k, v in files.items()} == receipt["rows"], "size mismatch")
    for src, total, keys in (
        ("flight", "rates", ("test", "fps", "profile")),
        ("paired", "pairs", ("fps", "clearance", "profile")),
        ("level", "levels", ("case", "levels", "rise_mm")),
        ("model", "models", ("model",)),
    ):
        check_sums(files[src], files[total], keys)
        if src != "model":
            for r in files[src]:
                frame_ledger(r, receipt["methods"] if src == "flight" else ARMS)
    distinct(files["flight"], ("test", "fps", "n", "speed", "gap_mm", "width", "profile"))
    distinct(files["level"], ("case", "fps", "levels", "direction", "rise_mm", "step"))
    previous = table("run-phase-controls/matched")
    for f, r in zip(previous, files["paired"], strict=True):
        need(
            all(
                f[k] == r[k]
                for k in (
                    "fps",
                    "air30",
                    "first_mm",
                    "speed",
                    "sweep",
                    "clearance",
                    "profile",
                    "frames",
                    "special",
                )
            ),
            "unpaired flight",
        )
        need(
            f["rms_attach_full"] == r["base_full"]
            and int(f["baseline"]) + int(f["rms_attach_add"]) == int(r["base_kept"]),
            "changed flight parent",
        )
    original = matching(files["flight"], test="initial", profile="gravity", fps=30)
    need(
        Counter(r["cause"] for r in original) == {"pass": 36, "flank": 12, "terrain": 12},
        "60 example attribution",
    )
    for key, passed in (("initial", 36), ("brake", 48), ("swing", 48), ("both", 60)):
        subset = matching(files["flight"], test=key, profile="gravity", fps=30)
        need(
            len(subset) == 60 and sum(int(q["base_full"]) for q in subset) == passed, "placement replay"
        )
    for row in files["noise"]:
        n = int(row["draws"])
        need(n == (receipt["draws"] if float(row["sigma_mm"]) > 0 else 1), "draw count")
        need(
            0 <= int(row["raw"]) <= n
            and 0 <= int(row["calibrated_and_net"]) <= int(row["calibrated"]) <= n,
            "noise scale",
        )
        need(0 <= int(row["known_and_net"]) <= int(row["known_sigma"]) <= n, "oracle scale")
    for take in TAKES:
        data, cuts = masks[take]
        ref = data["CJ"]
        names = ("reference", "mass_a", "mass_b", "centers", "extended", "combined")
        votes = {k: data["base"].copy() for k in (*names, "all", "majority", "any")}
        for z in matching(files["votes"], take=take):
            i, j = int(z["start"]), int(z["end"])
            v = sum(int(z[k]) for k in names)
            need(v == int(z["votes"]), "vote mismatch")
            for k, y in votes.items():
                if {"all": v == 6, "majority": v > 3, "any": v > 0}.get(k, z.get(k) == "1"):
                    y[i:j] = bytes([1]) * (j - i)
        need(votes["reference"] == ref, "inconsistent reference")
        for r in matching(files["model"], take=take):
            y = votes[r["model"]]
            count = recount(data["base"], y, cuts)
            count["lost_reference"] = sum(a > b for a, b in zip(ref, y, strict=True))
            count["added_reference"] = sum(a < b for a, b in zip(ref, y, strict=True))
            need(all(int(r[k]) == v for k, v in count.items()), "model sensitivity")
    return sum(len(files[k]) for k in ("paired", "flight", "level"))


def trials(receipt):
    rows = table(TRIALS + "/trials")
    distinct(rows, ("panel", "take", "start", "end", "mode"))
    check_sums(rows, table(TRIALS + "/summary"), ("panel", "mode"))
    check_sums(rows, table(TRIALS + "/strata"), ("panel", "group", "mode"))
    check_sums(matching(rows, stable=1), table(TRIALS + "/stable"), ("panel", "mode"))
    need(len(rows) == receipt["rows"] == receipt["edits"] + receipt["positions"], "rescan count")
    events = table(JOINT + "/events")
    gained = {
        (r["take"], r["start"], r["end"]): r
        for r in events
        if r["parent_kept"] != r["frames"] and any(r[k + "_pass"] == "1" for k in ("C", "J", "CJ"))
    }
    panel = Counter(r["panel"] for r in rows if r["mode"] == "source")
    need(
        panel == dict(arc=96, step=80, extra=48, selected=len(gained))
        and panel.total() == receipt["positions"],
        "selection mismatch",
    )
    expected = {}
    for p in ("arc", "step"):
        for r in table("run-phase-" + p + "/trials"):
            expected[p, r["take"], r["start"], r["mode"]] = r
    for r in rows:
        frame_ledger(r, receipt["methods"])
        a, u, v, b = [int(r[k]) for k in ("start", "core_start", "core_end", "end")]
        need(a <= u < v <= b and v - u == int(r["core"]) and b - a == int(r["frames"]), "trial interval")
        if r["stable"] == "1":
            need(
                all(r[k] == "1" for k in ("clear", "unoccupied", "aligned", "gate")) and r["cut"] == "0",
                "stable scope",
            )
        p = r["panel"]
        if p == "selected" and r["mode"] == "source":
            ref = gained.pop((r["take"], r["start"], r["end"]))
            need(
                r["base_kept"] == ref["parent_kept"]
                and all(r[k + "_full"] == ref[k + "_pass"] for k in ("C", "J", "CJ")),
                "wrong selected position",
            )
        old = expected.pop((p, r["take"], r["start"], r["mode"]), None)
        if old:
            need(
                r["base_full"] == old["rms_attach_full"]
                and int(r["base_kept"]) == int(r["original"]) + int(old["rms_attach_add"]),
                "rescan parent drift",
            )
    need(not expected and not gained, "omitted rescan")
    return len(rows)


def server(root, archive, decoded):
    for name in NAMES:
        data = root / (name + "-r1")
        verify(data, public=True)
        need(
            digest(data / "checksums.json") == digest(ROOT / name / "checksums.json"),
            "server mismatch " + name,
        )
    if not archive:
        return 0
    sys.path.insert(0, str(ROOT.parents[1]))
    from motionclean.bridge_report import validate
    from motionclean.lafan import members
    from motionclean.lafan_report import read_refs
    from motionclean.run_joint_report import recorded_source, take

    records = validate(root)
    need(members(archive) == {n: r["member"] for n, r in records.items()}, "source changed")
    parent = recorded_source(root)
    refs = read_refs(ROOT, records)
    expected = defaultdict(list)
    for label in ("by_take", "changes", "references", "events", "gaps"):
        for row in table(JOINT + "/" + label):
            expected[row["take"], label].append(row)
    n = 0
    for name, r in records.items():
        if r["family"] not in ("run", "obstacles"):
            continue
        rows = defaultdict(list)
        for category, row in take((archive, root, r, refs[name], parent)):
            rows[category].append({k: str(v) for k, v in row.items()})
        for kind, data in rows.items():
            need(expected.pop((name, kind)) == data, "replay mismatch " + name + " " + kind)
        n += sum(int(q["frames"]) for q in rows["by_take"])
        if name in decoded:
            need(len(rows["by_take"]) == len(decoded[name][0]), "arm count")
    need(not expected, "missing server records")
    return n


def evidence(runs=None, archive=None):
    info = provenance()
    decoded = decode()
    result = dict(
        original_takes=len(decoded),
        methods=len(decoded[TAKES[0]][0]),
        gaps=len(table(JOINT + "/gaps")),
        controls=controls(info[CONTROLS], decoded),
        trials=trials(info[TRIALS]),
    )
    if runs:
        result["replayed"] = server(runs, archive, decoded)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive and not args.runs:
        parser.error("--archive requires --runs")
    print(json.dumps(evidence(args.runs, args.archive), sort_keys=True))
