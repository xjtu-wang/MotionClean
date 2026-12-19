"""Recount gait-cycle decisions from source intervals, without the detector.

When --archive and --runs are supplied, also reimport the raw Run recordings
and verify every published frame decision computed from the unmodified takes.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

if __package__:
    from .check_joint import decode, internal, recount
    from .check_lafan import ROOT, digest, distinct, need, read, table, verify
    from .check_phase import clips
    from .check_run import TAKES, check_sums, matching
else:
    from check_joint import decode, internal, recount
    from check_lafan import ROOT, digest, distinct, need, read, table, verify
    from check_phase import clips
    from check_run import TAKES, check_sums, matching


GAIT = "run-gait"
SERIES = GAIT + "-series"
REPLAYS = tuple(
    GAIT + "-" + tag
    for tag in (
        "local",
        "bounds",
        "air",
        "level",
        "edge",
        "rim",
        "tilt",
        "pivot",
        "clearance",
        "joint",
        "model",
        "rigid",
        "reach",
        "change",
        "anchor",
        "end",
    )
)
SHAPES = (GAIT, GAIT + "-guard", GAIT + "-guard2", SERIES, *REPLAYS)
OBSERVATIONS = {
    "raw": "8ea489fc04ff8d91a26a4850f7844ccebc7206fb336e60025799c38f37d9da70",
    "ik": "c070fb611e37a8cba8b9fccc2783ee90cbeeb943fa30c8b7fdd04d9e155e9d79",
    "batch": "67e11ecd93b69a53e7c43e37d0fca2286426e1f2b9f92a9b068abd2ddbff1111",
    "single": "519ccd581d76127d622a8ac29f58bc6609838b888c6beb043b19655cfa1b29b6",
}
TRIALS = {
    GAIT + "-ik": 888,
    GAIT + "-ik2": 888,
    GAIT + "-batch": 2760,
    GAIT + "-batch2": 2760,
    GAIT + "-single2": 2760,
    SERIES + "-batch": 2760,
    SERIES + "-ik": 1776,
}
PRIMARY = ("base", "M", "P", "MP", "E", "ME", "PE", "MPE")


def provenance(name):
    path = ROOT / name
    manifest = verify(path, public=True)
    need(all(k == "receipt.json" or k.endswith(".csv") for k in manifest), "unexpected artifact")
    meta = read(path / "receipt.json")
    need(meta["authority"] == "review_only", "authority")
    if name == GAIT + "-crossfit":
        need(all(meta[k] == OBSERVATIONS[k] for k in ("batch", "raw")), "cross-fit provenance")
    elif name.endswith("-target") or name == GAIT + "-review":
        need(meta["parent"] == digest(ROOT / (GAIT + "-bounds") / "checksums.json"), "wrong selection")
    elif name in (
        GAIT + "-speed",
        GAIT + "-register",
        GAIT + "-stance",
        GAIT + "-clock",
        GAIT + "-moments",
        GAIT + "-sensitivity",
        GAIT + "-grade",
        GAIT + "-grade2",
        GAIT + "-ballistic",
    ):
        need(meta["parent"] == OBSERVATIONS["raw"], "speed archive")
    elif name.endswith(("-sole", "-check")):
        import hashlib

        sys.path.insert(0, str(ROOT.parents[1]))
        from motionclean.core import encode

        if name == GAIT + "-sole":
            from motionclean.gait_sole import trials
        elif name == GAIT + "-pivot-check":
            from motionclean.gait_pivot import trials
        elif name == GAIT + "-model-check":
            from motionclean.gait_mass_controls import trials
        elif name == GAIT + "-anchor-check":
            from motionclean.gait_incline import trials
        elif name in (GAIT + "-grade-check", GAIT + "-grade2-check"):
            from motionclean.gait_grade import trials
        elif name == GAIT + "-visibility-check":
            from motionclean.gait_visibility import trials
        elif name == GAIT + "-end-check":
            from motionclean.gait_truncation import trials
        elif name == GAIT + "-change-check":
            from motionclean.gait_change import trials
        elif name == GAIT + "-clock-check":
            from motionclean.gait_clock import trials
        elif name == GAIT + "-stance-check":
            from motionclean.gait_stance import trials
        elif name == GAIT + "-reach-check":
            from motionclean.gait_reach import trials
        elif name == GAIT + "-rigid-check":
            from motionclean.gait_rigid import trials
        elif name in (GAIT + "-clearance-check", GAIT + "-joint-check"):
            from motionclean.gait_clearance import trials
        else:
            from motionclean.gait_tilt import trials
        specs = list(trials())
        need(meta["cases"] == len(specs) * len(meta["arms"]), "foot geometry count")
        need(meta["parent"] == hashlib.sha256(encode(specs).encode()).hexdigest(), "foot geometry order")
    elif name.endswith("-contrast"):
        need(meta["cases"] == 2610 * len(meta["arms"]), "trial denominator")
    elif any(name == prefix or name.startswith(prefix + "-") for prefix in REPLAYS):
        panel = meta["panel"].split("-")[-1]
        need(meta.get("parent", meta.get("bank")) == OBSERVATIONS[panel], "observations changed")
    else:
        prior = "run-joint" if name in ("run-boundary", GAIT) else GAIT
        need(meta["parent"] == digest(ROOT / prior / "checksums.json"), "changed parent")
    joint = read(ROOT / "run-joint/receipt.json")
    need(meta["archive_sha256"] == joint["archive_sha256"], "source")
    if name in ("run-boundary", GAIT):
        need(meta["source"] == joint["source"], "prior release")
    return meta


def two(mask, cuts):
    full = bytearray(len(mask))
    for a, b in clips(mask, cuts):
        if b - a >= 61:
            full[a:b] = b"\1" * (b - a)
    return full


def check_lengths(before, after, cuts, expected):
    metrics = recount(before, after, cuts)
    # Separate new source samples from those that crossed the time cutoff.
    old = two(before, cuts)
    child = two(after, cuts)
    key = list(zip(before, after, old, child, strict=True))
    losses = sum(u and not v for _, _, u, v in key)
    metrics.update(
        new_now_two=sum(v and not a for a, _, _, v in key),
        old_short_now_two=sum(a and not u and v for a, _, u, v in key),
        lost_from_two=losses,
        direct_loss=sum(u and not b for _, b, u, _ in key),
        shortened=sum(u and b and not v for _, b, u, v in key),
        old_clips_now_two=sum(not old[a] and all(child[a:b]) for a, b in clips(before, cuts)),
    )
    for k, v in metrics.items():
        need(int(expected[k]) == v, expected["take"] + " " + expected["arm"] + " " + k)
    need(len(metrics) + 3 == len(expected), "unverified metrics")
    need(
        sum(child) == sum(old) + metrics["new_now_two"] + metrics["old_short_now_two"] - losses,
        "length balance",
    )


def apply(base, cuts, rows):
    y = base.copy()
    for r in rows:
        a, b = map(int, (r["start"], r["end"]))
        v = {"gain": 1, "loss": 0}[r["action"]]
        need(0 <= a < b <= len(base) and b - a == int(r["frames"]), "edit")
        need(not any(a < c < b for c in cuts), "span crosses a cut")
        need(y[a:b] == base[a:b] == bytes([1 - v]) * (b - a), "overlap or change in wrong direction")
        y[a:b] = bytes([v]) * (b - a)
    return y


def decode_panel(folder, before):
    provenance(folder)
    counts = table(folder + "/by_take")
    lookup = distinct(counts, ("take", "arm"))
    sums = table(folder + "/summary")
    check_sums(counts, sums, ("family", "arm"))
    if folder == GAIT:
        check_sums(
            table(folder + "/references"), table(folder + "/risk"), ("family", "arm", "reference")
        )
    else:
        check_sums(table(folder + "/risks"), table(folder + "/exposure"), ("family", "arm", "reference"))
    # Earlier sweeps store only reduced totals for auxiliary methods.
    # A full edit ledger exists for every method applied to both groups.
    family = "obstacles" if folder in REPLAYS else "run"
    arms = [row["arm"] for row in matching(sums, family=family)]
    need(arms, "unpopulated panel")
    edits = defaultdict(list)
    for row in table(folder + "/changes"):
        key = row["take"], row["arm"]
        need(key in lookup and key[0] in TAKES, "unrecognized edit")
        edits[key].append(row)
    results = {}
    for name in TAKES:
        old, cuts = before[name]
        initial = old["CJH"]
        if folder == GAIT:
            spans = matching(table(GAIT + "/baseline"), take=name)
            need(
                [(int(r["start"]), int(r["end"])) for r in spans] == list(clips(initial, cuts)),
                "wrong CJH",
            )
            need(
                set(int(r["frame"]) for r in matching(table(GAIT + "/cuts"), take=name)) == cuts - {0},
                "cuts",
            )
        views = {}
        for k in arms:
            y = apply(initial, cuts, edits[name, k])
            check_lengths(initial, y, cuts, lookup[name, k])
            views[k] = y
        need(
            views["original" if folder == SERIES or folder in REPLAYS else "base"] == initial,
            "changed comparator",
        )
        if folder == SERIES:
            for left, right in (
                ("signed", "union"),
                ("one", "union"),
                ("union", "union_near"),
                ("phase", "phase_near"),
                ("union", "union_no_heel"),
                ("union_all", "union"),
                ("chain2_all", "chain2"),
                ("chain3_all", "chain3"),
                ("phase_one", "phase"),
                ("phase", "phase_direct"),
            ):
                need(
                    not any(a and not b for a, b in zip(views[left], views[right])),
                    left + " escaped " + right,
                )
        results[name] = views
    return results


def cycle_check(joint, views):
    meta = provenance(GAIT)
    need(tuple(meta["arms"]) == PRIMARY, "factorial")
    cycles = table(GAIT + "/cycles")
    need(len(cycles) == meta["periods"] == 1555, "period selection")
    by_start = distinct(cycles, ("take", "start"))
    intervals = set()
    for r in cycles:
        k = r["take"]
        y = views[k]["base"]
        a, b, j, u, v, z = [
            int(r[f]) for f in ("start", "lift", "other", "other_lift", "end", "last_end")
        ]
        need(0 < a < b <= j < u <= v < z <= len(y), "malformed stride")
        need(not any(a <= cut < z for cut in joint[k][1]), "cycle crossing")
        need(sum(y[a:v]) == int(r["before"]), "evidence denominator")
        need(int(r["votes"]) == sum(int(r[f]) for f in meta["models"]), "model votes")
        if j > b:
            intervals.add((k, b, j))
        if v > u:
            intervals.add((k, u, v))
    for r in table(SERIES + "/sequences"):
        key = r["take"]
        series = [by_start[key, x] for x in r["parts"].split("+")]
        need(
            len(series) == int(r["cycles"])
            and series[0]["start"] == r["start"]
            and series[-1]["end"] == r["end"],
            "group extent",
        )
        need(
            all(p["side"] == q["side"] and p["end"] == q["start"] for p, q in zip(series, series[1:])),
            "group origin",
        )
        need(
            len(r["support"]) == len(meta["models"]) and r["support"].count("1") == int(r["votes"]),
            "cohort agreement",
        )
    seen = set()
    for r in table(GAIT + "/flights"):
        name = r["take"]
        a, b = int(r["start"]), int(r["end"])
        need((name, a, b) not in seen, "duplicate exchange")
        seen.add((name, a, b))
        for arm in PRIMARY:
            need(sum(views[name][arm][a:b]) == int(r[arm]), "replayed exchange")
    need(seen == intervals, "incomplete exchange ledger")
    for folder in (GAIT, SERIES):
        gaps = table(folder + "/gaps")
        for k in TAKES:
            actual = list(internal(views[k]["base"], joint[k][1]))
            records = matching(gaps, take=k, **({} if folder == GAIT else {"arm": "original"}))
            need(
                [(int(r["start"]), int(r["end"]), bool(int(r["cut"]))) for r in records] == actual,
                "missing original gap",
            )
    return len(cycles)


def validate_gaps(folder, joint, views):
    """Recount all small gaps and the exact one-rule counterfactual closures."""
    gaps = table(folder + "/gaps")
    detail = table(folder + "/ablations")
    check_sums(detail, table(folder + "/costs"), ("family", "arm", "omitted", "group"))
    arms = set(r["arm"] for r in gaps)
    need(arms == {r["arm"] for r in detail}, "gap arms")
    for name in TAKES:
        before = joint[name][0]["CJH"]
        cuts = joint[name][1]
        for arm in arms:
            chosen = views[name][arm]
            actual = list(internal(chosen, cuts))
            records = matching(gaps, take=name, arm=arm)
            need(len(records) == len(actual), "missing candidate gaps")
            counts = defaultdict(int)
            for i, (mark, (a, b, cut)) in enumerate(zip(records, actual, strict=True)):
                need(
                    (a, b, cut) == (int(mark["start"]), int(mark["end"]), bool(int(mark["cut"])))
                    and b - a == int(mark["frames"])
                    and i == int(mark["gap"]),
                    "misplaced gap",
                )
                need(
                    sum(before[a:b]) == int(mark["original"]) == b - a - int(mark["old_gap"]),
                    "original gap exposure",
                )
                labels = mark["tags"].split("+")
                need(len(set(labels)) == len(labels) == int(mark["reasons"]), "cause counts")
                need(mark["sole"] == ("multiple" if len(labels) > 1 else labels[0]), "single cause")
                if cut:
                    need(not mark["reopened"], "crossed cut")
                for item in mark["reopened"].split("+"):
                    if item:
                        counts[item] += 1
            for r in matching(detail, take=name, arm=arm):
                need(
                    counts.pop(r["omitted"], 0) == int(r["joined"]),
                    "leave-out did not reconnect expected gaps",
                )
            need(not counts, "unreplayed omission")
    check_sums(
        [
            dict(
                **r,
                gaps=1,
                inherited=int(r["old_gap"]),
                prior_kept=int(r["original"]),
                at_most_three=int(r["frames"]) <= 3,
            )
            for r in gaps
        ],
        table(folder + "/causes"),
        ("arm", "sole"),
    )
    return len(gaps)


def validate_controls(folder, count):
    """Independent arithmetic for disjoint rows and paired frame changes."""
    meta = provenance(folder)
    flat = (ROOT / folder / "trials.csv").exists()
    rows = table(folder + ("/trials" if flat else "/cases"))
    need(len(rows) == count, "missing trials " + folder)
    summary = table(folder + "/summary")
    simple = folder in TRIALS and not folder.startswith(SERIES)
    unit = "trials" if simple else "cases"
    ik = folder.endswith(("-ik", "-ik2"))
    if ik:
        keys = (
            ("panel", "kind", "value", "floor_mm")
            if simple
            else ("panel", "kind", "value", "gap_mm", "pitch_mm")
        )
    else:
        keys = ("group", "mode") if simple else ("mode",)
    for r in rows:
        r[unit] = 1
    check_sums(rows, summary, keys)
    for name, cols in (("by_rate", (*keys, "hz")), ("strata", ("group", "mode"))):
        if (ROOT / folder / (name + ".csv")).exists():
            check_sums(rows, table(folder + "/" + name), cols)
    if simple:
        return count
    names = [key.removesuffix("_kept") for key in summary[0] if key.endswith("_kept")]
    need("original" in names and len(names) > 1, "missing baseline")
    if "arms" in meta:
        need(set(names) == set(meta["arms"]), "missing arms")
    if not ik:
        distinct(rows, ("take", "group", "index", "mode"))
    for r in rows:
        frames = int(r["frames"])
        baseline = int(r["original_kept"])
        long = int(r["original_long"])
        prev = int(r["original_full"])
        need(frames > 0 and 0 <= long <= baseline <= frames, "invalid baseline")
        for name in names:

            def number(key):
                return int(r[name + "_" + key])

            kept = number("kept")
            need(
                0 <= number("gain") <= frames - baseline
                and 0 <= number("loss") <= baseline
                and baseline + number("gain") - number("loss") == kept,
                "paired frame ledger",
            )
            need(
                0 <= number("fresh") <= min(number("gain"), number("exposed"))
                and number("exposed") <= number("long") <= kept
                and number("long") - number("exposed") <= long,
                "long-span exposure",
            )
            need(
                number("full") in (0, 1)
                and number("new") == number("full") * (1 - prev)
                and (not number("full") or kept == frames),
                "complete encounter",
            )
            need(
                0 <= number("wrong_long") <= number("wrong") <= min(number("support"), int(r["wrong"]))
                and number("support") <= int(r["stance"]),
                "support plane exposure",
            )
    return count


def verify_contrast(folder):
    meta = provenance(folder)
    data = table(folder + "/cases")
    arms = tuple(meta["arms"])
    need(len(data) == 2610 * len(arms) and len(set(arms)) == len(arms), "control count")
    check_sums(data, table(folder + "/summary"), ("panel", "arm", "mode"))
    check_sums(data, table(folder + "/profiles"), ("panel", "arm", "kind", "profile", "hz"))
    check_sums(
        matching(data, panel="levels"), table(folder + "/levels"), ("arm", "profile", "mode", "rise_mm")
    )
    for i in range(0, len(data), len(arms)):
        rows = data[i : i + len(arms)]
        need(tuple(r["arm"] for r in rows) == arms, "misaligned controls")
        header = "panel kind hz stride airtime phase speed clearance rise_mm count fraction wave mode gap_mm profile core events stance transition".split()
        need(all(len({r[k] for r in rows}) == 1 for k in header), "different inputs")
        for r in rows:
            need(
                0 <= int(r["core_long"]) <= int(r["core_kept"]) <= int(r["core"]) <= int(r["n"]), "core"
            )
            need(0 <= int(r["linked"]) <= int(r["full"]) <= int(r["events"]), "events")
            need(0 <= int(r["cross_new"]) <= int(r["cross"]) <= int(r["transition"]), "crossing")
            need(int(r["wrong_long"]) <= int(r["wrong"]) <= int(r["mismatch"]), "plane")
    return len(data) // len(arms)


def verify_soles(name):
    meta = provenance(name)
    data = table(name + "/cases")
    arms = tuple(meta["arms"])
    ordered = ("hz", "width", "angle", "count", "phase")
    if name == GAIT + "-sole":
        scenario = ("rise",)
        tag = ("rise",)
    else:
        scenario = ("outside", "extra")
        tag = ("kind", "stratum")
    check_sums(data, table(name + "/summary"), ("hz", *tag, "arm"))
    check_sums(data, table(name + "/by_angle"), ("hz", tag[0], "angle", "arm"))
    need(len(data) == meta["cases"], "missing foot case")
    distinct(data, (*ordered, *scenario, "arm"))
    for i in range(0, len(data), len(arms)):
        cases = data[i : i + len(arms)]
        need(tuple(d["arm"] for d in cases) == arms, "unaligned foot controls")
        need(
            all(len({r[k] for r in cases}) == 1 for k in (*ordered, *scenario, "move")),
            "different stance",
        )
        for r in cases:
            need(0 <= int(r["moving_long"]) <= int(r["moving_kept"]) <= int(r["move"]), "mixed step")
            need(0 <= int(r["long"]) <= int(r["kept"]), "impossible duration")
        by_arm = {r["arm"]: r for r in cases}
        key = "landing" if tag == ("rise",) else "anchor16"
        for r in cases:
            need(
                int(by_arm[key]["long"]) - int(r["lost_long"]) + int(r["added_long"]) == int(r["long"]),
                "length delta",
            )
    return len(data) // len(arms)


def verify_triplets(name):
    """Repeat force and height checks on the paired, ordered observations."""
    meta = provenance(name)
    rows = table(name + "/cases")
    arms = tuple(meta["arms"])
    model = name == GAIT + "-model-check"
    rigid = name == GAIT + "-rigid-check"
    terrain = name == GAIT + "-pivot-check"
    if terrain:
        from motionclean.gait_pivot import FIELDS, trials
    elif model:
        from motionclean.gait_mass_controls import FIELDS, trials
    elif rigid:
        from motionclean.gait_rigid import FIELDS, trials
    else:
        from motionclean.gait_clearance import trials

        FIELDS = ("hz", "phase", "stride", "speed", "mm", "pattern")
    if model:
        for tbl, keys in (
            ("summary", ("model",)),
            ("qualified", ("positive", "disguised_load")),
            ("speeds", ("speed",)),
        ):
            check_sums(rows, table(name + "/" + tbl), ("fps", "scope", *keys, "arm"))
    else:
        check_sums(rows, table(name + "/summary"), ("hz", "kind" if terrain else "pattern", "arm"))
    if rigid:
        check_sums(rows, table(name + "/by_profile"), ("hz", "profile", "pattern", "arm"))
    elif not terrain and not model:
        check_sums(rows, table(name + "/by_height"), ("hz", "pattern", "mm", "arm"))
    need(len(rows) == meta["cases"], "incomplete inputs")
    for i, spec in enumerate(trials()):
        group = rows[i * len(arms) : (i + 1) * len(arms)]
        need(tuple(x["arm"] for x in group) == arms, "incomplete pair")
        for r in group:
            for k, v in zip(FIELDS, spec, strict=True):
                need(type(v)(r[k]) == v, "unpaired " + k)
            if model:
                need(0 <= int(r["long"]) <= int(r["kept"]) <= int(r["positions"]), "whole record")
                need(
                    int(r["positive"]) == (r["scope"] == "all" and not int(r["infeasible"])),
                    "support feasibility",
                )
                need(
                    int(r["revision"])
                    == (r["case_long"] == "1" and group[arms.index("joint_strict")]["case_long"] == "0"),
                    "switch",
                )
            elif terrain:
                need(
                    0 <= int(r["moving_long"]) <= int(r["moving_kept"]) <= int(r["move"]),
                    "level exposure",
                )
                need(
                    int(group[arms.index("relative")]["long"])
                    + int(r["added_long"])
                    - int(r["lost_long"])
                    == int(r["long"]),
                    "long exposure",
                )
            else:
                need(0 <= int(r["long"]) <= int(r["kept"]) <= int(r["frames"]), "exposure")
                need(int(r["full"]) == (r["kept"] == r["frames"]), "event success")
                need(int(r["full_long"]) == (r["long"] == r["frames"]), "long event success")
    return len(rows) // len(arms)


def check_plant(joint, rigid):
    """Velocity perturbations may move the plane. Decode each arm's own cuts."""
    import numpy as np

    if __package__:
        from .check_speed import band_map, intervals, long
    else:
        from check_speed import band_map, intervals, long

    source = GAIT + "-stance"
    receipt = provenance(source)
    rows = table(source + "/by_take")
    check_sums(rows, table(source + "/summary"), ("family", "arm"))
    check_sums(table(source + "/references"), table(source + "/risks"), ("family", "arm", "reference"))
    need(len(distinct(rows, ("take", "arm"))) == 21 * 4, "source coverage")
    observed = table(source + "/intervals")
    velocity = band_map(joint)
    for name in TAKES:
        n = len(joint[name][0]["CJH"])
        for arm in receipt["arms"]:
            (r,) = matching(rows, take=name, arm=arm)
            mask = {}
            pairs = {}
            for kind in ("level_cut", "accepted", "long", "sustained"):
                x = np.zeros(n, bool)
                pairs[kind] = []
                for span in matching(observed, take=name, arm=arm, kind=kind):
                    a, b = int(span["start"]), int(span["end"])
                    need(
                        0 <= a < b <= n and not x[a:b].any() and b - a == int(span["frames"]), "overlap"
                    )
                    x[a:b] = True
                    pairs[kind].append((a, b))
                mask[kind] = x
            cuts = set(np.flatnonzero(mask["level_cut"]).tolist())
            y = mask["accepted"]
            if arm == "base":
                need(y.tobytes() == bytes(rigid[name]["bounded_foot"]), "unmodified velocity differs")
                need(cuts - {0} == joint[name][1] - {0}, "wrong original levels")
                old = y
                baseline = long(y, cuts)
            if arm == "fixed":
                need(cuts - {0} == joint[name][1] - {0} and int(r["plane_change"]) == 0, "plane moved")
            extended = long(y, cuts)
            h = long(y & (velocity[name, "main"] >= 2), cuts)
            need(
                np.array_equal(extended, mask["long"]) and np.array_equal(h, mask["sustained"]),
                "long-speed mismatch",
            )
            for k in mask:
                need(intervals(mask[k], cuts) == pairs[k], "clip crossing or split")
            for key, value in dict(
                frames=n,
                kept=y.sum(),
                clips=len(pairs["accepted"]),
                short=sum(b - a <= 30 for a, b in pairs["accepted"]),
                two_seconds=extended.sum(),
                sustained=h.sum(),
                added=(extended & ~baseline).sum(),
                lost=(baseline & ~extended).sum(),
                gain=(y & ~old).sum(),
                loss=(old & ~y).sum(),
            ).items():
                need(int(r[key]) == int(value), f"stance {name} {arm} {key}")
    from motionclean import gait_change, gait_reach, gait_stance

    total = 0
    for name, lib, keys in (
        (
            GAIT + "-change-check",
            gait_change,
            (("summary", ("hz", "arm")), ("by_height", ("hz", "mm", "arm"))),
        ),
        (
            GAIT + "-stance-check",
            gait_stance,
            (
                ("summary", ("hz", "steep", "case", "arm")),
                ("by_level", ("hz", "steep", "case", "mm", "arm")),
            ),
        ),
        (
            GAIT + "-reach-check",
            gait_reach,
            (
                ("summary", ("case", "mm", "refit", "arm")),
                ("by_duration", ("case", "hz", "mm", "hold", "refit", "arm")),
            ),
        ),
    ):
        meta = provenance(name)
        arms = tuple(meta["arms"])
        need(arms == lib.ARMS, "mismatched arms")
        rows = table(name + "/cases")
        need(len(rows) == meta["cases"], "expected trial count")
        for file, key in keys:
            check_sums(rows, table(name + "/" + file), key)
        for i, spec in enumerate(lib.trials()):
            group = rows[len(arms) * i : len(arms) * (i + 1)]
            need(tuple(x["arm"] for x in group) == arms, "unpaired trial")
            base = (
                "base" if lib == gait_stance else ("propagate" if lib == gait_change else "bounded_foot")
            )
            ref = group[arms.index(base)]
            for r in group:
                for k, v in zip(lib.FIELDS, spec, strict=True):
                    need(
                        (r[k] == v if isinstance(v, str) else float(r[k]) == float(v)),
                        "stance design " + k,
                    )
                key = "long" if lib != gait_reach else "two_seconds"
                need(int(ref[key]) + int(r["new"]) - int(r["lost"]) == int(r[key]), "duration tradeoff")
                if lib == gait_stance:
                    need(
                        0 <= int(r["exposed"]) <= int(r["accepted"]) <= int(r["frames"]),
                        "flight coverage",
                    )
                    need(int(r["entire_long"]) <= int(r["entire"]) <= int(r["events"]), "flight counts")
                elif lib == gait_change:
                    need(int(r["affected"]) == int(r["high"]) + int(r["deep"]), "contradiction sum")
                    need(int(r["affected_long"]) <= int(r["affected"]) <= int(r["unsafe"]), "transition")
                    need(int(r["measured"]) + int(r["unknown"]) == int(r["frames"]), "coverage")
                else:
                    need(0 <= int(r["long"]) <= int(r["accepted"]) <= int(r["zone"]), "support samples")
                    need(
                        int(r["above3_long"]) <= int(r["above3_kept"]) <= int(r["above3"]),
                        "support bound",
                    )
                    if arms.index(r["arm"]) > arms.index(base):
                        need(
                            not int(r["new"]) and int(r["kept"]) <= int(ref["kept"]),
                            "non-subtractive bound",
                        )
            total += 1
    return total


def reimport(runs, archive, panels, joint):
    """Recompute from the archive without copying stored model predictions."""
    import numpy as np

    sys.path.insert(0, str(ROOT.parents[1]))
    from motionclean.gait_bank import capture, check, inputs
    from motionclean.gait_clearance import evaluate as low
    from motionclean.gait_consistency import assess
    from motionclean.gait_impact import pitch_ratio
    from motionclean.gait_pivot import compare
    from motionclean.gait_rim import axes, evaluate
    from motionclean.gait_sequence_study import sample
    from motionclean.gait_study import acquire, records
    from motionclean.gait_tilt import review
    from motionclean.inventory import load_arrays
    from motionclean.lafan import load, members
    from motionclean.run_flight import trace
    from motionclean.run_gait import plan
    from motionclean.run_gait_report import attempts

    for tag, checksum in OBSERVATIONS.items():
        folder = runs / ("run-gait-bank-" + tag + "-r1")
        need(digest(folder / "checksums.json") == checksum, "bank receipt " + tag)
        check(folder)
    data = records(archive, runs)
    need(members(archive) == {k: r["member"] for k, r in data.items()}, "source archive mismatch")
    checked = 0
    for name in TAKES:
        m, _ = load(archive, data[name]["member"])
        need(m.take == name and m.sha256 == data[name]["sha256"], "recording hash")
        t = trace(m, load_arrays(runs / "bridge-r1" / "masks" / (name + ".npz")))
        s = plan(m, t)
        before, cuts = joint[name]
        need(set(np.flatnonzero(t.cuts)) - {0} == cuts - {0}, "source cut or level changed")
        need(np.array_equal(s.masks["base"], np.asarray(before["CJH"], bool)), "original differs")
        original = dict(attempts(s))
        guard = acquire(t, s)[0]
        seq = sample(m, t, s)[0]
        z, _, w, local, derived = inputs(capture(m, t, s)[0])
        # Use the same motion-derived measurements and an intact new schedule.
        d = assess(z, s, w, local, derived, pitch_ratio(m))
        obs = axes(m)
        evaluate(z, s, w, d, derived["tracks"], obs)
        review(z, s, d, obs)
        compare(z, s, d, obs)
        low(z, s, d, derived["tracks"], joint=True)
        from motionclean.gait_mass_controls import variants
        from motionclean.gait_rigid import evaluate as rigid

        variants(z, s, d, derived["tracks"], record=True)
        rigid(z, s, d, obs, derived["tracks"])
        from motionclean.gait_reach import evaluate as reach

        reach(z, s, d, obs, derived["tracks"])
        from motionclean.gait_change import evaluate as edge

        edge(z, s, d)
        from motionclean.gait_anchor import evaluate as anchored
        from motionclean.gait_anchor import pose
        from motionclean.gait_truncation import evaluate as check_end

        geometry = pose(m)
        anchored(z, s, d, obs, derived["tracks"], geometry)
        check_end(z, s, d, obs, derived["tracks"], geometry)
        for folder, items in panels.items():
            if folder == GAIT:
                actual = original
            elif folder in (GAIT + "-guard", GAIT + "-guard2"):
                actual = guard
            elif folder == SERIES:
                actual = seq
            else:
                actual = d.masks
            for key, mask in items[name].items():
                need(
                    np.array_equal(actual[key], np.asarray(mask, bool)),
                    f"unmatched {folder} {name} {key}",
                )
                checked += len(mask)
    return checked


def proof(runs=None, archive=None):
    joint = decode()
    panels = {k: decode_panel(k, joint) for k in SHAPES}
    cycles = cycle_check(joint, panels[GAIT])
    gaps = sum(validate_gaps(k, joint, panels[k]) for k in REPLAYS)
    n = 0
    for take in TAKES:
        for items in panels.values():
            n += sum(map(len, items[take].values()))
        for f, g, key in (
            (GAIT, GAIT + "-guard", "P"),
            (GAIT, SERIES, "MPE"),
            (SERIES, GAIT + "-local", "phase"),
            (GAIT + "-local", GAIT + "-bounds", "selected"),
            (GAIT + "-bounds", GAIT + "-air", "bounded"),
            (GAIT + "-air", GAIT + "-level", "air"),
            (GAIT + "-level", GAIT + "-edge", "landing"),
            (GAIT + "-edge", GAIT + "-rim", "anchor16"),
            (GAIT + "-rim", GAIT + "-tilt", "rim_guard"),
            (GAIT + "-tilt", GAIT + "-pivot", "relative"),
            (GAIT + "-pivot", GAIT + "-clearance", "moving"),
            (GAIT + "-clearance", GAIT + "-joint", "clearance"),
            (GAIT + "-joint", GAIT + "-model", "joint_strict"),
            (GAIT + "-joint", GAIT + "-rigid", "joint_strict"),
            (GAIT + "-rigid", GAIT + "-reach", "bounded_foot"),
            (GAIT + "-reach", GAIT + "-change", "propagate"),
            (GAIT + "-change", GAIT + "-anchor", "settled"),
            (GAIT + "-anchor", GAIT + "-end", "bracketed_low"),
        ):
            need(panels[f][take][key] == panels[g][take][key], "reference changed " + key)
    counts = dict(TRIALS)
    for folder in REPLAYS:
        counts[folder + "-ik"] = 2662
        counts[folder + "-batch"] = 4200
        if folder not in (GAIT + "-level", GAIT + "-local"):
            counts[folder + "-single"] = 4200
    counts[GAIT + "-target"] = 3024
    counts[GAIT + "-rim-target"] = 3024
    cases = sum(validate_controls(name, count) for name, count in counts.items())
    extra = (
        "crossfit",
        "review",
        "boundary",
        "boundary2",
        "probes",
        "probes2",
        "shock",
        "speed",
        "register",
        "clock",
        "clock-check",
        "moments",
        "sensitivity",
        "anchor-check",
        "end-check",
        "visibility-check",
        "grade",
        "grade-check",
        "grade2",
        "grade2-check",
    )
    for tag in extra:
        provenance(GAIT + "-" + tag)
    provenance("run-boundary")
    additional = sum(verify_contrast(GAIT + k) for k in ("-contrast", "-edge-contrast", "-rim-contrast"))
    fresh = 0
    if archive is not None or runs is not None:
        need(archive is not None and runs is not None, "provide --runs and --archive together")
        fresh = reimport(runs, archive, panels, joint)
        need(n == fresh, "missing decisions")
    return dict(
        complete_cycles=cycles,
        source_decisions=n,
        reimported=fresh,
        attributed_gaps=gaps,
        paired_cases=cases,
        additional_contrasts=additional,
        stance_and_height=sum(
            verify_triplets(GAIT + "-" + k + "-check")
            for k in ("pivot", "clearance", "joint", "model", "rigid")
        ),
        plant_pairs=check_plant(joint, panels[GAIT + "-rigid"]),
        sole_pairs=sum(verify_soles(GAIT + k) for k in ("-sole", "-rim-sole")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path)
    p.add_argument("--archive", type=Path)
    args = p.parse_args()
    print(json.dumps(proof(args.runs, args.archive), indent=2))
