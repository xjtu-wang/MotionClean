"""Conditional duration opportunity on the frozen bridge review list.

A unit is a whole gap requiring an independent contact decision. A selected
case has no authority to change any parent mask. The objective describes the
opportunity *if* every selected gap can be independently confirmed. It is
separate from any training window, geometric assessment or expected accuracy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path

if __package__:
    from .check_bridge import ROOT, evidence, need, table
else:
    from check_bridge import ROOT, evidence, need, table

THRESHOLD = 61  # 60 source frames at 0.033333 seconds are shorter than 2 s.
BUDGETS = (10, 25, 50, 100, 200, 300)
DT = 0.033333
OUT = ROOT / "bridge-budget"


def chains(rows):
    """Split on a different source or anything except the same strict flank."""
    parts = []
    prior = None
    for i, row in enumerate(rows):
        name, a, b = row["take"], row["start"], row["end"]
        left, right = row["left"], row["right"]
        need(a >= left > 0 and b > a and right > 0 and row["frames"] == b - a, "invalid gap")
        here = (name, a - left, a)
        if prior != here:
            if prior is not None:
                need(name > prior[0] or (name == prior[0] and here[1] >= prior[2]), "overlap or order")
            parts.append([])
        parts[-1].append(i)
        prior = (name, b, b + right)
    return parts


def coverage(length):
    return length if length >= THRESHOLD else 0


def increment(left, width, right):
    return coverage(left + width + right) - coverage(left) - coverage(right)


def advance(row, length):
    """Contribution of adding a link to the open interval ending immediately before it."""
    return increment(length, row["frames"], row["right"])


def solve(rows, parts):
    """Exact dynamic program over chain edges and number of reviews.

    The only relevant history is the length on the left. Once the open
    interval qualifies, its actual length cancels in the next increment.
    Ties favor the earliest source keys. No risk, contact or control label
    participates in the objective.
    """
    best = {0: (0, 0)}
    n = len(rows)
    for group in parts:
        length = min(THRESHOLD, rows[group[0]]["left"])
        state = {(k, length): pair for k, pair in best.items()}
        for i in group:
            row = rows[i]
            right, bit = row["right"], 1 << (n - 1 - i)
            nxt = {}
            for (k, d), (gain, selection) in state.items():
                no = k, min(THRESHOLD, right)
                nxt[no] = max(nxt.get(no, (-1, 0)), (gain, selection))
                yes = k + 1, min(THRESHOLD, d + row["frames"] + right)
                value = gain + advance(row, d), selection | bit
                nxt[yes] = max(nxt.get(yes, (-1, 0)), value)
            state = nxt
        best = {}
        for (k, _), pair in state.items():
            best[k] = max(best.get(k, (-1, 0)), pair)
    return best


def selected_ids(n, mask):
    return {i for i in range(n) if mask & (1 << (n - 1 - i))}


def blocks(parts, selected):
    """Contiguous sets of jointly considered decisions on one recording."""
    for group in parts:
        active = []
        for i in group:
            if i in selected:
                active.append(i)
            elif active:
                yield active
                active = []
        if active:
            yield active


def benefit(rows, block):
    if not block:
        return 0
    first, last = rows[block[0]], rows[block[-1]]
    combined = last["end"] + last["right"] - first["start"] + first["left"]
    original = coverage(first["left"]) + sum(coverage(rows[i]["right"]) for i in block)
    return coverage(combined) - original


def expected(rows, parts, k):
    """Exact mean over all size-k draws without replacement.

    A given run contributes iff every internal gap is selected and its zero,
    one or two immediate outside neighbors are omitted. Add over all runs.
    """
    n = len(rows)
    denom = math.comb(n, k)
    total = 0
    for group in parts:
        for i in range(len(group)):
            for j in range(i + 1, min(len(group), i + k) + 1):
                width = j - i
                adjacent = int(i > 0) + int(j < len(group))
                count = math.comb(n - width - adjacent, k - width)
                total += count * benefit(rows, group[i:j])
    return total / denom


def summarize(scope, budget, method, rows, parts, selected):
    chosen = [rows[i] for i in sorted(selected)]
    components = list(blocks(parts, selected))
    gains = [benefit(rows, component) for component in components]
    # Lost opportunity if exactly one review fails, all others confirmed.
    losses = []
    for block, value in zip(components, gains):
        for index in range(len(block)):
            without = benefit(rows, block[:index]) + benefit(rows, block[index + 1 :])
            losses.append(value - without)
    need(len(selected) == len(losses) == budget and min(losses) >= 0, "link accounting")
    return dict(
        scope=scope,
        budget=budget,
        method=method,
        total=len(rows),
        takes=len({r["take"] for r in chosen}),
        families=len({r["family"] for r in chosen}),
        groups=len(components),
        joint_groups=sum(len(g) > 1 for g in components),
        possible_frames=sum(r["frames"] for r in chosen),
        two_second_gain=sum(gains),
        max_single_failure=max(losses),
        moment_disputed=sum(bool(r["moment_blocked"]) for r in chosen),
        split_disagrees=sum(r["both_keep"] != r["frames"] for r in chosen),
        collar15=sum(bool(r["collar15"]) for r in chosen),
        shift40=sum(bool(r["shift40"]) for r in chosen),
        confirmed=0,
    )


def read_candidates():
    evidence()
    keep = []
    for row in table("bridge/episodes"):
        if row["bridge"] != "1":
            continue
        item = {k: row[k] for k in ("take", "family")}
        fields = "start end frames left right both_keep moment_blocked moment_missing collar15 shift40"
        item.update({k: int(row[k]) for k in fields.split()})
        keep.append(item)
    return sorted(keep, key=lambda r: (r["take"], r["start"]))


def flank(row):
    left, right = row["left"], row["right"]
    return (-min(left, right), -left - right, row["frames"], row["take"], row["start"])


def compare(scope, rows):
    parts = chains(rows)
    best = solve(rows, parts)
    n = len(rows)
    order = {
        "long_flank": sorted(range(n), key=lambda i: flank(rows[i])),
        "alone": sorted(range(n), key=lambda i: (-benefit(rows, [i]), flank(rows[i]))),
    }
    results, opportunities = [], []
    for k in sorted({limit for limit in BUDGETS if limit < n} | {n}):
        gain, mask = best[k]
        picks = selected_ids(n, mask)
        random = expected(rows, parts, k)
        plans = {s: set(ids[:k]) for s, ids in order.items()}
        plans["joint"] = picks
        for method, subset in plans.items():
            info = summarize(scope, k, method, rows, parts, subset)
            need(info["two_second_gain"] <= gain and random <= gain + 1e-9, "inconsistent optimum")
            if method == "joint":
                need(info["two_second_gain"] == gain, "optimal selection replay")
            results.append(dict(**info, uniform_expected=round(random, 8)))
        for group in blocks(parts, picks):
            val = benefit(rows, group)
            for pos, idx in enumerate(group):
                row = rows[idx]
                opportunities.append(
                    dict(
                        scope=scope,
                        budget=k,
                        **row,
                        group_start=rows[group[0]]["start"],
                        group_end=rows[group[-1]]["end"],
                        links=len(group),
                        standalone=benefit(rows, [idx]),
                        lost_if_unconfirmed=val
                        - benefit(rows, group[:pos])
                        - benefit(rows, group[pos + 1 :]),
                        authority="review_only",
                        decision="unreviewed",
                    )
                )
    return results, opportunities


def serialize(data):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return out.getvalue().encode("utf8")


def build():
    candidates = read_candidates()
    stats = []
    plan = []
    for scope in ("all", "walk"):
        rs = [r for r in candidates if scope == "all" or r["family"] == scope]
        compare_rows, options = compare(scope, rs)
        source = "bridge/stats" if scope == "all" else "bridge/family"
        base = {r["arm"]: r for r in table(source) if scope == "all" or r["family"] == scope}
        needed = int(base["bridge"]["two_seconds"]) - int(base["screened"]["two_seconds"])
        need(compare_rows[-1]["two_second_gain"] == needed, "unpaired scope")
        stats.extend(compare_rows)
        plan.extend(options)
    # Sensitivity only. Do not treat model agreement as a contact label.
    subset = [
        r
        for r in candidates
        if r["both_keep"] == r["frames"]
        and not any(r[key] for key in ("moment_blocked", "moment_missing", "collar15", "shift40"))
    ]
    compare_rows, options = compare("agreement", subset)
    stats.extend(compare_rows)
    plan.extend(options)
    files = {"budgets.csv": serialize(stats), "selections.csv": serialize(plan)}
    meta = dict(
        inputs={
            key: hashlib.sha256((ROOT / key / "checksums.json").read_bytes()).hexdigest()
            for key in ("bridge", "bridge-checks", "bridge-stress")
        },
        dt=DT,
        threshold_frames=THRESHOLD,
        authority="opportunity_only",
        confirmed=0,
        condition="all selected contacts would require independent confirmation",
        reviews="one per gap, each budget computed separately, conditional on the same frozen screened parent",
        rows={k: hashlib.sha256(b).hexdigest() for k, b in files.items()},
    )
    files["receipt.json"] = (json.dumps(meta, sort_keys=True, indent=2) + "\n").encode("utf8")
    return files, stats, plan


def replay(base, stats, plan):
    """Independently recompute totals from original masks on 62, not flank lengths."""
    import numpy as np

    ref = base / "bridge-r1"
    need(
        hashlib.sha256((ref / "checksums.json").read_bytes()).hexdigest()
        == json.loads((ROOT / "bridge/receipt.json").read_text())["source"],
        "different parent",
    )
    checked = json.loads((ref / "checksums.json").read_text())
    by_take = defaultdict(lambda: defaultdict(list))
    for r in plan:
        by_take[r["take"]][r["scope"], r["budget"]].append((r["start"], r["end"]))
    rolled = defaultdict(lambda: [0, 0, 0])

    def lengths(y, cuts):
        start = np.flatnonzero(y & np.r_[True, ~y[:-1] | cuts[1:]])
        end = 1 + np.flatnonzero(y & np.r_[~y[1:] | cuts[1:], True])
        size = end - start
        return np.array([y.sum(), -len(size), size[size * DT >= 2].sum()], np.int64)

    for t, sets in by_take.items():
        name = "masks/" + t + ".npz"
        path = ref / name
        need(hashlib.sha256(path.read_bytes()).hexdigest() == checked[name], "source not verified")
        with np.load(path, allow_pickle=False) as x:
            strict, full, cut = x["screened"], x["bridge"], x["cuts"]
        initial = lengths(strict, cut)
        for key, selected in sets.items():
            candidate = strict.copy()
            for a, b in selected:
                need(
                    0 < a < b < len(strict)
                    and not candidate[a:b].any()
                    and full[a:b].all()
                    and strict[a - 1]
                    and strict[b]
                    and not cut[a : b + 1].any(),
                    "bad flanks",
                )
                candidate[a:b] = True
            rolled[key] = np.add(rolled[key], lengths(candidate, cut) - initial)
    for r in stats:
        if r["method"] == "joint":
            need(
                list(rolled[r["scope"], r["budget"]])
                == [r["possible_frames"], r["budget"], r["two_second_gain"]],
                "mask replay",
            )
    return dict(takes=len(by_take), allocations=len(rolled), selections=len(plan))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--runs", type=Path)
    args = p.parse_args()
    files, stats, plan = build()
    if args.runs:
        print(replay(args.runs, stats, plan))
    if args.check:
        need(set(files) == {p.name for p in OUT.iterdir()}, "unexpected file")
        for name, data in files.items():
            need((OUT / name).read_bytes() == data, "different " + name)
    else:
        OUT.mkdir(exist_ok=True)
        for name, data in files.items():
            (OUT / name).write_bytes(data)
    print(len(stats), "comparisons", len(plan), "conditional choices")
