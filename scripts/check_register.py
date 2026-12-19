"""Independent source-index and review-budget checks for four LAFAN recordings.

The budget proof walks gaps left-to-right and keeps only the length still
waiting to reach two seconds. The producer enumerates groups of joined clips.
No motion samples are needed for this portable check.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__:
    from . import check_gait as g
    from . import check_speed as sp
else:
    import check_gait as g
    import check_speed as sp

NAME = "run-gait-register"
CANDIDATE = "bounded_foot"
OPTIONS = ("check_fit", "check_contact", "check_load")
SIGNALS = ("vacant", "high", "strong", "nominal", "center", "shared14", "shared28", "shared45")
MODES = ("mixed", "sustained")
need = g.need


def fetch(key):
    return g.table(NAME + "/" + key)


def values(row, **expect):
    for key, total in expect.items():
        need(int(row[key]) == total, f"invalid {key} {row[key]} expected {total}")


def score(records, capacity, threshold=61):
    """Objective at all budgets, counting a newly mature suffix only once."""
    invalid = -(10**8)
    states = {0: np.zeros(capacity + 1, dtype=int)}
    for size, gap in records:
        fresh = np.maximum.reduce(list(states.values()))
        nxt = {min(size, threshold): fresh + (size if size >= threshold else 0)}
        if gap:
            for pending, earned in states.items():
                extension = gap + size
                j = min(threshold, pending + extension)
                credit = (
                    extension if pending == threshold else (pending + extension if j == threshold else 0)
                )
                result = nxt.setdefault(j, np.full_like(fresh, invalid))
                np.maximum(result[1:], earned[:-1] + credit, out=result[1:])
        states = nxt
    return np.maximum.reduce(list(states.values()))


def source_masks(joint):
    sources = g.distinct(fetch("source"), ("take",))
    ledger = fetch("spans")
    masks = {}
    need(set(sources) == {(name,) for name in g.TAKES}, "source coverage")
    for name in g.TAKES:
        n = len(joint[name][0]["CJH"])
        values(sources[name,], frames=n)
        ms = defaultdict(lambda: np.zeros(n, bool))
        for row in g.matching(ledger, take=name):
            a, b = int(row["start"]), int(row["end"])
            x = ms[row["key"]]
            need(0 <= a < b <= n and not x[a:b].any(), "overlapping spans")
            need(not any(a < c < b for c in joint[name][1]), "cut crossed")
            x[a:b] = True
        need(set(np.flatnonzero(ms["change"])) - {0} == joint[name][1] - {0}, "changed boundary")
        ms["vacant"] = ~ms["contact"]
        masks[name] = ms
    return sources, masks


def requests(masks, joint):
    rows = fetch("requests")
    record = g.distinct(rows, ("scope", "take", "start", "end"))
    valid = set()
    for name in g.TAKES:
        cuts = joint[name][1]
        ms = masks[name]
        for kind in MODES:
            scope = ms["sustained"] if kind == "sustained" else np.ones_like(ms["fast"])
            for a, b in sp.intervals(scope, cuts):
                parts = sp.intervals(ms[CANDIDATE][a:b], set())
                for (left, u), (v, right) in zip(parts, parts[1:]):
                    sl = slice(a + u, a + v)
                    key = kind, name, str(a + u), str(a + v)
                    r = record[key]
                    valid.add(key)
                    route = next((k for k in OPTIONS if ms[k][sl].all()), "blocked")
                    need(r["route"] == route, "unjustified review")
                    values(
                        r,
                        left=u - left,
                        right=right - v,
                        frames=v - u,
                        **{k: ms[k][sl].sum() for k in SIGNALS},
                    )
    need(set(record) == valid, "missing or duplicate gap")
    seen = set()
    for r in fetch("counts"):
        key = r["scope"], r["route"], r["reason"]
        need(key not in seen, "double-counted reason")
        seen.add(key)
        items = [
            (int(s[r["reason"]]), int(s["frames"]))
            for s in rows
            if s["scope"] == r["scope"] and (r["route"] == "all" or s["route"] == r["route"])
        ]
        values(
            r,
            gaps=len(items),
            frames=sum(n for _, n in items),
            any=sum(x > 0 for x, _ in items),
            all=sum(x == n for x, n in items),
            affected=sum(x for x, _ in items),
        )
    need(len(seen) == len(SIGNALS) * len(MODES) * (len(OPTIONS) + 2), "missing reason group")
    return record


def budgets(masks, joint, record):
    queued = fetch("queue")
    tested = 0
    total = 0
    for kind in MODES:
        for policy in OPTIONS:
            rows = g.matching(fetch("budgets"), scope=kind, policy=policy)
            pieces = []
            old = {}
            for name in g.TAKES:
                ms = masks[name]
                scope = ms["sustained"] if kind == "sustained" else np.ones_like(ms["fast"])
                old[name] = ms[CANDIDATE] & scope
                previous = None
                for a, b in sp.intervals(old[name], joint[name][1]):
                    gap = 0
                    if previous is not None and previous < a:
                        key = (kind, name, str(previous), str(a))
                        if key in record and ms[policy][previous:a].all():
                            gap = a - previous
                    pieces.append((b - a, gap))
                    previous = b
            cap = sum(bool(x) for _, x in pieces)
            scorecard = score(pieces, cap)
            need(
                {int(r["budget"]) for r in rows}
                == {c for c in (0, 5, 10, 20, 25, 50, 100, 200, cap) if c <= cap},
                "budgets",
            )
            for r in rows:
                k = int(r["budget"])
                y = {name: a.copy() for name, a in old.items()}
                checks = g.matching(queued, scope=kind, policy=policy, budget=str(k))
                groups = defaultdict(list)
                for item in checks:
                    name = item["take"]
                    a, b = int(item["start"]), int(item["end"])
                    ref = record[kind, name, str(a), str(b)]
                    need(
                        ref["tags"] == item["tags"] and masks[name][policy][a:b].all(), "queue evidence"
                    )
                    need(not y[name][a:b].any(), "repeated review")
                    values(item, frames=b - a, before=int(ref["left"]), after=int(ref["right"]))
                    y[name][a:b] = True
                    groups[int(item["component"])].append(item)
                need(len(checks) <= k and set(groups) == set(range(1, len(groups) + 1)), "queue IDs")
                for group in groups.values():
                    first = group[0]
                    name = first["take"]
                    a, b = int(first["clip_start"]), int(first["clip_end"])
                    need((a, b) in sp.intervals(y[name], joint[name][1]), "wrong component")
                    need(
                        all(
                            int(j["checks"]) == len(group)
                            and j["take"] == name
                            and a <= int(j["start"]) < int(j["end"]) <= b
                            for j in group
                        ),
                        "component membership",
                    )
                    benefit = b - a - sp.long(old[name], joint[name][1])[a:b].sum()
                    need(
                        benefit == sum(int(j["component_gain"]) for j in group), "repeated group benefit"
                    )
                    need(
                        sum(int(j["old_cjh_frames"]) for j in group) == masks[name]["base"][a:b].sum(),
                        "source overlap",
                    )
                admitted = sum(sp.long(x, joint[name][1]).sum() for name, x in y.items())
                need(admitted == scorecard[k], "review order is not optimal")
                direct = sum(int(j["frames"]) for j in checks)
                gain = admitted - scorecard[0]
                values(
                    r,
                    eligible=cap,
                    used=len(checks),
                    groups=len(groups),
                    long_before=scorecard[0],
                    upper=admitted,
                    admitted=0,
                    conditional_gain=gain,
                    new_frames=direct,
                    carried=gain - direct,
                )
                need(
                    admitted >= max(float(r["uniform"]) - 1e-5, int(r["individual"])),
                    "infeasible comparison",
                )
                need(abs(gain * 0.033333 - float(r["conditional_gain_s"])) < 1e-7, "duration conversion")
                tested += 1
                total += len(checks)
    need(total == len(queued), "unrecorded budget")
    return tested


def proof(archive=None, runs=None):
    meta = g.provenance(NAME)
    joint = g.decode()
    source, masks = source_masks(joint)
    bands = sp.band_map(joint)
    panel = g.decode_panel("run-gait-rigid", joint)
    cliprows = fetch("clips")
    nclips = 0
    rows = fetch("by_take")
    velocity = fetch("velocity")
    g.check_sums(rows, fetch("summary"), ("arm",))
    g.check_sums(velocity, fetch("speeds"), ("arm", "method", "minimum"))
    g.check_sums(fetch("counterfactual"), fetch("omissions"), ("omitted", "group"))
    byspeed = g.distinct(velocity, ("take", "arm", "method", "minimum"))
    if archive is not None:
        sys.path.insert(0, str(g.ROOT.parents[1]))
        from motionclean.inventory import load_arrays
        from motionclean.lafan import load, members
        from motionclean.run_flight import trace

        catalog = members(archive)
    need(archive is not None or not runs, "require --archive with --runs")
    fresh = 0
    for name in g.TAKES:
        ms = masks[name]
        n = len(ms[CANDIDATE])
        base = ms["base"]
        sha = source[name,]["sha256"]
        cuts = joint[name][1]
        old = sp.long(base, cuts)
        need(float(source[name,]["dt"]) == 0.033333, "dt")
        need(
            sha == g.matching(g.table(sp.NAME + "/sources"), take=name)[0]["source"], "source recording"
        )
        need(bytes(base) == bytes(joint[name][0]["CJH"]), "base")
        need(bytes(ms[CANDIDATE]) == bytes(panel[name][CANDIDATE]), "selected")
        need(np.array_equal(ms["fast"], bands[name, "main"] >= 2), "speed class")
        need(np.array_equal(ms["sustained"], sp.long(ms["fast"], cuts)), "sustained")
        if archive is not None:
            m, _ = load(archive, catalog[name])
            need(m.sha256 == sha and len(m.frames) == n and m.dt == 0.033333, "recording changed")
            p = m.xyz[:, m.names.index("Hips"), :2]
            if runs is not None:
                t = trace(m, load_arrays(runs / "bridge-r1" / "masks" / (name + ".npz")))
                need(np.array_equal(t.contact, ms["contact"]), "contact identity")
        order = ("no_new", "consensus", "no_dispute", CANDIDATE, *OPTIONS)
        for less, more in zip(order, order[1:]):
            need(not (ms[less] & ~ms[more]).any(), "review nesting")
        for k in meta["arms"]:
            y = ms[k]
            (r,) = g.matching(rows, take=name, arm=k)
            g.check_lengths(bytearray(base), bytearray(y), cuts, dict(r, family="run"))
            if k not in OPTIONS:
                items = g.matching(cliprows, take=name, arm=k)
                parts = sp.intervals(y, cuts)
                need(len(items) == len(parts), "clip coverage")
                for i, (item, (a, b)) in enumerate(zip(items, parts, strict=True)):
                    values(
                        item,
                        clip=i,
                        start=a,
                        end=b,
                        frames=b - a,
                        anchor_count=sum(ms["contact"][a:b]),
                        new=(~base[a:b]).sum(),
                        long=int(b - a >= 61),
                        fast=ms["fast"][a:b].sum(),
                    )
                    need(
                        item["sha256"] == sha
                        and float(item["dt"]) == 0.033333
                        and math.isfinite(float(item["shift_z_m"])),
                        "inverse map",
                    )
                    if runs is not None:
                        need(
                            np.max(abs(t.f["plane"][a:b] + float(item["shift_z_m"]))) <= 1e-9,
                            "placement",
                        )
                        fresh += 1
                    nclips += 1
            mixed = sp.long(y, cuts)
            for method in sp.SHIFTS:
                if archive is not None:
                    local = sp.from_xy(p, y, cuts, 0.033333, method)
                for j, minimum in enumerate(sp.RATES, 1):
                    expected = byspeed[name, k, method, str(minimum)]
                    speed = bands[name, method] >= j
                    hit = speed & y
                    runspeed = sp.long(speed, cuts)
                    before = sp.long(speed & base, cuts)
                    after = sp.long(hit, cuts)
                    spans = sp.intervals(hit, cuts)
                    values(
                        expected,
                        inside=hit.sum(),
                        samples=speed.sum(),
                        segments=len(spans),
                        short=sum(b - a <= 30 for a, b in spans),
                        total_long=mixed.sum(),
                        in_long=(mixed & speed).sum(),
                        into_long=(speed & mixed & ~old).sum(),
                        out_long=(speed & old & ~mixed).sum(),
                        source_continuous=runspeed.sum(),
                        surviving=(y & runspeed).sum(),
                        continuous=after.sum(),
                        old_continuous=before.sum(),
                        continuous_clips=len(sp.intervals(after, cuts)),
                        added=(after & ~before).sum(),
                        displaced=(before & ~after).sum(),
                        from_short=(after & ~before & base).sum(),
                        new_samples=(after & ~base).sum(),
                    )
                    if archive is not None:
                        values(expected, within_only=sp.long(local >= j, cuts).sum())
    need(nclips == len(cliprows) and len(byspeed) == len(meta["arms"]) * 64, "missing or extra clips")
    reasons = requests(masks, joint)
    return dict(
        clips=nclips,
        checked_placements=fresh,
        velocity_cells=len(byspeed),
        requests=len(reasons),
        budgets=budgets(masks, joint, reasons),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path)
    cli.add_argument("--runs", type=Path)
    opts = cli.parse_args()
    print(json.dumps(proof(opts.archive, opts.runs)))
