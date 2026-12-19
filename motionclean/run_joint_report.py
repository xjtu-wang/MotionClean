"""Count changes against rms_attach. Both old and new cuts are reconciled."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import risk_flags, summarize, validate
from .core import digest, ranges, read, write
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import ROOT, grouped, read_refs, table
from .run_confidence import SIGMA
from .run_flight import gap_runs, trace
from .run_joint import ARMS, plan

SOURCE = "run-phase-controls-r1"
KIND = (
    "cut",
    "quality",
    "terrain",
    "plane",
    "edge",
    "guard",
    "policy",
    "asset",
    "slide",
    "nearby",
    "supported",
    "spread",
)
PRIORITY = (
    "H",
    *KIND,
    "ineligible",
    "flank",
    "prior",
    "core",
    "shape_and_impulse",
    "shape",
    "impulse",
    "net",
    "rms",
    "trajectory",
    "unloaded_net",
    "force",
    "flight",
    "local",
    "timing",
)


def structural(base, y, cuts, dt):
    """Overlap graph of old and new ordered disjoint intervals, with isolates."""
    ids = np.zeros(len(base), np.int32)
    original = list(ranges(base, cut_edges=cuts))
    for j, (a, b) in enumerate(original, 1):
        ids[a:b] = j
    count = Counter()
    islands = isolated = merges = 0
    for a, b in ranges(y, cut_edges=cuts):
        group = set(ids[a:b])
        group.discard(0)
        if not group:
            islands += 1
            isolated += b - a
        else:
            merges += len(group) - 1
            count.update(group)
    vanished = len(original) - len(count)
    breaks = sum(k - 1 for k in count.values())
    joined = partial = linked = part = 0
    for _, a, b, _, cut in gap_runs(base, cuts):
        g = int(y[a:b].sum())
        if not cut and y[a - 1 : b + 1].all():
            joined += 1
            linked += g
        elif g:
            partial += 1
            part += g
    stats = summarize(y, cuts, dt)
    if stats["clips"] != len(original) + breaks - vanished - merges + islands:
        raise ValueError("clip count")
    return dict(
        **stats,
        gain=int((y & ~base).sum()),
        loss=int((base & ~y).sum()),
        joined=joined,
        join_frames=linked,
        partial=partial,
        part_frames=part,
        islands=islands,
        island_frames=isolated,
        splits=breaks,
        vanished=vanished,
        merges=merges,
    )


def reason_at(t, result, key):
    """One primary explanation per unavailable frame. Keep all other vetoes too."""
    baseline = result.masks["base"]
    y = result.masks[key]
    height = result.flags["all"]
    origin = np.full(len(y), -1, int)
    codes = np.array(t.reason, dtype="U40")
    codes[np.isin(codes, ["empty"])] = "ineligible"
    overlap = np.zeros(len(y), bool)
    for no, row in enumerate(result.events):
        a, b = row["start"], row["end"]
        origin[a:b] = no
        why = row["first"]
        if key == "CJH" and row["prior"]:
            why = row["joint_veto"].split("+")[0]
        overlap[a:b] = bool("+" in row["veto" if key == "base" else "joint_veto"])
        sub = codes[a:b]
        sub[sub == "ineligible"] = why
    if key == "CJH":
        codes[height & (baseline | result.masks["CJ"])] = "H"
    codes[y] = "keep"
    if not np.isin(codes, ["keep", *PRIORITY]).all():
        raise ValueError("missing primary explanation")
    return codes, origin, overlap


def details(t, result, key):
    y = result.masks[key]
    codes, origin, overlap = reason_at(t, result, key)
    for n, (_, a, b, _, cut) in enumerate(gap_runs(y, t.cuts)):
        triggered = set(codes[a:b])
        if cut:
            triggered.add("cut")
        lead = next(k for k in PRIORITY if k in triggered)
        ids = sorted(set(origin[a:b]) - {-1})
        related = [result.events[j] for j in ids]
        row = dict(
            gap=n,
            start=a,
            end=b,
            frames=b - a,
            cut=int(cut),
            cause=lead,
            reasons="+".join(k for k in PRIORITY if k in triggered),
            parents=len(related),
            events=",".join(str(r["start"]) for r in related),
            multiple=int(overlap[a:b].any()),
            sg_contact=int(t.reads_stance[a:b].sum()),
            no_high=int(bool(related) and not any(r["high"] for r in related)),
            empty=int((~t.contact[a:b]).sum()),
            supported=int(t.contact[a:b].sum()),
        )
        for arm, v in result.masks.items():
            row[arm + "_kept"] = int(v[a:b].sum())
            row[arm + "_joined"] = int(not cut and v[a - 1 : b + 1].all())
        yield row


def recorded_source(root):
    sub = root / SOURCE
    chk = read(sub / "checksums.json")
    if "extra.csv" not in chk or any(digest(sub / name) != val for name, val in chk.items()):
        raise ValueError("changed parent")
    import csv

    with (sub / "extra.csv").open("r", encoding="utf-8", newline="") as f:
        return [
            (d["take"], int(d["start"]), int(d["end"]))
            for d in csv.DictReader(f)
            if d["method"] == "rms_attach"
        ]


def take(job):
    archive, root, r, refs, parent = job
    name = r["take"]
    family = r["family"]
    m, _ = load(archive, r["member"])
    if m.sha256 != r["sha256"] or m.take != name:
        raise ValueError("member changed")
    rel = Path("masks") / (name + ".npz")
    frozen = load_arrays(root / "bridge-r1" / rel)
    t = trace(m, frozen)
    run = family == "run"
    outcome = plan(m, t, sweep=run)
    base = outcome.masks["base"]
    if run:
        expected = t.keep.copy()
        for member, a, b in parent:
            if member == name:
                expected[a:b] = True
        np.testing.assert_array_equal(expected, base)
    risk = risk_flags(
        m, refs, load_arrays(root / "probes-r1" / rel), load_arrays(root / "local-r2" / rel), frozen
    )
    identity = dict(take=name, family=family)
    for k, y in {**outcome.masks, **outcome.sweep}.items():
        stats = structural(base, y, t.cuts, m.dt)
        if k in ("C", "J", "CJ") and (stats["partial"] or stats["islands"] or stats["loss"]):
            raise ArithmeticError("not a whole exchange")
        yield "by_take", dict(**identity, arm=k, **stats)
        for direction, change in (("gain", y & ~base), ("loss", ~y & base)):
            for a, b in ranges(change, cut_edges=t.cuts):
                yield "changes", dict(**identity, arm=k, action=direction, start=a, end=b, frames=b - a)
        if k in ARMS:
            for label, flag in risk.items():
                if flag.any():
                    yield (
                        "references",
                        dict(
                            **identity,
                            arm=k,
                            reference=label,
                            frames=int(flag.sum()),
                            baseline=int((flag & base).sum()),
                            kept=int((flag & y).sum()),
                            gain=int((flag & y & ~base).sum()),
                            loss=int((flag & ~y & base).sum()),
                        ),
                    )
    if run:
        for e in outcome.events:
            yield "events", dict(take=name, **e)
        for k in ("base", "CJH"):
            for gap in details(t, outcome, k):
                yield "gaps", dict(take=name, arm=k, **gap)


def collect(job):
    return list(take(job))


def study(archive, root, dest, workers):
    if dest.exists() or not 1 <= workers <= 4:
        raise ValueError("output or worker count")
    start = perf_counter()
    env = environment()
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("inventory mismatch")
    parent = recorded_source(root)
    refs = read_refs(ROOT, records)
    items = [
        (archive, root, r, refs[r["take"]], parent)
        for r in records.values()
        if r["family"] in ("run", "obstacles")
    ]
    tables = {k: [] for k in ("by_take", "gaps", "events", "changes", "references")}
    for outcome in parallel(collect, items, workers):
        for k, v in outcome:
            tables[k].append(v)
        print(outcome[0][1]["take"], round(perf_counter() - start, 2), flush=True)
    summary = grouped(tables["by_take"], ("family", "arm"), skip=("take",))
    baseline = next(r for r in summary if r["family"] == "run" and r["arm"] == "base")
    if (baseline["kept"], baseline["clips"], baseline["frames"]) != (23616, 1695, 28960):
        raise ValueError("wrong parent")
    risk = grouped(tables["references"], ("family", "arm", "reference"), skip=("take",))
    reasons = grouped(
        [
            dict(
                arm=r["arm"],
                cause=r["cause"],
                gaps=1,
                frames=r["frames"],
                multiple=r["multiple"],
                no_high=r["no_high"],
                sg_edge=int(r["sg_contact"] > 0),
                **{k + "_joined": r[k + "_joined"] for k in ARMS},
            )
            for r in tables["gaps"]
        ],
        ("arm", "cause"),
    )
    dest.mkdir(parents=True, exist_ok=False)
    for k, v in dict(**tables, summary=summary, risk=risk, reasons=reasons).items():
        table(dest, k, v)
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            parent=digest(root / SOURCE / "checksums.json"),
            arms=ARMS,
            sigma_m=SIGMA,
            recordings=len(items),
            events=len(tables["events"]),
            workers=workers,
            wall_s=round(perf_counter() - start, 3),
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    study(args.archive, args.root, args.dest, args.workers)
