"""Targeted interventions on LAFAN1, never annotations or physical measurements.

First reproduce the existing 29 walk probes, preserving their original paired
injection schedule. Then independently perturb the middle of every added gap.
Each new intervention uses a fresh unmodified full take, with no other edits.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_calibration import nearby
from .bridge_report import validate
from .core import digest, read, rows, write
from .dynamics import G
from .heel_bridge import MAIN, force_inputs, propose, rescan
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped, table
from .transfer_probe import shift

HEIGHTS = (3, 12, 24)
METHODS = (*MAIN, "limit4", "upper5", "local400", "local600")


def minimum(x):
    return np.min(np.column_stack((x["toe_offset"], x["offset"])), axis=1)


def waveform(n, source, ids, mm):
    """Same cosine taper as the archived walk intervention, in metres."""
    if mm not in (*HEIGHTS, 55):
        raise ValueError("invalid height")
    out = np.zeros(n, float)
    if any(i < 5 or i + 5 >= n for i in ids) or np.any(np.diff(sorted(ids)) < 11):
        raise ValueError("overlapping or incomplete stress support")
    rel = np.arange(-5, 6)
    for i in ids:
        if not np.isfinite(source[i]):
            raise ValueError("undefined input site")
        out[i + rel] = (mm / 1000 - source[i]) * (1 + np.cos(rel * np.pi / 5)) / 2
    return out


def evaluate(m):
    f, hover = rescan(m)
    x = force_inputs(m, f)
    x.update(propose(x)[0])
    local, _ = nearby(m, f, x)
    x["local400"], x["local600"] = local[0.4], local[0.6]
    return f, x, hover


def measure(f, x, hover, before, i, a, b, mm, amount):
    z = minimum(x)[i]
    demand = np.linalg.norm(f["acc"][i] / G + [0, 0, 1.0])
    fixed = minimum(before)[i] + amount
    if mm >= 0:
        np.testing.assert_allclose(fixed, mm / 1000, atol=1e-12, rtol=0)

    def val(n):
        return round(float(n), 7) if np.isfinite(n) else ""

    assessed = bool(np.isfinite(demand) and f["derivative_ok"][i])
    rated = bool(assessed and np.isfinite(z) and np.isfinite(minimum(before)[i]))
    challenge = bool(rated and mm > 0 and z > 0 and demand > 0.5)
    return dict(
        frame=int(i),
        start=a,
        end=b,
        target_mm=mm,
        eligible=int(rated),
        original_gap_mm=val(minimum(before)[i] * 1000),
        delta_mm=val(amount * 1000),
        fixed_gap_mm=val(fixed * 1000),
        recomputed_gap_mm=val(z * 1000),
        needed_mg=val(demand),
        challenge=int(challenge),
        fixed_challenge=int(mm > 0 and assessed and demand > 0.5),
        above10=int(challenge and z > 0.01),
        quality_pass=int(f["quality"][i] == 0),
        plane=int(f["terrain"][i] == 1),
        hover_hint=int(hover[i]),
        changed_edges=int(not np.array_equal(before["cuts"], x["cuts"])),
        **{k: int(x[k][i]) for k in METHODS},
        **{"full_" + k: int(x[k][a:b].all()) for k in MAIN},
        **{
            "extra_" + k: int(x[k][i] and not x["screened"][i])
            for k in METHODS
            if k not in ("toe", "screened")
        },
        **{k + "_dense": int(x[k + "_dense"][i]) for k in ("toe", "heel", "screened")},
    )


def _one(job):
    archive, root, meta, selected, stage, targets = job
    take = meta["take"]
    m, _ = load(archive, meta["member"])
    if m.take != take or m.sha256 != meta["sha256"]:
        raise ValueError("unpaired source")
    src = load_arrays(root / "bridge-r1/masks" / (take + ".npz"))
    original = minimum(src)
    original_ids = [v[0] for v in selected]
    old = load_arrays(root / "local-r2/masks" / (take + ".npz"))
    opt, _ = nearby(m, old, src)
    src["local400"], src["local600"] = opt[0.4], opt[0.6]
    result = []

    def add(i, a, b, k, f, x, h, delta):
        result.append(
            dict(
                take=take, family=meta["family"], panel=stage, **measure(f, x, h, src, i, a, b, k, delta)
            )
        )

    for i, a, b in selected:
        if stage == "extra" and not (src["bridge"][a:b] & ~src["screened"][a:b]).all():
            raise ValueError("not a selected whole gap")
    for mm in (-1, *targets):
        if mm < 0:
            f, x, h = evaluate(m)
            for k in METHODS:
                np.testing.assert_array_equal(src[k], x[k], err_msg=k)
            for i, a, b in selected:
                add(i, a, b, mm, f, x, h, 0.0)
            continue
        if stage == "walk29":
            delta = waveform(len(original), original, original_ids, mm)
            f, x, h = evaluate(shift(m, delta))
            for i, a, b in selected:
                add(i, a, b, mm, f, x, h, delta[i])
        else:
            for i, a, b in selected:
                delta = waveform(len(original), original, [i], mm)
                f, x, h = evaluate(shift(m, delta))
                add(i, a, b, mm, f, x, h, delta[i])
    return result


def frozen_walk(root):
    fp = root / "empty-audit-r1"
    signed = read(fp / "checksums.json")
    if digest(fp / "clearance.csv") != signed["clearance.csv"]:
        raise ValueError("changed walk stress")
    with (fp / "clearance.csv").open() as f:
        records = list(csv.DictReader(f))
    if len(records) != 290:
        raise ValueError("walk schedule changed")
    return records


def check_walk(source, results):
    lookup = {(r["take"], r["frame"], r["target_mm"]): r for r in results if r["panel"] == "walk29"}
    if len(lookup) != 145:
        raise ValueError("incomplete paired walk")
    for v in source:
        x = lookup[v["take"], int(v["frame"]), int(v["target_mm"])]
        for k in (
            "eligible",
            "original_gap_mm",
            "delta_mm",
            "recomputed_gap_mm",
            "needed_mg",
            "challenge",
            "quality_pass",
            "plane",
        ):
            if str(x[k]) != v[k]:
                raise ValueError(("physical input changed", k, x[k], v[k]))
        for k in ("toe", "heel", "screened"):
            if x[k + ("_dense" if v["cadence"] == "dense" else "")] != int(v[k + "_force"]):
                raise ValueError("treatment changed")


def jobs(records, archive, root, meta):
    previous = defaultdict(list)
    for v in records:
        if v["cadence"] == "source" and int(v["target_mm"]) == -1:
            i = int(v["frame"])
            previous[v["take"]].append((i, i, i + 1))
    for take, items in previous.items():
        yield archive, root, meta[take], items, "walk29", (*HEIGHTS, 55)
    for name, m in sorted(meta.items()):
        cohort = []
        for e in rows(root / "bridge-r1/episodes" / (name + ".jsonl")):
            if e["bridge"]:
                a, b = e["start"], e["end"]
                cohort.append(((a + b - 1) // 2, a, b))
        for j in range(0, len(cohort), 5):
            yield archive, root, m, cohort[j : j + 5], "extra", HEIGHTS


def aggregate(data):
    for v in data:
        filters = ["all"]
        if v["target_mm"] > 0:
            filters.extend(k for k in ("challenge", "fixed_challenge", "above10") if v[k])
        for scope in filters:
            yield dict(
                family=v["family"],
                panel=v["panel"],
                target_mm=v["target_mm"],
                scope=scope,
                cases=1,
                **{
                    k: v[k]
                    for k in (
                        "eligible",
                        "quality_pass",
                        "plane",
                        "hover_hint",
                        "changed_edges",
                        *METHODS,
                    )
                },
                **{k: y for k, y in v.items() if k.startswith(("extra_", "full_"))},
            )


def run(archive, root, dest, workers=2):
    begin = perf_counter()
    if not 1 <= workers <= 4:
        raise ValueError("workers")
    meta = validate(root)
    if members(archive) != {n: r["member"] for n, r in meta.items()}:
        raise ValueError("source mismatch")
    previous = frozen_walk(root)
    work = list(jobs(previous, archive, root, meta))
    n = read(root / "bridge-r1/summary.json")["bridges"]
    extra = [(m["take"], i) for _, _, m, items, kind, _ in work if kind == "extra" for i, a, b in items]
    if len(set(extra)) != len(extra) or len(extra) != n:
        raise ValueError("gap denominator")
    start_env = environment()
    data = []
    for i, result in enumerate(parallel(_one, work, workers), 1):
        data.extend(result)
        if i == len(work) or i % 5 == 0:
            print(i, "/", len(work), len(data), round(perf_counter() - begin, 1), flush=True)
        if len(data) == 145:
            check_walk(previous, data)
    check_walk(previous, data)
    if len(data) != 145 + n * (len(HEIGHTS) + 1):
        raise ValueError("incomplete results")
    dest.mkdir(parents=True, exist_ok=False)
    table(dest, "by_gap", data)
    totals = list(aggregate(data))
    table(dest, "stats", grouped(totals, ("panel", "target_mm", "scope"), skip=("family",)))
    table(dest, "family", grouped(totals, ("panel", "target_mm", "scope", "family")))
    info = dict(
        source=digest(root / "bridge-r1/checksums.json"),
        baseline=digest(root / "empty-audit-r1/checksums.json"),
        archive_sha256=ARCHIVE_SHA256,
        environment=start_env,
        workers=workers,
        authority="stress_only",
        samples=len(data),
        gaps=n,
        walk29_rows=145,
        single_edit_replays=n * len(HEIGHTS),
        wall_s=round(perf_counter() - begin, 3),
    )
    write(dest / "receipt.json", info)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    run(**vars(p.parse_args()))
