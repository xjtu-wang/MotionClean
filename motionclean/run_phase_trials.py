"""Single-edit full-source stress tests on the preselected Run events. No new source files."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import validate
from .core import digest, read, write
from .dynamics import G
from .ingest import basis, forward
from .inventory import environment, load_arrays, parallel
from .kinematics import com_prior
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped, table
from .run_balance import refine
from .run_bound import BOUNDS, risk_variants
from .run_flight import finite, trace
from .run_intervention import rooted, select, target
from .run_phase import ARMS, solve

ARC = ("source", "gravity", "linear", "lat20", "lat30", "lift25", "kink")
STEP = (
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
EXTRA = (
    "fit_edges",
    "fit10",
    "fit_support",
    "fit_observed",
    "fit_restricted",
    "fit_attach",
    "strict_attach",
    "ref_attach",
    "shape4",
    "shape6",
)
ALL = ARMS + EXTRA + BOUNDS
PARENTS = ("run-phase-r1", "run-balance-r1")


def verified(root, d):
    folder = root / d
    checks = read(folder / "checksums.json")
    if set(checks) != {"by_take.csv", "events.csv", "summary.csv", "extra.csv", "receipt.json"} or any(
        digest(folder / k) != v for k, v in checks.items()
    ):
        raise ValueError("missing or changed study")
    r = read(folder / "receipt.json")
    if r["source"] != digest(root / "bridge-r1/checksums.json") or r["archive_sha256"] != ARCHIVE_SHA256:
        raise ValueError("incompatible parent")
    with open(folder / "events.csv", newline="", encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def jobs(archive, root, panel):
    if panel == "arc":
        for _, r, e in select(archive, root):
            a, b, u, v = [int(e[k]) for k in ("start", "end", "core_start", "core_end")]
            yield archive, root, r, panel, "high", a, b, u, v
        return
    first, second = [verified(root, d) for d in PARENTS]
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("source inventory")
    if len(first) != 1665 or len(first) != len(second):
        raise ValueError("paired parents")
    rng = np.random.default_rng(61319)
    groups = {}
    for f, g in zip(first, second, strict=True):
        if any(f[k] != g[k] for k in ("take", "start", "end", "frames", "baseline")):
            raise ValueError("alignment drift")
        a, b = int(f["start"]), int(f["end"])
        if b - a < 3 or f["baseline"] == f["frames"] or f["flanked"] != "1":
            continue
        k = (
            "RE"
            if f["RE_accept"] == "1"
            else "support"
            if g["fit_support_passed"] == "1"
            else "remaining"
        )
        groups.setdefault((f["take"], k), []).append((a, b))
    for take in sorted(set(f["take"] for f in first)):
        for name, size in (("RE", 10), ("support", 4), ("remaining", 6)):
            group = groups[take, name]
            for i in np.sort(rng.choice(len(group), min(len(group), size), replace=False)):
                a, b = group[i]
                yield archive, root, records[take], panel, name, a, b, a, b


def persistent_step(m, a, b, height):
    """Shift one level once, then hold the displacement without a second edge."""
    if not 0 < a < b < len(m.frames) or not np.isfinite(height):
        raise ValueError("bounds")
    if m.root or m.nodes[0].channels[:3] != ("Xposition", "Yposition", "Zposition"):
        raise ValueError("source convention")
    delta = np.zeros((len(m.frames), 3))
    delta[:, 2] = height * np.clip((np.arange(len(m.frames)) - a + 1) / (b - a + 1), 0.0, 1.0)
    raw = m.raw.copy()
    raw[:, :3] += delta @ basis(m.up) / m.scale
    xyz, local, world, valid = forward(m.nodes, raw, m.scale, m.up)
    np.testing.assert_array_equal(local, m.local)
    np.testing.assert_array_equal(world, m.world)
    np.testing.assert_array_equal(valid, m.valid)
    np.testing.assert_allclose(xyz, m.xyz + delta[:, None], atol=2e-12, rtol=0)
    return replace(m, xyz=xyz, local=local, world=world, raw=raw)


def loft(m, t, a, b, goal):
    """Straight 3D COM inside the transfer and a minimum prescribed model clearance.

    Preserve every joint angle. Clearance refers to all nine models before
    re-estimation. Neither the new plane nor the new anchor is given to the scanner.
    """
    if b - a < 3 or not 0 < a < b < len(m.frames) or not np.isfinite(t.low_min[a:b]).all():
        raise ValueError("missing reference height")
    p = t.com[a:b]
    shift = np.linspace(p[0], p[-1], b - a) - p
    shift[:, 2] += goal - (t.low_min[a:b] + shift[:, 2]).min()
    shift = np.pad(shift, ((1, 1), (0, 0)))
    changed = rooted(m, a - 1, b + 1, shift)
    np.testing.assert_allclose(np.diff(com_prior(changed)[a:b], n=2, axis=0), 0, atol=2e-12)
    return changed


@lru_cache(maxsize=1)
def cached(archive, root, take, member, sha):
    m, _ = load(archive, member)
    if m.take != take or m.sha256 != sha:
        raise ValueError("member changed")
    t = trace(m, load_arrays(root / "bridge-r1/masks" / (take + ".npz")))
    masks, details, _ = solve(m, t)
    other, _ = refine(m, t)
    return m, t, {**masks, **{k: other[k] for k in EXTRA}, **risk_variants(t, other)}, details


def probe(m, t, a, b, origin=None):
    main, details, _ = solve(m, t, region=(a, b))
    other, aux = refine(m, t, region=(a, b))
    part = {**main, **{k: other[k] for k in EXTRA}, **risk_variants(t, other, region=(a, b))}
    if origin:
        for k, v in part.items():
            np.testing.assert_array_equal(v[a:b], origin[k][a:b], err_msg=k)
    return part, bool(details), any(row["start"] == a and row["end"] == b for row in details)


def one(job):
    archive, root, r, panel, group, a, b, u, v = job
    m, t, origin, _ = cached(archive, root, r["take"], r["member"], r["sha256"])
    track = t.com[u:v]
    rows = []
    for mode in ARC if panel == "arc" else STEP:
        if mode == "source":
            changed = m
        elif panel == "arc":
            changed = rooted(m, u, v, target(track, m.dt, mode) - track)
        elif mode.startswith("loft"):
            changed = loft(m, t, a, b, int(mode[4:]) * 0.001)
        else:
            h = int(mode[2:]) if mode.startswith("up") else -int(mode[4:])
            changed = persistent_step(m, a, b, 0.001 * h)
        new = t if mode == "source" else trace(changed)
        y, opportunity, same = probe(changed, new, a, b, origin if mode == "source" else None)
        core = slice(u, v)
        inside = slice(u + 1, v - 1)
        demand = np.linalg.norm(np.diff(new.com[core], n=2, axis=0) / (G * m.dt**2) + [0, 0, 1], axis=1)
        if panel == "arc" and mode == "gravity":
            np.testing.assert_allclose(demand, 0, atol=1e-8)
        elif panel == "arc" and mode != "source" and (demand <= 0.14).any():
            raise ArithmeticError("weak intervention")
        elif mode.startswith("loft"):
            np.testing.assert_allclose(demand, 1, atol=1e-8)
        old_low = t.low_min[core] + new.com[core, 2] - t.com[core, 2]
        if mode.startswith("loft") and abs(old_low.min() - 0.001 * int(mode[4:])) > 1e-10:
            raise ArithmeticError("target clearance")
        high = bool((new.low_min[core] > 0).all())
        direct = (new.f["quality"][core] == 0) & new.f["valid"][core]
        eligible = (
            high
            and not new.contact[core].any()
            and new.schedule.gate[core].all()
            and not new.cuts[a : b + 1].any()
        )
        row = dict(
            take=m.take,
            start=a,
            end=b,
            core_start=u,
            core_end=v,
            group=group,
            mode=mode,
            original_low=finite(np.min(old_low), 1000),
            reestimated=finite(np.min(new.low_min[core]), 1000),
            shift_mm=finite(np.linalg.norm(new.com[core] - track, axis=1).max(), 1000),
            demand_min=finite(demand.min()),
            cases=1,
            frames=b - a,
            interior=v - u - 2,
            physics=int(eligible),
            all_clear=int(high),
            all_quality=int(direct.all()),
            cut=int(new.cuts[a : b + 1].any()),
            gate=int(new.schedule.gate[core].all()),
            opportunity=int(opportunity),
            same=int(same),
        )
        for k in ALL:
            full = bool(y[k][a:b].all())
            row[k + "_full"] = int(full)
            row[k + "_new"] = int(full and not new.keep[a:b].all())
            row[k + "_add"] = int((y[k][core] & ~new.keep[core]).sum())
            row[k + "_inner"] = int((y[k][inside] & ~new.keep[inside]).sum())
        rows.append(row)
    common = int(all(v["physics"] and v["same"] for v in rows))
    return [dict(row, common=common) for row in rows]


def summarize(rows):
    for r in rows:
        keys = list(r)[list(r).index("cases") :]
        for scope, active in (
            ("all", True),
            ("stable", r["common"]),
            ("eligible", r["physics"]),
            ("exposed", r["opportunity"]),
        ):
            if active:
                yield dict(mode=r["mode"], scope=scope, group=r["group"], **{k: r[k] for k in keys})


def study(archive, root, dest, panel, workers):
    if dest.exists() or workers < 1 or workers > 4:
        raise ValueError("output or worker count")
    start = perf_counter()
    env = environment()
    batch = list(jobs(archive, root, panel))
    results = []
    for i, group in enumerate(parallel(one, batch, workers), 1):
        results.extend(group)
        print(
            f"{i}/{len(batch)} events, {len(results)} trials, {perf_counter() - start:.1f}s", flush=True
        )
    dest.mkdir(parents=True, exist_ok=False)
    table(dest, "trials", results)
    agg = list(summarize(results))
    table(dest, "strata", grouped(agg, ("group", "mode", "scope")))
    table(dest, "summary", grouped(agg, ("mode", "scope"), skip=("group",)))
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="counterfactual",
            panel=panel,
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            parents={d: digest(root / d / "checksums.json") for d in PARENTS},
            events=len(batch),
            trials=len(results),
            methods=ALL,
            workers=workers,
            wall_s=round(perf_counter() - start, 3),
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--panel", choices=("arc", "step"), required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    study(args.archive, args.root, args.dest, args.panel, args.workers)
