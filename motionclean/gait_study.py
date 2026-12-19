"""Stress the stride ablation under identical histories and independent known footpaths."""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import risk_flags, validate
from .core import digest, ranges, read
from .gait_controls import sequence
from .gait_dynamics import norm, required
from .gait_guard import variants
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import ROOT, grouped, read_refs
from .run_flight import finite, trace
from .run_gait import plan
from .run_gait_report import long_mask, paired, save
from .run_level_study import read_csv

PARENT = "run-gait-r1"
COMPACT = (
    "base",
    "net",
    "P",
    "MPE",
    "watched",
    "protected",
    "broad",
    "layer",
    "raw",
    "no_terrain",
    "no_force",
    "tested",
    "stance15",
    "guard_MPE",
    "all_air",
    "no_peak",
    "no_curb",
    "guard_P_near",
    "additions",
    "prior_only",
)


def records(archive, root):
    folder = root / PARENT
    chk = read(folder / "checksums.json")
    if any(digest(folder / k) != v for k, v in chk.items()):
        raise ValueError("changed gait receipt")
    receipt = read(folder / "receipt.json")
    if receipt["archive_sha256"] != ARCHIVE_SHA256 or receipt["source"] != digest(
        root / "bridge-r1/checksums.json"
    ):
        raise ValueError("source changed")
    rows = validate(root)
    if members(archive) != {k: r["member"] for k, r in rows.items()}:
        raise ValueError("changed inventory")
    return rows


def frozen(root, name, n, key):
    z = np.zeros(n, bool)
    for r in read_csv(root / PARENT, "baseline.csv"):
        if r["take"] == name:
            z[int(r["start"]) : int(r["end"])] = True
    if key != "base":
        for r in read_csv(root / PARENT, "changes.csv"):
            if r["take"] == name and r["arm"] == key:
                z[int(r["start"]) : int(r["end"])] = r["action"] == "gain"
    return z


def acquire(t, s):
    new, flags, air = variants(t, s)
    from .gait_local import audit

    masks = {**s.masks, "net": s.sweep["net"], **new}
    extra, probes = audit(t, s, masks, flags)
    return {**masks, **extra}, {**flags, **probes}, air


def compare(m, t, masks, core):
    base = masks["base"]
    if not core.any():
        raise ValueError("empty trial")

    def count(y):
        return int((core & y).sum())

    row = {}
    previous = long_mask(base, t.cuts, m.dt)
    for name in COMPACT:
        y = masks[name]
        # Full continuity also needs every adjacent pair within the core.
        joined = bool(y[core].all() and not np.any(t.cuts[1:] & core[1:] & core[:-1]))
        row[name + "_kept"] = count(y)
        row[name + "_full"] = int(joined)
        row[name + "_gain"] = count(y & ~base)
        row[name + "_loss"] = count(base & ~y)
        row[name + "_new"] = int(joined and not base[core].all())
        child = long_mask(y, t.cuts, m.dt)
        row[name + "_long"] = count(child)
        row[name + "_new_long"] = count(child & ~base)
        row[name + "_exposed_long"] = count(child & ~previous)
    return row


def raw(job):
    archive, root, source, refs = job
    m, _ = load(archive, source["member"])
    if m.sha256 != source["sha256"] or m.take != source["take"]:
        raise ValueError("take")
    name = m.take
    fam = source["family"]
    rel = Path("masks") / (name + ".npz")
    old = load_arrays(root / "bridge-r1" / rel)
    t = trace(m, old)
    s = plan(m, t)
    risk = risk_flags(
        m, refs, load_arrays(root / "probes-r1" / rel), load_arrays(root / "local-r2" / rel), old
    )
    masks, flags, _ = acquire(t, s)
    base = masks["base"]
    if fam == "run":
        for key in ("base", "MPE"):
            np.testing.assert_array_equal(masks[key], frozen(root, name, len(base), key))
    results = []

    def put(k, **r):
        results.append((k, dict(take=name, family=fam, **r)))

    for k, y in masks.items():
        if fam != "run" and k not in COMPACT:
            continue
        put("by_take", arm=k, **paired(base, y, t.cuts, m.dt))
        if fam == "run":
            for action, v in (("gain", y & ~base), ("loss", base & ~y)):
                for a, b in ranges(v, cut_edges=t.cuts):
                    put("changes", arm=k, action=action, start=a, end=b, frames=b - a)
        for tag, flag in {**risk, **{"watch_" + k: v for k, v in flags.items()}}.items():
            if not flag.any():
                continue
            put(
                "risks",
                arm=k,
                reference=tag,
                frames=int(flag.sum()),
                base=int((base & flag).sum()),
                kept=int((y & flag).sum()),
                gain=int((y & ~base & flag).sum()),
                loss=int((base & ~y & flag).sum()),
            )
    return results


def raw_study(archive, root, items, workers):
    refs = read_refs(ROOT, items)
    jobs = [(archive, root, r, refs[k]) for k, r in items.items() if r["family"] in ("run", "obstacles")]
    data = {k: [] for k in ("by_take", "changes", "risks")}
    for result in parallel(raw, jobs, workers):
        for key, row in result:
            data[key].append(row)
    data["summary"] = grouped(data["by_take"], ("family", "arm"), skip=("take",))
    data["exposure"] = grouped(data["risks"], ("family", "arm", "reference"), skip=("take",))
    return data


def ik_grid():
    for hz, p in product((30, 60, 120), (0.0, 0.24, 0.5, 0.8)):
        for name, levels in (
            ("gravity", (0,)),
            ("hover", (0,)),
            ("stall", (0,)),
            ("opposed", (0.2, 0.275, 0.45, 0.75)),
            ("oscillate", (0.0016, 0.004)),
            ("lateral", (0.2, 0.3)),
        ):
            for rise in levels:
                yield "flight", name, rise, hz, p, {}
        for gap, mode in product((0.003, 0.005, 0.009, 0.011, 0.021), ("gravity", "stall")):
            yield "low", mode, 0, hz, p, dict(low_gap=gap, clearance=0.08)
        for name, H in (
            ("curb", (10, 20, 21, 30, 40, 44, 45, 46, 50, 60, 80, 170)),
            ("box", (21, 40, 50, 80)),
            ("stair", (21, 30, 40, 60, 80, 170)),
        ):
            for rise, sign in product(H, (-1, 1)):
                yield "terrain", name, 0.001 * rise * sign, hz, p, {}
        for rise in (21, 30, 40):
            yield "toe", "toe", 0.001 * rise, hz, p, {}
        if p == 0:
            for rise, count in product((21, 30, 40, 50, 80, 170), (8, 10, 14)):
                yield "plateau", "box", 0.001 * rise, hz, p, dict(count=count, repeats=3)
            for rise in (1, 3, 5, 8, 10, 20):
                yield "slope", "ramp", rise * 0.001, hz, p, {}


def ik(job):
    panel, name, rise, hz, p, kwargs = job
    row = dict(
        panel=panel,
        kind=name,
        value=rise,
        hz=hz,
        phase=p,
        plateau=kwargs.get("count", 0),
        floor_mm=int(round(1000 * kwargs.get("low_gap", 0.0))),
    )
    c = sequence(name, rise, hz, phase=p, **kwargs)
    m = c.motion
    t = trace(m)
    s = plan(m, t)
    masks, flags, _ = acquire(t, s)
    support = c.support
    if panel in ("terrain", "toe", "plateau", "slope"):
        # Evaluate only changes in the true floor. Count shifted but stable
        # landings separately; a correct constant translation may keep them.
        if panel == "toe":
            core = c.transition
        else:
            next_z = np.roll(c.level, -1)
            diff = np.flatnonzero(np.abs(c.level - next_z) > 1e-8)
            core = (c.phase > 1e-6) & np.isin(c.step, c.step[diff[diff < len(c.step) - 1]])
            if name == "ramp":
                core &= c.transition
            if name == "curb":
                core |= support
        shifted = support & (np.abs(c.level) > 0.001)
    else:
        core = c.air
        shifted = np.zeros_like(core)
    if not core.any():
        raise ValueError("no control target")
    off = shifted & (np.abs(t.f["plane"] - c.level) > 0.020 + 1e-9)
    forces = np.zeros((len(core), 3))
    forces[1:-1] = required(t.com, m.dt)
    row.update(
        frames=int(core.sum()),
        turns=len(list(ranges(core))),
        inside=int((core & c.loaded).sum()),
        contact=int((core & t.contact).sum()),
        shifted=int(shifted.sum()),
        off=int(off.sum()),
        peak=finite(norm(forces[core]).max()),
        quality=int(((t.f["quality"] != 0) & core).sum()),
        terrain=int(((t.f["terrain"] != 1) & core).sum()),
        visible=int((s.flags["seen"] & core).sum()),
        geometry=int((flags["geometry"] & core).sum()),
        force=int((flags["force"] & core).sum()),
    )
    row.update(compare(m, t, masks, core))
    for key in COMPACT:
        y = masks[key]
        row[key + "_wrong"] = int((off & y).sum())
        row[key + "_level"] = int((shifted & y).sum())
        row[key + "_outside"] = int((~core & ~shifted & ~y & masks["base"]).sum())
    return row


def ik_study(workers):
    data = list(parallel(ik, list(ik_grid()), workers))
    rows = [dict(trials=1, **r) for r in data]
    return dict(
        cases=data,
        summary=grouped(
            rows, ("panel", "kind", "value", "floor_mm"), skip=("hz", "phase", "plateau", "peak")
        ),
    )


def study(archive, root, dest, workers, panel):
    if dest.exists() or not 1 <= workers <= 4:
        raise ValueError("output path or workers")
    now = perf_counter()
    env = environment()
    items = records(archive, root)
    if panel == "raw":
        data = raw_study(archive, root, items, workers)
    elif panel == "ik":
        data = ik_study(workers)
    else:
        from .gait_trials import study as trials

        data = trials(archive, root, items, workers, panel)
    save(
        dest,
        data,
        dict(
            panel=panel,
            environment=env,
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            parent=digest(root / PARENT / "checksums.json"),
            workers=workers,
            elapsed_s=round(perf_counter() - now, 2),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--panel", choices=("raw", "ik", "single", "batch"), required=True)
    p.add_argument("--workers", type=int, default=2)
    study(**vars(p.parse_args()))
