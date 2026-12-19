"""Measure multi-stride reconstruction against the frozen CJH decisions.

Emits source counts and intervals. Does not modify cleaning or training indexes.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import risk_flags
from .core import digest, ranges
from .gait_contrasts import generate, grid, targets
from .gait_dynamics import norm, required
from .gait_sequence import variants
from .gait_study import PARENT, frozen, records
from .gait_trials import get, jobs, perturb
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256
from .lafan_report import ROOT, grouped, read_refs
from .run_flight import finite, gap_runs, trace
from .run_gait import plan
from .run_gait_report import long_mask, paired, save

SELECTED = (
    "original",
    "one",
    "chain2",
    "chain3",
    "union",
    "union_estimate",
    "signed",
    "signed_add",
    "phase",
    "phase_direct",
    "entire",
    "union_near",
    "no_heel",
    "no_normal",
    "no_ankle",
    "union_direct",
    "all_normal",
)


def sample(m, t, s):
    masks, w, groups = variants(m, t, s, multi=True)
    for k in ("P", "MPE"):
        masks[k] = s.masks[k]
    return masks, w, groups


def marks(t, s, w):
    f = s.flags
    return dict(
        quality=t.f["quality"] != 0,
        scene=~t.x["eligible"],
        ground=s.parent.flags["all"] | ~t.schedule.gate,
        blind=w["blind"],
        missing_heel=w["missing"],
        elevation=w["level"],
        incline=w["rising"],
        pitch=w["heel"],
        hover=w["steady"],
        bias=w["bias"],
        shear=w["pair"] | w["spin"],
        normal=w["normal"],
        sustained=w["sustained"],
        phase=w["phase"],
        coherent=w["coherent"],
        force=w["local_force"],
        repeated=w["weight"],
        peak=w["single"],
        load=f["risk"],
        unassigned=f["unassigned"],
        outside=~f["seen"],
        fit=~w["union_fit"],
        all_reject=f["rejected"],
        split=f["disagree"],
        one_fit=~w["fit"],
        all_rolling=f["rolling"],
    )


def gaps(t, s, w, masks):
    """Every interval lost in the candidate and all original gaps, with overlaps."""
    base = masks["original"]
    chosen = masks["phase"]
    reasons = marks(t, s, w)
    for arm, y, comparison in (("original", base, chosen), ("phase", chosen, base)):
        for left, a, b, right, cut in gap_runs(y, t.cuts):
            z = slice(a, b)
            counts = {k: int(mask[z].sum()) for k, mask in reasons.items()}
            closed = not cut and bool(comparison[a - 1 : b + 1].all())
            if cut:
                first = "cut"
            elif closed and arm == "original":
                first = "joined"
            else:
                first = next(
                    (
                        key
                        for key in reasons
                        if key not in ("one_fit", "all_rolling", "all_reject", "split") and counts[key]
                    ),
                    "flank",
                )
            yield dict(
                arm=arm,
                start=a,
                end=b,
                frames=b - a,
                cut=int(cut),
                left=a - left,
                right=right - b,
                through=int(closed),
                partial=int(not closed and b > a and comparison[z].any()),
                first=first,
                **counts,
            )


def raw(job):
    archive, root, r, ref = job
    m, t = get(archive, root, r["member"], r["take"], r["sha256"])
    s = plan(m, t)
    masks, w, groups = sample(m, t, s)
    base = masks["original"]
    run = r["family"] == "run"
    rel = Path("masks") / (m.take + ".npz")
    src = risk_flags(
        m,
        ref,
        load_arrays(root / "probes-r1" / rel),
        load_arrays(root / "local-r2" / rel),
        load_arrays(root / "bridge-r1" / rel),
    )
    if run:
        for k in ("base", "MPE", "P"):
            np.testing.assert_array_equal(s.masks[k], frozen(root, m.take, len(t.keep), k))
        src.update({"test_" + k: v for k, v in marks(t, s, w).items()})
    results = []

    def put(key, **values):
        results.append((key, dict(take=m.take, family=r["family"], **values)))

    parent = long_mask(base, t.cuts, m.dt)
    if run:
        for row in groups:
            put("sequences", **row)
        for row in gaps(t, s, w, masks):
            put("gaps", **row)
        for k, mask in marks(t, s, w).items():
            for a, b in ranges(mask, cut_edges=t.cuts):
                put("flags", flag=k, start=a, end=b)
    for k, y in masks.items():
        if not run and k not in SELECTED:
            continue
        put("by_take", arm=k, **paired(base, y, t.cuts, m.dt))
        if run:
            for action, delta in (("gain", y & ~base), ("loss", base & ~y)):
                for a, b in ranges(delta, cut_edges=t.cuts):
                    put("changes", arm=k, action=action, start=a, end=b, frames=b - a)
        if k not in SELECTED:
            continue
        child = long_mask(y, t.cuts, m.dt)
        for label, mask in src.items():
            if not mask.any():
                continue
            put(
                "risks",
                arm=k,
                reference=label,
                frames=int(mask.sum()),
                base=int((mask & base).sum()),
                kept=int((mask & y).sum()),
                gain=int((mask & y & ~base).sum()),
                loss=int((mask & base & ~y).sum()),
                long=int((mask & child).sum()),
                new_long=int((mask & child & ~parent).sum()),
            )
    return results


def raw_study(archive, root, items, workers):
    refs = read_refs(ROOT, items)
    tasks = [
        (archive, root, r, refs[k]) for k, r in items.items() if r["family"] in ("run", "obstacles")
    ]
    sets = defaultdict(list)
    for block in parallel(raw, tasks, workers):
        for k, row in block:
            sets[k].append(row)
    sets["summary"] = grouped(sets["by_take"], ("family", "arm"), skip=("take",))
    sets["exposure"] = grouped(sets["risks"], ("family", "arm", "reference"), skip=("take",))
    group = defaultdict(list)
    for row in sets["gaps"]:
        group[(row["arm"], row["first"])].append(row["frames"])
    sets["causes"] = [
        dict(arm=k, first=why, gaps=len(v), frames=sum(v), up_to_three=sum(x <= 3 for x in v))
        for (k, why), v in group.items()
    ]
    return dict(sets)


def metrics(t, masks, core, support, wrong, *, methods=SELECTED):
    if not core.any():
        raise ValueError("empty event")
    relevant = {}
    dt = float(t.f["dt"])
    if not methods or methods[0] != "original":
        raise ValueError("first method must be original")
    for name in methods:
        y = masks[name]
        continuous = y[core].all() and not (t.cuts[1:] & core[1:] & core[:-1]).any()
        long = long_mask(y, t.cuts, dt)
        if name == "original":
            base = y
            full = continuous
            previous = long
        fields = dict(
            kept=core & y,
            gain=core & y & ~base,
            loss=core & ~y & base,
            long=core & long,
            exposed=core & long & ~previous,
            fresh=core & long & ~base,
            support=support & y,
            support_gain=support & y & ~base,
            wrong=wrong & y,
            wrong_long=wrong & long,
        )
        key = name + "_"
        relevant[key + "full"] = int(continuous)
        relevant[key + "new"] = int(continuous and not full)
        relevant.update({key + k: int(v.sum()) for k, v in fields.items()})
    return relevant


def ik(job):
    panel, kind, value, hz, p, kw = job
    c = generate(job)
    m = c.motion
    t = trace(m)
    s = plan(m, t)
    masks, w, _ = sample(m, t, s)
    core, support = targets(c, panel, kind)
    wrong = support & (~np.isfinite(t.f["plane"]) | (np.abs(t.f["plane"] - c.level) > 0.020 + 1e-9))
    row = dict(
        panel=panel,
        kind=kind,
        value=value,
        hz=hz,
        phase=p,
        steps=kw.get("count", 0),
        stride=kw.get("stride", 12),
        airtime=kw.get("airtime", 5),
        gap_mm=int(round(kw.get("low_gap", 0) * 1000)),
        pitch_mm=round(kw.get("pitch_heel", 0) * 1000),
        frames=int(core.sum()),
        stance=int(support.sum()),
        wrong=int(wrong.sum()),
        loaded=int((core & c.loaded).sum()),
        visible=int((core & np.isfinite(t.z).all(1)).sum()),
        quality=int((core & (t.f["quality"] != 0)).sum()),
        original_outside=int((~core & ~support & masks["original"]).sum()),
        union_outside_loss=int((~core & ~support & masks["original"] & ~masks["union"]).sum()),
    )
    row.update(metrics(t, masks, core, support, wrong))
    for k in (
        "level",
        "heel",
        "missing",
        "blind",
        "rising",
        "spin",
        "normal",
        "steady",
        "pulse",
        "danger",
        "unverified",
    ):
        row["seen_" + k] = int((core & w[k]).sum())
    return row


def intervene(job, *, methods=SELECTED, assess=None, edit=perturb):
    archive, root, r, mode, locations = job
    m, t = get(archive, root, r["member"], r["take"], r["sha256"])
    y = edit(m, t, locations, mode)
    scan = trace(y) if mode != "source" else t
    s = plan(y, scan)
    if assess is None:
        masks, w, _ = sample(y, scan, s)
    else:
        masks, w = assess(y, scan, s)
    rows = []
    ix = np.arange(len(m.frames))
    for it in locations:
        s1 = it.b + (mode == "abrupt22")
        s2 = it.v - 1 if mode.startswith("shift") else it.j - (mode == "abrupt22")
        core = (ix >= s1) & (ix < s2)
        support = (ix >= it.j) & (ix < it.toeoff) & mode.startswith("shift")
        # Check the invariants on the original edit coordinates, independent
        # of new cuts. Detection has no access to those coordinates.
        sl = slice(it.a - 1, it.v + 1)
        q = required(scan.com[sl], m.dt)
        delta = q - required(t.com[sl], m.dt)
        net = float(norm(delta.sum(0)))
        first = float(norm(np.arange(len(delta)) @ delta))
        if max(net, first) > 1e-9:
            raise ValueError("changed moment")
        cold = t.low_min[core] + (scan.com[core, 2] - t.com[core, 2])
        depth = int(mode[5:]) * 0.001 if mode.startswith("shift") else 0.0
        wrong = support & (
            ~np.isfinite(scan.f["plane"])
            | (np.abs(scan.f["plane"] - t.f["plane"] - depth) > 0.02 + 1e-9)
        )
        row = dict(
            take=m.take,
            group=it.group,
            index=it.index,
            mode=mode,
            start=s1,
            end=s2,
            frames=int(core.sum()),
            stance=int(support.sum()),
            wrong=int(wrong.sum()),
            net=net,
            first=first,
            peak=finite(norm(q[s1 - it.a : s2 - it.a]).max()),
            old_min_mm=finite(cold.min(), 1000),
            new_min_mm=finite(scan.low_min[core].min(), 1000),
            eligible=int((scan.x["eligible"] & core).sum()),
            contact=int((scan.contact & core).sum()),
            fits=int((w["union_fit"] & core).sum()),
            danger=int((w["danger"] & core).sum()),
        )
        row.update(metrics(scan, masks, core, support, wrong, methods=methods))
        rows.append(row)
    return rows


def reduce_rows(rows, cols, *, methods=SELECTED):
    keys = [
        key
        for key in rows[0]
        if key in ("frames", "stance", "wrong", "all_stance", "plane_error")
        or any(key.startswith(k + "_") for k in methods)
    ]
    return grouped([dict(**{k: r[k] for k in (*cols, *keys)}, cases=1) for r in rows], cols)


def study(archive, root, dest, workers, panel):
    if not 1 <= workers <= 4 or dest.exists():
        raise ValueError("output already present or invalid worker count")
    at = perf_counter()
    env = environment()
    items = records(archive, root)
    if panel == "raw":
        data = raw_study(archive, root, items, workers)
    else:
        sim = panel == "ik"
        task = ik if sim else intervene
        todo = list(grid() if sim else jobs(archive, root, items, panel))
        rows = []
        for index, ans in enumerate(parallel(task, todo, workers), 1):
            rows.extend([ans] if sim else ans)
            if index % 10 == 0 or index == len(todo):
                print(index, len(todo), len(rows), flush=True)
        data = dict(
            cases=rows,
            summary=reduce_rows(
                rows, ("panel", "kind", "value", "gap_mm", "pitch_mm") if sim else ("mode",)
            ),
        )
    save(
        dest,
        data,
        dict(
            panel=panel,
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            environment=env,
            parent=digest(root / PARENT / "checksums.json"),
            workers=workers,
            elapsed_s=round(perf_counter() - at, 2),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "root", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--panel", choices=("raw", "ik", "batch", "single"), required=True)
    study(**vars(p.parse_args()))
