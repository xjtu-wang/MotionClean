"""Independent counts of time gained in whole clips, with provenance for each gap."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import risk_flags, transitions, validate
from .core import digest, ranges, read, write
from .gait_dynamics import MODELS
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import ROOT, grouped, read_refs, table
from .run_flight import gap_runs, trace
from .run_gait import ARMS, plan
from .run_joint_report import recorded_source, structural
from .run_level_study import read_csv

JOINT = "run-joint-r1"


def references(root):
    ch = read(root / JOINT / "checksums.json")
    if not all(digest(root / JOINT / k) == v for k, v in ch.items()):
        raise ValueError("changed joint results")
    parent = recorded_source(root)
    changes = read_csv(root / JOINT, "changes.csv")
    return parent, [
        (r["take"], int(r["start"]), int(r["end"]), r["action"])
        for r in changes
        if r["arm"] == "CJH" and r["family"] == "run"
    ]


def check_source(name, base, expected, source, changes):
    rms = base.copy()
    for k, a, b in source:
        if k == name:
            rms[a:b] = True
    y = rms.copy()
    for k, a, b, action in changes:
        if k == name:
            if action not in ("gain", "loss") or not np.all(y[a:b] == (action == "loss")):
                raise ValueError("not a delta")
            y[a:b] = action == "gain"
    np.testing.assert_array_equal(y, expected)
    return rms


def long_mask(y, cuts, dt):
    from .wrench_report import split

    a, b = split(y, cuts)
    full = (b - a) * dt >= 2 - 1e-9
    diff = np.zeros(len(y) + 1, int)
    diff[a[full]] += 1
    diff[b[full]] -= 1
    return np.cumsum(diff[:-1]) > 0


def paired(base, y, cuts, dt):
    stats = structural(base, y, cuts, dt)
    change = transitions(base, y, cuts, dt)
    old = long_mask(base, cuts, dt)
    child = long_mask(y, cuts, dt)
    lost = int((old & ~y).sum())
    carried = int((old & y & ~child).sum())
    if (
        change["lost_from_two"] != lost + carried
        or old.sum() + change["old_short_now_two"] + change["new_now_two"] - lost - carried
        != stats["two_seconds"]
    ):
        raise ValueError("two-second accounting")
    return dict(**stats, **change, direct_loss=lost, shortened=carried)


def attempts(s):
    for k, v in s.masks.items():
        yield k, v
    for k, v in s.sweep.items():
        yield k, v
    for k, v in s.model_masks.items():
        yield "prior_" + k, v
    for k in ("P", "MP", "PE", "MPE"):
        yield k + "_with_review", s.masks[k] | s.review[k]


def gap_reason(t, s, y, a, b, cut):
    if cut:
        return "cut"
    if y[a - 1 : b + 1].all():
        return "connected"
    f = s.flags
    sl = slice(a, b)
    if t.f["quality"][sl].any():
        return "quality"
    if s.parent.flags["all"][sl].any():
        return "H"
    if not t.schedule.gate[sl].all() or not t.x["eligible"][sl].all():
        return "gate"
    if not np.isfinite(t.z[sl]).all():
        return "missing"
    if f["height"][sl].any():
        return "height"
    if not f["seen"][sl].all():
        return "no_cycle"
    if f["risk"][sl].any():
        return "load_or_reversal"
    if f["unassigned"][sl].any():
        return "no_air_or_roll"
    if f["rejected"][sl].any():
        return "local_reject"
    if f["disagree"][sl].any():
        return "local_split"
    if np.min(f["fit"][sl]) < 4:
        return "fit"
    if not y[a - 1] or not y[b]:
        return "flank"
    return "other"


def take(job):
    archive, root, r, refs, original = job
    m, _ = load(archive, r["member"])
    n = m.take
    if m.sha256 != r["sha256"] or n != r["take"]:
        raise ValueError("wrong raw source")
    rel = Path("masks") / (n + ".npz")
    frozen = load_arrays(root / "bridge-r1" / rel)
    t = trace(m, frozen)
    run = r["family"] == "run"
    s = plan(m, t, sweep=run)
    par = s.masks["base"]
    risk = risk_flags(
        m, refs, load_arrays(root / "probes-r1" / rel), load_arrays(root / "local-r2" / rel), frozen
    )
    if run:
        rms = check_source(n, t.keep, par, *original)
        np.testing.assert_array_equal(s.parent.masks["base"], rms)
    res = []

    def emit(k, **row):
        res.append((k, dict(take=n, **row)))

    for key, y in attempts(s):
        if not run and key not in ARMS:
            continue
        stats = paired(par, y, t.cuts, m.dt)
        emit("by_take", family=r["family"], arm=key, **stats)
        if key in ARMS:
            for label, flag in risk.items():
                if flag.any():
                    emit(
                        "references",
                        family=r["family"],
                        arm=key,
                        reference=label,
                        frames=int(flag.sum()),
                        baseline=int((flag & par).sum()),
                        kept=int((flag & y).sum()),
                        gain=int((flag & y & ~par).sum()),
                        loss=int((flag & ~y & par).sum()),
                    )
        if not run:
            continue
        for k, delta in (("gain", y & ~par), ("loss", ~y & par)):
            for a, b in ranges(delta, cut_edges=t.cuts):
                emit("changes", arm=key, action=k, start=a, end=b, frames=b - a)
        if key in ARMS:
            for label, flag in s.flags.items():
                if flag.dtype.kind != "b":
                    continue
                emit(
                    "exposure",
                    arm=key,
                    evidence=label,
                    frames=int(flag.sum()),
                    kept=int((flag & y).sum()),
                    base=int((flag & par).sum()),
                    gain=int((flag & y & ~par).sum()),
                    loss=int((flag & ~y & par).sum()),
                )
    if run:
        for c in s.periods:
            emit("cycles", **c)
        for f in s.flights:
            a, b = f["start"], f["end"]
            emit("flights", **f, **{key: int(mask[a:b].sum()) for key, mask in s.masks.items()})
        for i, (left, a, b, right, cut) in enumerate(gap_runs(par, t.cuts)):
            detail = {}
            for key, v in s.masks.items():
                detail[key + "_joined"] = int(not cut and v[a - 1 : b + 1].all())
                detail[key + "_new"] = int(v[a:b].sum())
            emit(
                "gaps",
                gap=i,
                start=a,
                end=b,
                frames=b - a,
                cut=int(cut),
                left=a - left,
                right=right - b,
                cause=gap_reason(t, s, s.masks["MPE"], a, b, cut),
                **detail,
            )
        for a, b in ranges(par, cut_edges=t.cuts):
            emit("baseline", start=a, end=b, frames=b - a)
        for p in np.flatnonzero(t.cuts):
            emit("cuts", frame=int(p))
    return res


def save(dest, sets, receipt):
    dest.mkdir(parents=True, exist_ok=False)
    for k, entries in sets.items():
        table(dest, k, entries)
    write(dest / "receipt.json", receipt)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


def study(archive, root, dest, workers):
    if dest.exists() or not 1 <= workers <= 4:
        raise ValueError("output path or workers")
    env = environment()
    ts = perf_counter()
    original = references(root)
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("source changed")
    refs = read_refs(ROOT, records)
    keys = (
        "by_take",
        "cycles",
        "flights",
        "gaps",
        "baseline",
        "cuts",
        "references",
        "exposure",
        "changes",
    )
    data = {k: [] for k in keys}
    jobs = [
        (archive, root, r, refs[k], original)
        for k, r in records.items()
        if r["family"] in ("run", "obstacles")
    ]
    for rows in parallel(take, jobs, workers):
        print(rows[0][1]["take"], round(perf_counter() - ts, 2), flush=True)
        for kind, row in rows:
            data[kind].append(row)
    data["summary"] = grouped(data["by_take"], ("family", "arm"), skip=("take",))
    par = next(r for r in data["summary"] if r["family"] == "run" and r["arm"] == "base")
    if (par["frames"], par["kept"], par["clips"], par["two_seconds"]) != (28960, 23632, 1680, 10018):
        raise ValueError("CJH changed")
    data["risk"] = grouped(data["references"], ("family", "arm", "reference"), skip=("take",))
    data["flags"] = grouped(data["exposure"], ("arm", "evidence"), skip=("take",))
    data["reasons"] = grouped(
        [
            dict(
                cause=r["cause"],
                gaps=1,
                frames=r["frames"],
                **{k: r[k] for k in r if k.endswith("_joined")},
            )
            for r in data["gaps"]
        ],
        ("cause",),
    )
    save(
        dest,
        data,
        dict(
            environment=env,
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            parent=digest(root / JOINT / "checksums.json"),
            models=MODELS,
            arms=ARMS,
            takes=len(jobs),
            periods=len(data["cycles"]),
            workers=workers,
            wall_s=round(perf_counter() - ts, 2),
        ),
    )


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    study(**vars(p.parse_args()))
