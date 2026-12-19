"""Check local height-change review against real obstacle sequences and controlled changes.

Replay the same Run probes, additional disjoint transitions, and slower IK.
No level flag is allowed to change the frozen inputs to a detector.
"""

from __future__ import annotations

import argparse
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import risk_flags, summarize, validate
from .core import digest, read, write
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import ROOT, grouped, read_refs, table
from .run_balance import refine
from .run_bound import risk_variants
from .run_flight import trace
from .run_levels import witnesses
from .run_phase_controls import evaluate
from .run_phase_trials import persistent_step, verified
from .scene_controls import _motion, _ramp, control_motion
from .shallow_audit import make

PANELS = ("base", "fit_support", "fit_attach", "rms_attach", "unloaded_attach")
SPLITS = ("run", "obstacles")
SEED = 24013
PRIMARY = "run-phase-step-r1"


def real(job):
    archive, root, record, refs = job
    name = record["take"]
    m, _ = load(archive, record["member"])
    if m.sha256 != record["sha256"] or m.take != name:
        raise ValueError("unmatched input")
    rel = Path("masks") / (name + ".npz")
    frozen = load_arrays(root / "bridge-r1" / rel)
    t = trace(m, frozen)
    masks, details = evaluate(m, t)
    flags = witnesses(m, t)
    refs = risk_flags(
        m, refs, load_arrays(root / "probes-r1" / rel), load_arrays(root / "local-r2" / rel), frozen
    )
    receipts = []
    counters = []
    for key, y in masks.items():
        a = y & ~t.keep
        group = dict(take=name, family=record["family"], method=key)
        for kind, signal in refs.items():
            if signal.any():
                counters.append(
                    dict(
                        **group,
                        reference=kind,
                        denominator=int(signal.sum()),
                        inherited=int((t.keep & signal).sum()),
                        new=int((a & signal).sum()),
                        after=int((y & ~flags["all"] & signal).sum()),
                        new_after=int((a & ~flags["all"] & signal).sum()),
                    )
                )
        if key not in PANELS and key not in ("RE", "RP", "sole5"):
            continue
        for guide, block in {"none": np.zeros_like(y), **flags}.items():
            receipts.append(
                dict(
                    **group,
                    review=guide,
                    events=len(details),
                    flagged=int(block.sum()),
                    inherited_review=int((t.keep & block).sum()),
                    extra_review=int((a & block).sum()),
                    **summarize(y & ~block, t.cuts, m.dt),
                )
            )
    return receipts, counters


def read_csv(root, name):
    with (root / name).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def choose(root, records, archive):
    checks = read(root / PRIMARY / "checksums.json")
    if set(checks) != {"trials.csv", "strata.csv", "summary.csv", "receipt.json"} or any(
        digest(root / PRIMARY / f) != v for f, v in checks.items()
    ):
        raise ValueError("changed step results")
    source = read(root / PRIMARY / "receipt.json")
    if source["archive_sha256"] != ARCHIVE_SHA256 or source["source"] != digest(
        root / "bridge-r1/checksums.json"
    ):
        raise ValueError("unpaired step results")
    first = read_csv(root / PRIMARY, "trials.csv")
    candidates = verified(root, "run-phase-r1")
    rng = np.random.default_rng(SEED)
    for take in sorted(r["take"] for r in records.values() if r["family"] == "run"):
        starts = [int(r["start"]) for r in first if r["take"] == take and r["mode"] == "source"]
        more = [
            r
            for r in candidates
            if r["take"] == take
            and r["baseline"] != r["frames"]
            and int(r["frames"]) >= 3
            and r["flanked"] == "1"
        ]
        reserve = []
        for i in rng.permutation(len(more)):
            row = more[i]
            a, b = int(row["start"]), int(row["end"])
            if all(abs(a - j) >= 45 for j in starts) and all(abs(a - j) >= 90 for j, _ in reserve):
                reserve.append((a, b))
                if len(reserve) == 12:
                    break
        if len(starts) != 20 or len(reserve) != 12:
            raise ValueError("paired selection")
        for a in starts:
            ref = [r for r in first if r["take"] == take and int(r["start"]) == a]
            if len(ref) != 12:
                raise ValueError("position alignment")
            yield archive, records[take], "initial", a, int(ref[0]["end"]), {r["mode"]: r for r in ref}
        for a, b in sorted(reserve):
            yield archive, records[take], "additional", a, b, {}


@lru_cache(maxsize=1)
def original(path, take, member, sha):
    m, _ = load(path, member)
    if m.take != take or m.sha256 != sha:
        raise ValueError("changed source")
    return m


def values(t, versions, checks, focus, mixed):
    row = dict(cases=1, frames=int(focus.sum()), mixed=int(mixed.sum()))
    for key, mask in versions.items():
        row[key + "_in"] = int((focus & mask).sum())
        row[key + "_full"] = int(mask[focus].all())
        row[key + "_added"] = int((focus & mask & ~t.keep).sum())
        row[key + "_mixed"] = int((mixed & mask).sum())
        for guide, block in checks.items():
            out = mask & ~block
            row[key + "_" + guide + "_kept"] = int((focus & out).sum())
            row[key + "_" + guide + "_added"] = int((focus & out & ~t.keep).sum())
            row[key + "_" + guide + "_outside"] = int((~focus & mask & block).sum())
            row[key + "_" + guide + "_mixed"] = int((mixed & out).sum())
    return row


def interventions(job):
    path, r, group, a, b, reference = job
    m = original(path, r["take"], r["member"], r["sha256"])
    sizes = (30, 40) if group == "initial" else (20, 30, 40, 60)
    result = []
    for mm, sign in product(sizes, (1, -1)):
        changed = persistent_step(m, a, b, 0.001 * mm * sign)
        t = trace(changed)
        proposal, _ = refine(changed, t, full=False)
        extra = risk_variants(t, proposal)
        y = {k: v for k, v in {"base": t.keep, **proposal, **extra}.items() if k in PANELS}
        focus = np.zeros_like(t.keep)
        focus[a:b] = True
        summary = values(t, y, witnesses(changed, t), focus, np.zeros_like(focus))
        direction = "up" if sign == 1 else "down"
        if mm == 40 and reference:
            old = reference[direction + "40"]
            for k in PANELS:
                if (
                    int(old[k + "_add"]) != summary[k + "_added"]
                    or int(old[k + "_full"]) != summary[k + "_full"]
                ):
                    raise ArithmeticError("full scan differs from earlier intervention")
        result.append(
            dict(take=m.take, start=a, end=b, cohort=group, direction=direction, rise_mm=mm, **summary)
        )
    return result


def scenarios():
    for fps in (30, 60, 120):
        for direction, mm, step in product(
            ("up", "down"), (0, 20, 30, 40, 45, 60, 80, 170), (0.52, 1.14, 3.5)
        ):
            yield "step", fps, 1, direction, mm, step
        for mm in (3, 6, 12, 24, 40, 60, 80):
            for width in (0.25, 0.60):
                yield "stationary", fps, 0, "rise", mm, width
        for mm in (10, 20, 30, 40):
            yield "drift", fps, 1, "flat_translation", mm, 1.14
        for case in (
            "single_lift",
            "alternating_lift",
            "squat",
            "flat_steps",
            "ballistic",
            "ground_hands",
            "static",
        ):
            yield "negative", fps, 0, case, 0, 0


def scenario(job):
    label, fps, n, direction, mm, step = job
    if label == "stationary":
        m = control_motion("static", fps)
        raw = m.raw.copy()
        raw[:, 2] += mm * 0.001 * (_ramp(m.time, 2, step) - _ramp(m.time, 2.5 + step, step))
        m = _motion(m, m.nodes, raw, fps)
        focus = (m.time > 2) & (m.time < 2.5 + 2 * step)
        mixed = (m.time > 2 + step) & (m.time < 2.5 + step)
    else:
        m, focus, mixed = make(job)
    t = trace(m)
    checks = witnesses(m, t)
    return dict(
        case=label,
        direction=direction,
        fps=fps,
        rise_mm=mm,
        duration=step,
        **values(t, {"base": t.keep}, checks, focus, mixed),
    )


def study(archive, root, dest, workers):
    if dest.exists() or not 1 <= workers <= 4:
        raise ValueError("output or worker count")
    tic = perf_counter()
    env = environment()
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("source inventory")
    refs = read_refs(ROOT, records)
    jobs = list(choose(root, records, archive))
    originals = [(archive, root, r, refs[r["take"]]) for r in records.values() if r["family"] in SPLITS]
    if len(originals) != 21:
        raise ValueError("cohort")
    reviewed, proxies, trials = [], [], []
    for group, flags in parallel(real, originals, workers):
        reviewed.extend(group)
        proxies.extend(flags)
        print(group[0]["take"], round(perf_counter() - tic, 2), flush=True)
    analytic = list(parallel(scenario, list(scenarios()), workers))
    for i, batch in enumerate(parallel(interventions, jobs, workers), 1):
        trials.extend(batch)
        if i % 4 == 0:
            print(i, "positions", len(trials), "replays", round(perf_counter() - tic, 1), flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    table(dest, "by_take", reviewed)
    table(dest, "summary", grouped(reviewed, ("family", "method", "review"), skip=("take",)))
    table(dest, "references", proxies)
    table(dest, "risk", grouped(proxies, ("family", "method", "reference"), skip=("take",)))
    table(dest, "trials", trials)
    table(
        dest,
        "interventions",
        grouped(trials, ("cohort", "rise_mm"), skip=("take", "direction", "start", "end")),
    )
    table(dest, "controls", analytic)
    table(
        dest, "topology", grouped(analytic, ("case", "rise_mm"), skip=("direction", "fps", "duration"))
    )
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="review_overlay_only",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            seed=SEED,
            parents={d: digest(root / d / "checksums.json") for d in (PRIMARY, "run-phase-r1")},
            references={
                n: digest(ROOT / n) for n in ("anchors.csv", "extension.csv", "corrections.csv")
            },
            recordings=len(originals),
            locations=len(jobs),
            trials=len(trials),
            controls=len(analytic),
            workers=workers,
            wall_s=round(perf_counter() - tic, 3),
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    study(args.archive, args.root, args.dest, args.workers)
