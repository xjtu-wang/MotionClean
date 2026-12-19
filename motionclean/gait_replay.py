"""Paired diagnostic replay from pinned motion evidence, separate from scoring labels.

The source archive stays on the compute host. All foot orientation observables
are recomputed from the unedited BVH for translation-only edits. For analytic
controls they are read from the actual generated joint positions.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, ranges
from .gait_admission import DETAIL, EXPLAIN, MAIN, classify
from .gait_bank import check, inputs, restore
from .gait_certificate import available
from .gait_challenge import build, controls
from .gait_consistency import assess
from .gait_costs import decode_summary, report
from .gait_impact import pitch_ratio
from .gait_sequence_study import metrics, reduce_rows
from .gait_study import PARENT, records
from .inventory import environment, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped
from .run_gait_report import long_mask, paired, save

TRIALS = (
    "original",
    "phase",
    "surface",
    "graded",
    "located",
    "partial",
    "screen",
    "limited",
    "conic",
    "supported",
    "selected",
    "guarded",
)
GAPS = ("phase", "screen", "selected")
RAW = TRIALS + (
    "observed",
    "resolved",
    "anchors",
    "open_pitch",
    "no_open",
    "no_visible_depth",
    "depth22",
    "depth25",
    "partial_strict",
    "partial_time",
    "partial_upper",
    "partial_weak",
    "partial_noprior",
    "alone25",
    "joint25",
    "floor_partial",
    "hard",
    "screen_weak",
    "screen_upper",
    "without_cone",
    "prior",
    "with_review",
    "without_impulse",
    "without_impact",
    "no_fit",
    "one_cycle",
    "two_plus",
)


@lru_cache(1)
def simulated():
    return list(controls())


@lru_cache(2)
def catalog(archive):
    return members(archive)


@lru_cache(21)
def sensor(archive, name):
    m, _ = load(archive, catalog(archive)[name])
    return pitch_ratio(m)


@lru_cache(21)
def heights(archive, name):
    from .gait_levels import relative

    return relative(load(archive, catalog(archive)[name])[0])


@lru_cache(21)
def orientation(archive, name):
    from .gait_rim import axes

    return axes(load(archive, catalog(archive)[name])[0])


@lru_cache(21)
def posture(archive, name):
    from .gait_anchor import pose

    return pose(load(archive, catalog(archive)[name])[0])


def evidence(archive, folder, panel, row):
    index = row["index"]
    stored = restore(folder / "measure" / f"{index:05d}.npz", row["measure"])
    t, s, w, local, derived = inputs(stored)
    # Neither condition nor event coordinates enter assess().
    if panel == "ik":
        c = build(simulated()[index])
        ratio = pitch_ratio(c.motion)
    else:
        c = None
        ratio = sensor(archive, row["info"][0]["take"])
    d = assess(t, s, w, local, derived, ratio)
    np.testing.assert_array_equal(d.masks["phase"], stored["masks"]["phase"])
    d.masks["original"] = s.masks["base"]
    return (t, s, w, local, derived), d, c


def read_truth(folder, row):
    return restore(folder / "truth" / f"{row['index']:05d}.npz", row["truth"])


def suite(extended):
    """Decision arms, per-Run details, gap ablations and the flag ledger."""
    if extended == "end":
        from .gait_truncation import ARMS

        gaps = ("incomplete", "truncated")
    elif extended == "anchor":
        from .gait_anchor import ARMS

        gaps = ("bracketed_low", "stationary")
    elif extended == "change":
        from .gait_change import ARMS

        gaps = ("propagate", "settled")
    elif extended == "reach":
        from .gait_reach import ARMS

        gaps = ("bounded_foot", "propagate")
    elif extended == "rigid":
        from .gait_rigid import ARMS

        gaps = ("paired", "bounded_foot")
    elif extended == "model":
        from .gait_mass_controls import ARMS

        gaps = ("both_halves", "any_prior")
    elif extended == "joint":
        from .gait_clearance import JOINT as ARMS

        gaps = ("joint", "joint_strict")
    elif extended == "clearance":
        from .gait_clearance import ARMS

        gaps = ("clearance", "clearance_strict")
    elif extended == "pivot":
        from .gait_pivot import ARMS

        gaps = ("moving", "moving_strict")
    elif extended == "tilt":
        from .gait_tilt import METHODS as ARMS

        gaps = ("relative", "uncalibrated")
    elif extended == "rim":
        from .gait_rim import ARMS

        gaps = ("rim_guard", "rim_strict")
    elif extended == "edge":
        from .gait_transition import ARMS

        gaps = ("anchored", "transfer")
    elif extended == "level":
        from .gait_levels import ARMS

        gaps = ("landing",)
    elif extended == "air":
        from .gait_air import ARMS

        gaps = ("air", "boundary")
    elif extended is True:
        return MAIN, DETAIL, EXPLAIN, "bounded"
    elif extended is False:
        return TRIALS, RAW, GAPS, "selected"
    else:
        raise ValueError("unexpected replay family")
    return ARMS, ARMS, gaps, gaps[0]


def raw_output(t, s, d, info, ref, *, extended=False):
    methods, details, gap_arms, shown = suite(extended)
    out = defaultdict(list)
    run = info["family"] == "run"
    base = s.masks["base"]
    dt = float(t.f["dt"])
    before = long_mask(base, t.cuts, dt)
    header = dict(take=info["take"], family=info["family"])
    if extended == "rigid":
        for radius, signal in d.scores["rigid"].items():
            out["observed"].append(
                dict(
                    **header,
                    radius_mm=int(radius * 1000),
                    known=int(np.isfinite(signal).sum()),
                    high10=int((signal > 0.010 + 1e-9).sum()),
                    high3=int((signal > 0.003 + 1e-9).sum()),
                )
            )
    if extended == "model":
        out["selection"].append(dict(**header, **d.scores["selection"]))
    if extended == "tilt":
        full_visits, focused, pairs, focus_pairs = d.scores["counts"]
        out["opportunities"].append(
            dict(**header, visits=full_visits, focused=focused, pairs=pairs, focused_pairs=focus_pairs)
        )
    for name in details if run else methods:
        child = d.masks[name]
        if (child & (t.f["quality"] != 0)).any() or (child & ~t.f["valid"]).any():
            raise ValueError("source eligibility changed")
        if run and any((child & ref["test_" + k]).any() for k in ("scene", "ground")):
            raise ValueError("independent gate changed")
        out["by_take"].append(dict(**header, arm=name, **paired(base, child, t.cuts, dt)))
        if name not in methods:
            continue
        full = long_mask(child, t.cuts, dt)
        if run:
            for what, val in (("gain", child & ~base), ("loss", base & ~child)):
                for a, b in ranges(val, cut_edges=t.cuts):
                    out["changes"].append(
                        dict(**header, arm=name, action=what, start=a, end=b, frames=b - a)
                    )
        for k, issue in ref.items():
            if not issue.any():
                continue
            out["risks"].append(
                dict(
                    **header,
                    arm=name,
                    reference=k,
                    frames=int(issue.sum()),
                    base=int((issue & base).sum()),
                    kept=int((issue & child).sum()),
                    gain=int((issue & child & ~base).sum()),
                    loss=int((issue & base & ~child).sum()),
                    long=int((issue & full).sum()),
                    new_long=int((issue & full & ~before).sum()),
                    fresh=int((issue & full & ~base).sum()),
                )
            )
    for arm in gap_arms if run else ():
        gaps, leave = report(t, s, d, arm)
        out["gaps"].extend(dict(**header, **r) for r in gaps)
        out["ablations"].extend(dict(**header, **r) for r in leave)
    if run:
        for group, names in zip(("all", "additions"), d.diagnostic[shown], strict=True):
            for key, x in names.items():
                for a, b in ranges(x, cut_edges=t.cuts):
                    out["flags"].append(dict(**header, group=group, flag=key, start=a, end=b))
    return dict(out)


def reconstruct(job):
    """Reapply a study without reading any truth intervals."""
    archive, folder, panel, row, extended = job
    parts, d, c = evidence(archive, folder, panel, row)
    t, s, w, _, _ = parts
    methods = suite(extended)[0]
    # Identical measurements are shared across all follow-on experiments.
    geometry_steps = (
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
    if extended in geometry_steps:
        from .gait_rim import axes
        from .gait_rim import evaluate as check_rim

        def reached(tag):
            return geometry_steps.index(extended) >= geometry_steps.index(tag)

        key = row["info"][0].get("take")
        obs = orientation(archive, key) if c is None else axes(c.motion)
        tracks = available(parts, archive, key)
        check_rim(t, s, w, d, tracks, obs)
        if reached("tilt"):
            from .gait_tilt import review

            review(t, s, d, obs)
        if reached("pivot"):
            from .gait_pivot import compare

            compare(t, s, d, obs)
        if reached("clearance"):
            from .gait_clearance import evaluate as low

            low(t, s, d, tracks, joint=reached("joint"))
        if extended == "model":
            from .gait_mass_controls import variants

            _, d.scores["selection"] = variants(t, s, d, tracks, record=True)
        if reached("rigid"):
            from .gait_rigid import evaluate as rigid

            rigid(t, s, d, obs, tracks)
        if reached("reach"):
            from .gait_reach import evaluate as distance

            distance(t, s, d, obs, tracks)
        if reached("change"):
            from .gait_change import evaluate as inspect

            inspect(t, s, d)
        if reached("anchor"):
            from .gait_anchor import evaluate as anchored
            from .gait_anchor import pose

            body = posture(archive, key) if c is None else pose(c.motion)
            anchored(t, s, d, obs, tracks, body)
            if reached("end"):
                from .gait_truncation import evaluate as check_end

                check_end(t, s, d, obs, tracks, body)
    elif extended in ("level", "edge"):
        from .gait_levels import relative

        if extended == "edge":
            from .gait_transition import ARMS
            from .gait_transition import evaluate as protect
        else:
            from .gait_levels import ARMS, protect
        methods = ARMS
        key = row["info"][0].get("take")
        offset = heights(archive, key) if c is None else relative(c.motion)
        protect(t, s, w, d, available(parts, archive, key), offset)
    elif extended == "air":
        from .gait_air import ARMS
        from .gait_air import evaluate as air_score

        key = row["info"][0].get("take")
        methods = ARMS
        air_score(t, s, w, d, available(parts, archive, key))
    elif extended:
        key = row["info"][0].get("take")
        detail = panel == "raw" and row["info"][0]["family"] == "run"
        classify(t, s, w, d, available(parts, archive, key), detail=detail)
    return t, s, d, c, methods


def evaluate(job):
    _, folder, panel, row, extended = job
    t, s, d, c, methods = reconstruct(job)
    truth = read_truth(folder, row)
    if panel == "raw":
        return raw_output(t, s, d, row["info"][0], truth["flags"], extended=extended)
    output = []
    for item in row["info"]:
        r = dict(item)
        if panel == "ik":
            core, support, wrong = (truth["test"][k] for k in ("core", "support", "wrong"))
            # All stances, including the low floor before and after a
            # platform. A constant offset and a mixed transition differ.
            contacts = c.phase < 1e-7
            error = ~np.isfinite(t.f["plane"]) | (np.abs(t.f["plane"] - c.level) > 0.020 + 1e-9)
            r.update(all_stance=int(contacts.sum()), plane_error=int((contacts & error).sum()))
        else:
            core = np.zeros(len(t.keep), bool)
            core[r["start"] : r["end"]] = True
            support = np.zeros_like(core)
            wrong = np.zeros_like(core)
            if r["mode"].startswith("shift"):
                support[r["landing"] : r["release"]] = True
                wrong = support & truth["test"]["wrong"]
        if (int(core.sum()), int(support.sum()), int(wrong.sum())) != (
            r["frames"],
            r["stance"],
            r["wrong"],
        ):
            raise ValueError("source reference differs")
        score = metrics(t, d.masks, core, support, wrong, methods=methods)
        for key in score.keys() & r.keys():
            if score[key] != r[key]:
                raise ArithmeticError("control replay differs for " + key)
        r.update(score)
        if panel == "ik":
            for k in methods:
                y = d.masks[k]
                r[k + "_plane_error"] = int((y & contacts & error).sum())
                r[k + "_plane_long"] = int((long_mask(y, t.cuts, t.f["dt"]) & contacts & error).sum())
                r[k + "_outside"] = int((~core & ~support & y).sum())
        output.append(r)
    return dict(cases=output)


def aggregate(packs, panel, *, extended=False):
    methods = suite(extended)[0]
    tables = defaultdict(list)
    for block in packs:
        for k, v in block.items():
            tables[k].extend(v)
    if panel == "raw":
        for name, key, cols in (
            ("summary", "by_take", ("family", "arm")),
            ("exposure", "risks", ("family", "arm", "reference")),
            ("costs", "ablations", ("family", "arm", "omitted", "group")),
        ):
            tables[name] = grouped(tables[key], cols, skip=("take",))
        tables["causes"] = decode_summary(tables["gaps"])
    else:
        sim = panel == "ik"
        cols = ("panel", "kind", "value", "gap_mm", "pitch_mm") if sim else ("mode",)
        tables["summary"] = reduce_rows(tables["cases"], cols, methods=methods)
        if sim:
            tables["by_rate"] = reduce_rows(tables["cases"], (*cols, "hz"), methods=methods)
    return dict(tables)


def verified(archive, root, panel):
    records(archive, root)
    folder = root / f"run-gait-bank-{panel}-r1"
    receipt, rows = check(folder)
    if (
        receipt["panel"] != panel
        or receipt["parent"] != digest(root / PARENT / "checksums.json")
        or receipt["cases"] != sum(len(r["info"]) for r in rows)
        or panel == "ik"
        and len(rows) != len(simulated())
    ):
        raise ValueError("different frozen source")
    return folder, receipt, rows


def study(archive, root, dest, panel, workers, extended=False):
    if dest.exists() or not 1 <= workers <= 6:
        raise ValueError("new destination and 1–6 workers required")
    start = perf_counter()
    env = environment()
    folder, receipt, rows = verified(archive, root, panel)
    jobs = [(archive, folder, panel, r, extended) for r in rows]

    def packs():
        for i, block in enumerate(parallel(evaluate, jobs, workers), 1):
            if i % 20 == 0 or i == len(rows):
                print(i, len(rows), round(perf_counter() - start, 1), flush=True)
            yield block

    tables = aggregate(packs(), panel, extended=extended)
    if panel != "raw" and len(tables["cases"]) != receipt["cases"]:
        raise ArithmeticError("missing pairs")
    save(
        dest,
        tables,
        dict(
            panel=panel,
            common_bounds=extended,
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            bank=digest(folder / "checksums.json"),
            observations=receipt["environment"],
            environment=env,
            workers=workers,
            jobs=len(jobs),
            cases=receipt["cases"],
            elapsed_s=round(perf_counter() - start, 2),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "root", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--panel", choices=("raw", "ik", "batch", "single"), required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--extended", action="store_true")
    study(**vars(p.parse_args()))
