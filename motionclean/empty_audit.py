"""Paired LAFAN1 audit of sparse, no-contact and inherited conflict schedules.

No scanning decision reads reference intervals. Only downstream audit rows use
the frozen FK checks, and no candidate from an estimated heel is exported.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, read, rows, write
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_probes import _rescan
from .lafan_report import DT, ROOT, grouped, read_refs, table
from .lafan_scan import ARMS, verify
from .lafan_wrench import unpack
from .sample_audit import Dependencies
from .scene_scan import SceneConfig, classify
from .training import Windows
from .transfer_probe import choose, impulse_rows, intervene, side_counts
from .wrench_ablation import BASE, run_arms
from .wrench_report import (
    check_sources,
    fragmentation,
    make_refs,
    paired_counts,
    reference_scores,
    segment_edges,
    split,
)


def guards(base, source, dense, direct, guard, empty, flight):
    """Validate exact intersections and distinguish the baseline and the same-foot comparison."""
    np.testing.assert_array_equal(direct, np.where(empty, dense, source))
    np.testing.assert_array_equal(guard, source & direct)
    # Preserving the original sparse screen applies to the *same* foot and
    # physics model. Separately require dense support only for new R2 gains.
    return dict(
        source=source,
        dense=dense,
        verify=direct,
        guard=guard,
        allow_new_flight=direct & (source | flight),
        dense_on_gain=source & (base | dense),
        guard_dense_on_gain=guard & (base | dense),
    )


def metrics(ys, base, cuts, empty, flight, unscored):
    src, dense = ys["source"], ys["dense"]
    for mode, y in ys.items():
        left, right = split(y, cuts)
        islands = np.zeros_like(y)
        for i, j in zip(left, right):
            if j - i <= 3:
                islands[i:j] = True
        new = y & ~src
        nonflight = new & empty & ~flight
        lost = src & ~y
        yield dict(
            mode=mode,
            frames=len(y),
            **paired_counts(y, base),
            **fragmentation(y, cuts),
            at_least_60=int((right - left)[right - left >= 60].sum()),
            vs_source_gain=int(new.sum()),
            vs_source_loss=int(lost.sum()),
            vs_source_gain_no_arc=int(nonflight.sum()),
            tiny_no_arc_gain=int((nonflight & islands).sum()),
            vs_source_loss_no_arc=int((empty & ~flight & lost).sum()),
            unresolved=int((y & unscored).sum()),
            blocked_dense=int((y & ~dense).sum()),
            gained_despite_dense=int((y & ~base & ~dense).sum()),
        )


def assess(job):
    archive, primary, probes, exp, verified, guarded, record, refs = job
    name = record["take"]
    m, _ = load(archive, record["member"])
    if name != m.take or m.sha256 != record["sha256"]:
        raise ValueError("unpaired archive")
    path = Path("masks") / (name + ".npz")
    d, pr, checked, safe = (load_arrays(k / path) for k in (primary, probes, verified, guarded))
    for x in (checked, safe):
        for key in (
            "raw_mask",
            "raw_cut",
            "raw_pass",
            "raw_kept",
            "legacy_kept",
            "a_pass",
            "quality",
            "cut_edges",
            "terrain",
            "plane",
            "derivative_ok",
            "contact_gap",
            "flight",
            "G",
            "G+V",
            "G+v4",
            "fusion-no-D",
            "policy_review",
            "asset_review",
        ):
            np.testing.assert_array_equal(x[key], d[key], err_msg=key)
    for k in ("dynamic", "d_status", "d_stride", "impact"):
        np.testing.assert_array_equal(checked[k], safe[k])
    for k in (*ARMS, "b_only"):
        np.testing.assert_array_equal(safe[k], d[k] & checked[k])
    original = unpack(exp / path)
    cfg = SceneConfig(verify_empty=True)
    f, _ = _rescan(m, checked, cfg)
    recheck = run_arms(m, f, cfg, priors=("reference",), sweep=False)
    option = replace(cfg, guard_empty=True)
    f.update(classify(f, option, "fusion"))
    inherited = run_arms(m, f, option, priors=("reference",), sweep=False)
    base = original.masks[BASE]
    np.testing.assert_array_equal(base, d["fusion"])
    np.testing.assert_array_equal(inherited.masks[BASE], safe["fusion"])
    cuts = segment_edges(d)
    flags = make_refs(refs, pr, len(base))
    origins = {
        mode: Dependencies.of(len(base), list(zip(*split(base, cuts))), Windows.from_seconds(DT), mode)
        for mode in ("strict", "return")
    }
    results = defaultdict(list)
    h = original.signals
    for foot, check in product(("toe", "heel", "screened"), ("force", "wrench", "wrench_cop20")):
        key = "reference", foot, "source", check
        dense_key = "reference", foot, "dense", check
        dense = original.masks[dense_key]
        for trial in (recheck, inherited):
            np.testing.assert_array_equal(dense, trial.masks[dense_key])
        empty = h["no_contact"].copy()
        if foot != "toe":
            empty &= ~h["heel_on" if foot == "heel" else "heel_strict"].any(1)
        flight = h["flight" if foot == "toe" else foot + "_flight"]
        series = guards(
            base, original.masks[key], dense, recheck.masks[key], inherited.masks[key], empty, flight
        )
        for detail in metrics(series, base, cuts, empty, flight, ~h["eligible"]):
            results["audit"].append(
                dict(take=name, family=record["family"], contact=foot, check=check, **detail)
            )
        if any(r.any() for r in flags.values()) and check != "wrench_cop20":
            for mode in ("verify", "guard", "dense_on_gain", "guard_dense_on_gain"):
                for score in reference_scores(flags, series[mode], base, cuts, origins):
                    results["risk"].append(dict(contact=foot, check=check, mode=mode, **score))
    if record["family"] == "walk":
        target = (
            ~base
            & original.masks["reference", "heel", "fixed", "force"]
            & h["gap"]
            & h["no_contact"]
            & h["heel_on"].any(1)
        )
        impulse_rows(m, f, cfg, target, (3,), shifts=results["shifts"])
        # The accepted inputs are unchanged by classification. Rerun the
        # perturbed source, A, B and the subject's heel calibration.
        selected = choose(target, f)
        results["stress"] = intervene(m, f, option, selected)
    return results


def compare_stress(folder, data):
    signatures = read(folder / "checksums.json")
    if digest(folder / "clearance.csv") != signatures["clearance.csv"]:
        raise ValueError("transfer results changed")
    with (folder / "clearance.csv").open() as fp:
        ref = list(csv.DictReader(fp))

    def key(r):
        return (r["take"], int(r["frame"]), int(r["target_mm"]), r["cadence"])

    previous = {key(r): r for r in ref}
    if (
        not previous
        or len(ref) != len(data)
        or len(ref) != len(previous)
        or set(previous) != {key(r) for r in data}
    ):
        raise ValueError("stress cases changed")
    for v in data:
        orig = previous[key(v)]
        for k, x in v.items():
            if k.startswith(("heel_", "toe_", "screened_")):
                if int(x) > int(orig[k]) or (v["cadence"] == "dense" and int(x) != int(orig[k])):
                    raise ValueError("audit reopened a stress sample")
            elif str(x) != orig[k]:
                raise ValueError("physical stress changed: " + k)


def study(archive, primary, probes, exp, transfer, verified, guarded, dest, workers=1):
    start = perf_counter()
    if not 1 <= workers <= 4:
        raise ValueError("1–4 workers")
    inputs = members(archive)
    records = check_sources(primary, probes, exp)
    if read(transfer / "receipt.json")["source"] != digest(exp / "checksums.json"):
        raise ValueError("unpaired transfer")
    for k, strict in ((verified, False), (guarded, True)):
        verify(k)
        manifest = read(k / "checksums.json")
        params = read(k / "params.json")
        if params["archive_sha256"] != ARCHIVE_SHA256 or SceneConfig.from_snapshot(
            params["scene"]
        ) != SceneConfig(verify_empty=True, guard_empty=strict):
            raise ValueError("unexpected schedule")
        listing = list(rows(k / "takes.jsonl"))
        if len(listing) != len(inputs) or {r["take"]: r["member"] for r in listing} != inputs:
            raise ValueError("unpaired cohort")
        for row in listing:
            if (
                "masks/" + row["take"] + ".npz" not in manifest
                or row["sha256"] != records[row["take"]]["sha256"]
            ):
                raise ValueError("unsigned or unpaired mask")
    refs = read_refs(ROOT, records)
    jobs = [
        (archive, primary, probes, exp, verified, guarded, d, refs[name]) for name, d in records.items()
    ]
    dest.mkdir(parents=True, exist_ok=False)
    data = defaultdict(list)
    for i, output in enumerate(parallel(assess, jobs, workers), 1):
        for k, v in output.items():
            data[k].extend(v)
        if i % 10 == 0 or output["stress"]:
            print(i, len(data["stress"]), flush=True)
    compare_stress(transfer, data["stress"])
    cut = ("contact", "check", "mode")
    table(dest, "stats", grouped(data["audit"], cut, skip=("take", "family")))
    table(dest, "family", grouped(data["audit"], ("family", *cut), skip=("take",)))
    table(
        dest,
        "by_take",
        (
            v
            for v in data["audit"]
            if v["check"] == "force" and v["mode"] in ("source", "verify", "guard")
        ),
    )
    table(dest, "risk", grouped(data["risk"], (*cut, "kind")))
    table(dest, "shifts", grouped(data["shifts"], ("half_frames", "deg", "shifted")))
    table(dest, "stress", side_counts(data["stress"]))
    table(dest, "clearance", data["stress"])
    configs = {
        k.name: digest(k / "checksums.json") for k in (primary, probes, exp, transfer, verified, guarded)
    }
    report = dict(
        environment=environment(),
        inputs=configs,
        workers=workers,
        takes=len(jobs),
        frames=sum(d["frames"] for d in records.values()),
        comparisons=len(data["audit"]),
        paired_stress=len(data["stress"]),
        wall_s=perf_counter() - start,
    )
    write(dest / "receipt.json", report)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir()) if p.is_file()})
    print(len(jobs), report["comparisons"], report["paired_stress"], report["wall_s"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "primary", "probes", "exp", "transfer", "verified", "guarded", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=1)
    study(**vars(p.parse_args()))
