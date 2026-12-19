"""Whole-gap heel experiments. These masks are diagnostics, never clean indexes.

Use the unchanged R2 quality, terrain, policy and interaction logic with the
one-way empty-contact guard. Only a complete episode already selected with the
nominal heel can enter the extra set. No modification of a source pose or cut.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .build_views import flat_mask
from .core import digest, lines, ranges, read, rows, write
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_probes import force_distance
from .lafan_scan import verify
from .lafan_wrench import unpack
from .rawclean import layers, raw_scan
from .scene_scan import SceneConfig, classify, scene_scan
from .virtual_foot import NOMINAL, augment, foot_ids, heels
from .wrench_ablation import contacts, schedule
from .wrench_report import check_sources, segment_edges

CONFIG = SceneConfig(verify_empty=True, guard_empty=True)
FEET = ("toe", "screened", "heel")
MAIN = (*FEET, "bridge")
OPTIONS = (
    "same_side",
    "limit4",
    "same_limit4",
    "limit1",
    "limit2",
    "flanked",
    "no_low",
    "no_anchor",
    "no_dense",
    "no_common",
    "upper5",
    "upper15",
    "upper20",
)
PLAN = dict(
    reference="reference/source/force with guard_empty for each contact hypothesis",
    candidates="heel & ~screened & ~toe",
    bounds_mm=[-20, 10],
    flanks="both immediate neighbours screened, no cuts or height changes",
    acceptance="whole interval, one common near heel, same-frame anchors, dense nominal force",
    length_limit=None,
    variants=MAIN + OPTIONS,
    authority="diagnostic_only",
)


def boundaries(f, motion):
    """Preserve every source discontinuity, even with nonconsecutive input IDs."""
    cuts = segment_edges(f)
    cuts[1:] |= (np.diff(motion.frames) != 1) | ~motion.clock_valid[1:]
    return cuts


def propose(x):
    """Evaluate each original maximal difference interval once against unchanged parents.

    x contains aligned arrays. The three parents need not be nested. In particular
    a toe-only frame is never used to fill a hole in the strict-heel arm.
    Missing geometry is not evidence of a small clearance.
    """
    n = len(x["toe"])
    for k in (*FEET, "heel_dense", "cuts", "on", "anchor"):
        shape = (n, 2) if k in ("on", "anchor") else (n,)
        if np.shape(x[k]) != shape or np.asarray(x[k]).dtype.kind != "b":
            raise ValueError("invalid binary signal " + k)
    for k in ("toe_offset", "offset"):
        if np.shape(x[k]) != (n, 2):
            raise ValueError("expected both sides for " + k)
    toe, strict, nominal = (x[k] for k in FEET)
    cuts, offset, anchor = x["cuts"], x["offset"], x["anchor"]
    delta = nominal & ~strict & ~toe
    lo = np.min(np.column_stack((x["toe_offset"], offset)), axis=1)
    keep = {k: x[k].copy() for k in FEET}
    keep.update({k: strict.copy() for k in ("bridge", *OPTIONS)})
    details = []
    for a, b in ranges(delta, cut_edges=cuts):
        sl = slice(a, b)
        flanked = bool(a and b < n and strict[a - 1] and strict[b] and not cuts[a : b + 1].any())
        dense = bool(x["heel_dense"][sl].all())
        valid = np.isfinite(offset[sl]).all() and np.isfinite(x["toe_offset"][sl]).all()

        def tests(upper):
            near = x["on"][sl] & (offset[sl] >= -0.020) & (offset[sl] <= upper)
            same = near & anchor[sl]
            low = bool(((lo[sl] >= -0.020) & (lo[sl] <= upper)).all())
            return low, bool(same.any(1).all()), bool(near.all(0).any()), bool(same.all(0).any())

        low, anchored, common, same = tests(0.010)
        ok = bool(flanked and valid and low and anchored and dense and common)
        same_ok = ok and same
        selected = dict(
            bridge=ok,
            same_side=same_ok,
            limit4=ok and b - a <= 4,
            same_limit4=same_ok and b - a <= 4,
            limit1=ok and b - a == 1,
            limit2=ok and b - a <= 2,
            flanked=flanked,
            no_low=flanked and valid and dense and anchored and common,
            no_anchor=flanked and valid and dense and low and common,
            no_dense=flanked and valid and low and anchored and common,
            no_common=flanked and valid and low and anchored and dense,
        )
        for mm in (5, 15, 20):
            selected["upper" + str(mm)] = flanked and valid and dense and all(tests(mm / 1000)[:3])
        for k, accepted in selected.items():
            if accepted:
                keep[k][sl] = True
        details.append(
            dict(
                start=a,
                end=b,
                frames=b - a,
                known=int(valid),
                low=int(low),
                anchored=int(anchored),
                dense=int(dense),
                common=int(common),
                same=int(same),
                min_mm=round(1000 * float(lo[sl].min()), 6) if valid else "",
                max_mm=round(1000 * float(lo[sl].max()), 6) if valid else "",
                **{k: int(v) for k, v in selected.items()},
            )
        )
    return keep, details


def rescan(m):
    """Fresh A and B pass. Keep non-authoritative hover hints as an observed covariate."""
    result, _ = raw_scan(m, "fusion")
    q, cuts = layers(m.frames, result["events"])
    f, _ = scene_scan(m, q, CONFIG, cut_edges=cuts)
    f.update(classify(f, CONFIG, "fusion"))
    hover = np.zeros(len(m.frames), bool)
    for e in result["events"]:
        if e["module"] == "hover":
            if e["action"] != "hint":
                raise ValueError("A hover status changed")
            i, j = np.searchsorted(m.frames, [e["start"], e["end"]])
            hover[i:j] = True
    return f, hover


def force_inputs(m, f, *, calibration="all"):
    """Independently compute the guarded source schedule and the dense comparison."""
    hh = heels(m, f, CONFIG, calibration=calibration)
    toe_offsets = f["sites"][:, foot_ids(f), 2] - f["plane"][:, None]
    eligible = f["derivative_ok"] & np.isfinite(f["plane"]) & (f["span"] >= 0)
    out = dict(
        cuts=boundaries(f, m),
        offset=hh.offset,
        toe_offset=toe_offsets,
        anchor=hh.anchor,
        on=hh.on[:, :, NOMINAL],
        strict_on=hh.screened,
        eligible=eligible,
        no_contact=~f["grounded"].any(1),
        flight=f["flight"],
    )
    for name, g in (
        ("toe", f),
        ("screened", augment(f, hh, screened=True)),
        ("heel", augment(f, hh)),
    ):
        has_contact = contacts(g, CONFIG).any(1)
        distance = force_distance(f["acc"], has_contact, CONFIG.friction)
        for mode in ("source", "dense"):
            s = schedule(g, CONFIG, mode, eligible, distance)
            key = name if mode == "source" else name + "_dense"
            out[key] = s.decision(distance > CONFIG.dynamic_limit)
    np.testing.assert_array_equal(out["toe"], f["valid"] & (f["quality"] == 0) & flat_mask(f))
    return out


def compare_frozen(x, frozen):
    """Guard must retain exactly the source decision intersected with the empty-frame replay."""
    for k in FEET:
        empty = x["no_contact"].copy()
        if k != "toe":
            empty &= ~x["on" if k == "heel" else "strict_on"].any(1)
        src, dense = (frozen.masks["reference", k, c, "force"] for c in ("source", "dense"))
        np.testing.assert_array_equal(x[k + "_dense"], dense)
        np.testing.assert_array_equal(x[k], src & (~empty | dense))
    for a, b in (
        ("on", "heel_on"),
        ("offset", "heel_offset"),
        ("strict_on", "heel_strict"),
        ("anchor", "heel_anchor"),
        ("eligible", "eligible"),
        ("no_contact", "no_contact"),
    ):
        np.testing.assert_array_equal(x[a], frozen.signals[b])


def _one(job):
    archive, record, local, guarded, exp, dest = job
    m, _ = load(archive, record["member"])
    if m.take != record["take"] or m.sha256 != record["sha256"] or m.dt != 0.033333:
        raise ValueError("source identity")
    rel = Path("masks") / (m.take + ".npz")
    original, reference = (load_arrays(p / rel) for p in (local, guarded))
    f, hover = rescan(m)
    for k in (
        "valid",
        "quality",
        "cut_edges",
        "plane",
        "terrain",
        "proposal_guard",
        "policy_review",
        "asset_review",
        "interaction_bits",
        "derivative_ok",
        "edge",
    ):
        np.testing.assert_array_equal(f[k], original[k], err_msg=k)
        np.testing.assert_array_equal(f[k], reference[k], err_msg=k)
    for k in ("dynamic", "conflict", "d_status"):
        np.testing.assert_array_equal(f[k], reference[k], err_msg=k)
    x = force_inputs(m, f)
    np.testing.assert_array_equal(x["cuts"], segment_edges(original))
    np.testing.assert_array_equal(x["toe"], reference["fusion"])
    compare_frozen(x, unpack(exp / rel))
    options, episodes = propose(x)
    possible = (
        original["a_pass"]
        & (f["terrain"] == 1)
        & np.isfinite(f["plane"])
        & f["proposal_guard"]
        & ~f["edge"]
        & ~f["policy_review"]
        & ~f["asset_review"]
        & (f["interaction_bits"] == 0)
    )
    if any((a & ~possible).any() for a in options.values()):
        raise ValueError("scene or quality bypass")
    plus = options["bridge"] & ~x["screened"]
    if (plus & (~x["eligible"] | ~x["heel_dense"])).any():
        raise ValueError("unverified added decision")
    # Change the calibration subset only. Rebuild both the strict parents
    # and the candidate intervals to expose selection as well as height changes.
    extra = {}
    for part in ("first", "second"):
        other = force_inputs(m, f, calibration=part)
        alt, _ = propose(other)
        for k in ("screened", "heel", "bridge"):
            extra[k + "_" + part] = alt[k]
        extra["offset_" + part] = other["offset"]
    with (dest / rel).open("xb") as fp:
        np.savez_compressed(fp, **{**x, **options, **extra}, hover=hover)
    lines(dest / "episodes" / (m.take + ".jsonl"), episodes)
    return dict(
        take=m.take,
        sha256=m.sha256,
        actor=m.actor,
        family=record["family"],
        frames=len(m.frames),
        candidates=len(episodes),
        bridges=sum(r["bridge"] for r in episodes),
        counts={k: int(v.sum()) for k, v in options.items()},
    )


def scan(archive, root, dest, workers=1):
    started = perf_counter()
    if not 1 <= workers <= 4:
        raise ValueError("use one to four workers")
    local, probes, exp, guarded = [
        root / k for k in ("local-r2", "probes-r1", "wrench-r1", "guard-empty-r1")
    ]
    members_by_take = members(archive)
    meta = check_sources(local, probes, exp)
    verify(guarded)
    info = read(guarded / "params.json")
    if info["archive_sha256"] != ARCHIVE_SHA256 or SceneConfig.from_snapshot(info["scene"]) != CONFIG:
        raise ValueError("expected one-way guarded R2 scan")
    signed = read(guarded / "checksums.json")
    cohort = list(rows(guarded / "takes.jsonl"))
    if len(cohort) != 77 or members_by_take != {x["take"]: x["member"] for x in cohort}:
        raise ValueError("expected frozen cohort")
    for x in cohort:
        name = x["take"]
        if "masks/" + name + ".npz" not in signed or any(
            x[k] != meta[name][k] for k in ("family", "sha256", "frames", "actor", "member")
        ):
            raise ValueError("unpaired guard")
    dest.mkdir(parents=True, exist_ok=False)
    for sub in ("masks", "episodes"):
        (dest / sub).mkdir()
    write(
        dest / "params.json",
        dict(
            archive_sha256=ARCHIVE_SHA256,
            scene=asdict(CONFIG),
            plan=PLAN,
            inputs={r.name: digest(r / "checksums.json") for r in (local, probes, exp, guarded)},
            environment=environment(),
            workers=workers,
        ),
    )
    jobs = [(archive, meta[name], local, guarded, exp, dest) for name in members_by_take]
    data = []
    for i, r in enumerate(parallel(_one, jobs, workers), 1):
        data.append(r)
        if i % 10 == 0 or i == len(jobs):
            print(i, "/", len(jobs), "bridges", sum(v["bridges"] for v in data), flush=True)
    lines(dest / "takes.jsonl", data)
    report = dict(
        takes=len(data),
        frames=sum(r["frames"] for r in data),
        candidates=sum(r["candidates"] for r in data),
        bridges=sum(r["bridges"] for r in data),
        counts={k: sum(r["counts"][k] for r in data) for k in PLAN["variants"]},
        wall_s=round(perf_counter() - started, 2),
    )
    if report["frames"] != 496672:
        raise ValueError("wrong denominator")
    write(dest / "summary.json", report)
    write(
        dest / "checksums.json",
        {str(p.relative_to(dest)): digest(p) for p in sorted(dest.rglob("*")) if p.is_file()},
    )
    verify(dest)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "root", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    scan(**vars(parser.parse_args()))
