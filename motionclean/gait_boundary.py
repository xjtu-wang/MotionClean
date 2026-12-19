"""Test edges and the entire support plane, including low landings after a platform.

The exact heel alternative requires an extra rigid-body landmark. It is a
separate control for an instrumented rig, never assumed available on LAFAN.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, ranges
from .gait_admission import BENCHMARK, motion_decision
from .gait_bank import capture, inputs
from .gait_contact import adjudicate
from .gait_controls import sequence
from .gait_resolution import Closures, combined
from .gait_study import PARENT, records
from .inventory import environment, parallel
from .lafan import ARCHIVE_SHA256, load
from .lafan_report import ROOT, grouped, read_refs
from .run_flight import trace
from .run_gait import plan
from .run_gait_report import long_mask, save


def heel_path(m, local):
    """World locations for a known heel, in parent ankle coordinates."""
    x = np.asarray(local, float)
    if x.shape != (2, 3) or not np.isfinite(x).all():
        raise ValueError("two finite ankle-frame coordinates required")
    return np.stack(
        [
            m.xyz[:, k] + m.world[:, k] @ p
            for k, p in zip(
                [m.names.index(side + "Ankle") for side in ("Left", "Right")], x, strict=True
            )
        ],
        1,
    )


def measured_height(t, heel):
    """Independent slow heel witness, no contact supplied by the evaluator."""
    dt = float(t.f["dt"])
    gate = (t.f["quality"] == 0) & t.f["valid"]
    mismatch = np.zeros(len(gate), bool)
    transition = mismatch.copy()
    p = t.f["plane"]
    duration = max(2, round(0.06 / dt))
    pad = max(1, round(0.055 / dt))
    for a, b in ranges(gate, cut_edges=t.f["cut_edges"]):
        if b - a <= duration:
            continue
        visits = []
        for j in (0, 1):
            h = heel[a:b, j]
            v = np.linalg.norm(np.diff(h, axis=0), axis=1) / dt
            still = np.r_[False, v < 0.09] & np.r_[v < 0.09, False]
            for c, d in ranges(still):
                if d - c < duration or not np.isfinite(h[c:d]).all() or np.ptp(h[c:d, 2]) > 0.006:
                    continue
                level = float(np.median(h[c:d, 2]))
                c += a
                d += a
                plane = p[c:d]
                wrong = np.isfinite(plane) & (np.abs(level - plane) > 0.020 + 1e-9)
                visits.append((c, d, j, level, bool(wrong.any())))
        visits.sort()
        for i, (c, d, j, h, bad) in enumerate(visits):
            if i:
                start, end, side, old, prev = visits[i - 1]
                if side != j and -pad <= c - end <= 0.48 / dt and abs(h - old) > 0.008:
                    transition[max(start, end - pad) : min(d, c + pad)] = True
            if bad:
                left = visits[i - 1][1] if i else a
                r = visits[i + 1][0] if i + 1 < len(visits) else b
                mismatch[
                    max(a, c - int(0.48 / dt), min(c, left - pad)) : min(
                        b, d + int(0.48 / dt), max(d, r + pad)
                    )
                ] = True
    return transition, mismatch


def edge_grid():
    # Copy the same original sample IDs at both start and end crops.
    for hz, phase in product((30, 60, 120), (0.0, 0.24, 0.47, 0.55)):
        for kind in ("stair", "box", "gravity"):
            levels = (0.0,) if kind == "gravity" else (0.04, 0.08, 0.17, -0.04, -0.08, -0.17)
            for level in levels:
                for aligned in (
                    (False, True)
                    if (kind == "stair" and abs(level) == 0.04 or kind == "box")
                    else (False,)
                ):
                    yield hz, phase, kind, level, aligned


def trims(c, hz):
    n = len(c.air)
    yield "full", 0, n
    # Up/down transitions occur during steps 4..7, or on entering and
    # leaving a box. Treat level running as if it had the same boundary.
    end = np.flatnonzero((c.step == 7) & (c.phase > 1e-6))
    begin = np.flatnonzero((c.step == 4) & (c.phase > 1e-6))
    for idx in range(5 if hz == 30 else 3):
        offset = round((idx - 1) * hz / 30)
        yield "head" + str(idx), int(end[0] + offset), n
        yield "tail" + str(idx), 0, int(begin[-1] + 1 - offset)


def audit(t, c, choice, masks):
    dt = t.f["dt"]
    level = c.level[choice]
    step = c.step[choice]
    foot = c.phase[choice]
    moving = (foot > 1e-6) & (foot < 1 - 1e-6)
    stance = foot < 1e-6
    changes = c.step[np.flatnonzero(np.abs(np.diff(c.level)) > 0.0001)]
    transition = moving & np.isin(step, changes)
    wrong = stance & np.isfinite(t.f["plane"]) & (np.abs(t.f["plane"] - level) > 0.020 + 1e-9)
    lost = stance & ~np.isfinite(t.f["plane"])
    out = []
    old = masks["base"]
    for k, y in masks.items():
        full = long_mask(y, t.cuts, dt)
        mixed = np.zeros(len(y), bool)
        clips = 0
        for a, b in ranges(y, cut_edges=t.cuts):
            use = level[a:b][stance[a:b]]
            if len(use) and np.ptp(use) > 0.020 + 1e-9:
                clips += 1
                mixed[a:b] = True
        out.append(
            dict(
                arm=k,
                cases=1,
                n=len(y),
                kept=int(y.sum()),
                long=int(full.sum()),
                raw_loss=int((old & ~y).sum()),
                transition=int(transition.sum()),
                cross=int((transition & y).sum()),
                cross_new=int((transition & y & ~old).sum()),
                cross_long=int((transition & full).sum()),
                new_long=int((transition & full & ~long_mask(old, t.cuts, dt)).sum()),
                crossing_cases=int((transition & y).any()),
                stance=int(stance.sum()),
                unknown_plane=int(lost.sum()),
                mismatch=int(wrong.sum()),
                wrong=int((wrong & y).sum()),
                wrong_new=int((wrong & y & ~old).sum()),
                wrong_long=int((wrong & full).sum()),
                mixed_clips=clips,
                mixed_long=int((mixed & full).sum()),
            )
        )
    return out


def measure(m, extended):
    if extended:
        return motion_decision(m)
    t = trace(m)
    s = plan(m, t)
    pack, _ = capture(m, t, s, full=False)
    return t, adjudicate(*inputs(pack))


def decision(m, extended=False):
    t, d = measure(m, extended)
    before, after = d.diagnostic["bounded" if extended else "located"]
    trusted = heel_path(m, np.array([[0.0, -0.04, -0.08]] * 2))
    transition, mismatch = measured_height(t, trusted)
    corrections = transition | mismatch
    base = d.masks["base"]
    toy = Closures(base, t.cuts)(combined(before, len(base)) | corrections, combined(after, len(base)))
    candidates = {
        key: d.masks[key]
        for key in ("base", "phase", "graded", "no_visible_depth", "no_open", "located", "open_pitch")
    }
    if extended:
        candidates.update({k: d.masks[k] for k in BENCHMARK})
    candidates["known_heel"] = toy
    return t, candidates, trusted


def experiment(job):
    hz, p, kind, level, aligned, *extra = job
    extended = bool(extra and extra[0])
    c = sequence(kind, level, hz, phase=p, align_toes=aligned)
    cases = []
    for tag, a, b in trims(c, hz):
        chosen = slice(a, b)
        m = c.motion.select(chosen)
        np.testing.assert_array_equal(m.frames, c.motion.frames[chosen])
        t, masks, known = decision(m, extended)
        np.testing.assert_allclose(known[:, :, 1:], c.heel[chosen], rtol=0, atol=2e-9)
        for row in audit(t, c, chosen, masks):
            cases.append(
                dict(
                    hz=hz,
                    phase=p,
                    kind=kind,
                    mm=round(level * 1000),
                    aligned=int(aligned),
                    edge=tag.rstrip("01234"),
                    crop=tag,
                    start=a,
                    end=b,
                    **row,
                )
            )
    return cases


def source_edges(args):
    archive, r, refs, *extra = args
    extended = bool(extra and extra[0])
    m, _ = load(archive, r["member"])
    if m.sha256 != r["sha256"]:
        raise ValueError("wrong BVH")
    x = m.frames
    wide = np.zeros(len(x), bool)
    pairs = []
    for ref in refs:
        if not ref["kind"].startswith(("stairs_", "jump_", "platform_")):
            continue
        a, b = ref["start"], ref["end"]
        wide |= (x >= a) & (x < b)
        for offset in (2, 8, 15):
            pairs.extend(
                [
                    (a + offset - 108, a + offset, "tail", ref),
                    (b - offset, b - offset + 108, "head", ref),
                ]
            )
    out = []
    for lft, end, where, ref in pairs:
        if lft < 0 or end > len(x):
            raise ValueError("crop outside source")
        piece = m.select(slice(lft, end))
        t, d = measure(piece, extended)
        toe = np.min(np.where(np.isfinite(t.z[:, :2]), t.z[:, :2], np.inf), axis=1)
        deep = toe < -0.020 - 1e-9
        earlier = wide[lft:end]
        for name in (
            BENCHMARK
            if extended
            else ("base", "phase", "graded", "no_open", "no_visible_depth", "located", "open_pitch")
        ):
            y = d.masks[name]
            long = long_mask(y, t.cuts, piece.dt)
            out.append(
                dict(
                    take=m.take,
                    kind=ref["kind"],
                    parent=ref["start"],
                    start=lft,
                    end=end,
                    edge=where,
                    arm=name,
                    crops=1,
                    source=len(y),
                    kept=int(y.sum()),
                    long=int(long.sum()),
                    wide=int(earlier.sum()),
                    overlap=int((earlier & y).sum()),
                    overlap_long=int((earlier & long).sum()),
                    deep=int(deep.sum()),
                    deep_kept=int((deep & y).sum()),
                    deep_long=int((deep & long).sum()),
                    new_overlap=int((earlier & y & ~d.masks["base"]).sum()),
                )
            )
    return out


def study(archive, root, dest, workers, extended=False):
    if not 1 <= workers <= 6 or dest.exists():
        raise ValueError("destination or worker count")
    at = perf_counter()
    env = environment()
    items = records(archive, root)
    refs = read_refs(ROOT, items)
    from_source = []
    real = [(archive, r, refs[k], extended) for k, r in items.items() if r["family"] == "obstacles"]
    for case in parallel(source_edges, real, workers):
        from_source.extend(case)
        print("source", len(from_source), flush=True)
    real_summary = grouped(from_source, ("arm", "edge"), skip=("take", "kind", "parent", "start", "end"))
    todo = [(*q, extended) for q in edge_grid()]
    rows = []
    for j, x in enumerate(parallel(experiment, todo, workers), 1):
        rows.extend(x)
        if j % 5 == 0 or j == len(todo):
            print(j, len(todo), len(rows), round(perf_counter() - at, 2), flush=True)
    summary = grouped(
        rows, ("hz", "kind", "mm", "aligned", "edge", "arm"), skip=("phase", "crop", "start", "end")
    )
    pooled = grouped(summary, ("kind", "aligned", "edge", "arm"), skip=("hz", "mm"))
    save(
        dest,
        dict(
            cases=rows, summary=summary, pooled=pooled, source=from_source, source_summary=real_summary
        ),
        dict(
            authority="review_only",
            panel="boundaries",
            extended=extended,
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
    p.add_argument("--extended", action="store_true")
    study(**vars(p.parse_args()))
