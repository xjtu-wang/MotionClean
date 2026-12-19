"""Paired, diagnostic-only gaps in all object tracks with human motion fixed.

No center may enter an export through this study. Endpoint displacement tests
can rule out a speed assumption but cannot establish it. The spherical bound
is conditional on rigid geometry, a speed limit throughout the missing
interval and the completeness of the point witnesses.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .asset_study import _centers, _replay
from .benchmark_a import desc
from .build_views import _level_ranges
from .compare import strata
from .contact_review import _checked, _jobs
from .core import digest, encode, interval, lines, ranges, read, write
from .geometry import body_sites, prop_geometry
from .inventory import environment, load_arrays, load_source, parallel
from .risk_audit import exposure
from .scene_controls import control_motion, with_box
from .scene_scan import SceneConfig, _spans, classify, scene_scan
from .training import Windows

SPEEDS = (3, 6)
LENGTHS = (1, 30, 120)
CLEARANCE = 0.12
SHAPE_ATOL = 1e-6
ARMS = ("default", "no_gap", "sphere_3", "sphere_6")
ANCHORS = ("flat", "interaction")


def erase(m, a, b):
    """Copy the observation, remove all object pose channels and discard raw data."""
    if not m.props or not 0 <= a < b <= len(m.frames):
        raise ValueError("expected tracked objects and a nonempty gap")
    idx = [j for p in m.props for j in m.subtree(p)]
    arrays = {}
    for key in ("xyz", "local", "world"):
        arrays[key] = getattr(m, key).copy()
        arrays[key][a:b, idx] = np.nan
    return replace(m, raw=None, **arrays)


def _spheres(m, left, right):
    """Require the same rigid, eight-corner box at both adjacent endpoints."""
    spheres = []
    for idx in m.props:
        boxes = []
        for j in (left, right):
            if not np.isfinite(m.xyz[j, m.subtree(idx)]).all():
                return None, "missing_endpoint"
            data = prop_geometry(m, idx, slice(j, j + 1))
            if data is None:
                return None, "unverified_box"
            center, rot, corners, half = data
            R = rot[0]
            if not np.allclose(R.T @ R, np.eye(3), atol=SHAPE_ATOL, rtol=0) or np.linalg.det(R) <= 0:
                return None, "invalid_orientation"
            local = (corners[0] - center[0]) @ R
            if np.max(np.abs(np.abs(local) - half)) > SHAPE_ATOL:
                return None, "nonrigid_box"
            boxes.append((center[0], local, np.linalg.norm(corners[0] - center[0], axis=1).max()))
        (c0, x0, r0), (c1, x1, r1) = boxes
        if np.max(np.abs(x1 - x0)) > SHAPE_ATOL:
            return None, "shape_mismatch"
        spheres.append((c0, c1, max(r0, r1) + SHAPE_ATOL))
    return spheres, None


def clearance(m, obs, a, b, speed):
    """Return conditional exclusions on the *masked* observation only.

    At timestamp t each object center must lie in both reachable balls.
    Therefore the larger of the two point-to-ball distances is a lower
    bound. Take the minimum across all body points and all objects.
    """
    if not np.isfinite(speed) or speed < 0 or not 0 <= a < b <= len(m.time):
        raise ValueError("invalid speed assumption or gap")

    def reject(reason, **details):
        return np.zeros(b - a, bool), dict(
            status=reason, feasible=False, speed_m_s=speed, clear_n=0, **details
        )

    if not m.props:
        return reject("no_objects")
    if any(not np.isnan(m.xyz[a:b, m.subtree(p)]).all() for p in m.props):
        raise ValueError("all object subtrees must be masked")
    if a == 0 or b == len(m.time):
        return reject("missing_flank")
    span = obs["span"][a - 1 : b + 1]
    if (
        span[0] < 0
        or not (span == span[0]).all()
        or not m.valid[a - 1 : b + 1].all()
        or not m.clock_valid[a : b + 1].all()
        or obs["cut_edges"][a : b + 1].any()
    ):
        return reject("discontinuity")
    spheres, reason = _spheres(m, a - 1, b)
    if reason:
        return reject(reason)
    if obs["prop_gap"][[a - 1, b]].any():
        return reject("unobserved_flank")
    t0, t1 = m.time[[a - 1, b]]
    minimum = max(np.linalg.norm(c1 - c0) for c0, c1, _ in spheres) / (t1 - t0)
    if minimum > speed + 1e-10:
        return reject("infeasible_speed", required_m_s=minimum)
    seat = m.xyz[a:b, m.root] - [0, 0, 0.105]
    points = np.concatenate((m.xyz[a:b, m.human], obs["sites"][a:b], seat[:, None]), axis=1)
    if not np.isfinite(points).all() or obs["sites"].shape[1] == 0:
        return reject("missing_body_witness")
    dt0 = (m.time[a:b] - t0)[:, None]
    dt1 = (t1 - m.time[a:b])[:, None]
    bound = np.full(b - a, np.inf)
    for c0, c1, radius in spheres:
        d0 = np.linalg.norm(points - c0, axis=2) - radius - speed * dt0
        d1 = np.linalg.norm(points - c1, axis=2) - radius - speed * dt1
        bound = np.minimum(bound, np.maximum(d0, d1).min(1))
    if not np.isfinite(bound).all():
        return reject("nonfinite_bound")
    clear = bound > CLEARANCE
    return clear, dict(
        status="clear" if clear.all() else "partial" if clear.any() else "insufficient_clearance",
        feasible=True,
        speed_m_s=speed,
        required_m_s=minimum,
        clear_n=int(clear.sum()),
        clear_ranges=[interval(m.frames, a + i, a + j) for i, j in ranges(clear)],
        min_bound_m=bound.min(),
        max_bound_m=bound.max(),
    )


def _fixed(f, count):
    """Allow only object-independent inputs and empty V replay buffers."""
    fields = (
        "frame time dt quality valid cut_edges span sites kinds plane paired_reach "
        "mu contact_tol proposal_guard terrain active edge flight dynamic d_status "
        "d_stride d_dense derivative_ok slide_review v4_semantic v4_semantic_reason "
        "v4_seat v4_seat_core v4_step v4_jump v4_step_extension v4_jump_extension"
    ).split()
    fixed = {k: f[k] for k in fields}
    for key in ("prop_observed", "prop_gap", "prop_deep", "prop_remote", "prop_timing"):
        fixed[key] = np.zeros(len(f["frame"]), bool)
    fixed["prop_scores"] = np.zeros((len(f["frame"]), count, f["prop_scores"].shape[2]))
    return fixed


def replay(m, fixed, cfg):
    """Recompute V and respect the same FK-validity and short-span rules as scene_features."""
    spans = fixed["span"].copy()
    for a, b in _spans(fixed):
        if b - a < 5:
            spans[a:b] = -1
    obs = _replay(m, {**fixed, "span": spans}, cfg)
    valid = np.column_stack(list(m.prop_valid.values()))
    missing = (spans >= 0) & ~valid.all(1)
    if (missing & ~obs["prop_gap"]).any() or not np.array_equal(spans, fixed["span"]):
        obs["span"] = fixed["span"]
        obs["prop_gap"] |= missing
        obs["prop_observed"] &= ~missing
        obs.update(classify(obs, cfg, "fusion"))
    return obs


def alternatives(m, obs, a, b):
    """Only remove direct gap review. Other reasons and unknown status stay fixed."""
    gap = obs["prop_gap"]
    other = (
        obs["prop_deep"]
        | obs["prop_remote"]
        | obs["prop_timing"]
        | obs["prop_incomplete"]
        | (~obs["interaction_observed"] & obs["paired_reach"])
    )
    current = obs["asset_review"]
    if not np.array_equal(current, (gap | other) & obs["v_enabled"]):
        raise ValueError("unaccounted review evidence")
    candidates = current[a:b] & gap[a:b] & ~other[a:b]

    def without(excluded):
        review = current.copy()
        review[a:b] &= ~(candidates & excluded)
        return review

    masks = dict(default=current, no_gap=without(True))
    checks = {}
    for speed in SPEEDS:
        clear, info = clearance(m, obs, a, b, speed)
        key = f"sphere_{speed}"
        masks[key] = without(clear)
        checks[key] = info
    return masks, checks


def _placement(f, original, core):
    longest = {
        "flat": _level_ranges(original, f),
        "interaction": ranges(
            core & f["interaction_observed"], f["frame"], f["time"], float(f["dt"]), f["cut_edges"]
        ),
    }
    for anchor, intervals in longest.items():
        pair = max(intervals, key=lambda x: x[1] - x[0], default=None)
        for length in LENGTHS:
            seen = set()
            for rank in range(5):
                row = dict(anchor=anchor, quarter=rank, length=length)
                if pair is None:
                    yield dict(row, status="no_anchor"), None
                    continue
                i, k = pair
                j = i + ((k - i - 1) * rank) // 4
                a = j - length // 2
                b = a + length
                row.update(anchor_interval=interval(f["frame"], i, k), frame=int(f["frame"][j]))
                if a < 0 or b > len(f["time"]):
                    yield dict(row, status="outside_take"), None
                elif a in seen:
                    yield dict(row, status="duplicate"), None
                elif f["frame"][b - 1] - f["frame"][a] != length - 1:
                    yield dict(row, status="nonconsecutive_ids"), None
                else:
                    seen.add(a)
                    yield dict(row, gap=interval(f["frame"], a, b)), (a, b)


def _stats(m, fixed, cfg, a, b, original, possible, core, core_windows):
    observed = erase(m, a, b)
    obs = replay(observed, fixed, cfg)
    masks, checks = alternatives(observed, obs, a, b)
    missing = np.zeros(len(m.frames), bool)
    missing[a:b] = True
    if obs["interaction_observed"][missing].any() or obs["interaction_bits"][missing].any():
        raise ValueError("unobserved object produced an interaction")
    w = Windows.from_seconds(m.dt)
    at_gap = exposure(possible, missing, w)
    at_core_gap = exposure(possible, missing & core, w)
    centers = {key: _centers({**obs, "asset_review": mask}) for key, mask in masks.items()}
    default = centers["default"]
    scores = {}
    for key, kept in centers.items():
        if (kept & ~possible).any() or (default & ~kept).any() or (kept & ~centers["no_gap"]).any():
            raise ValueError("unpaired review or window exposure")
        new = kept & ~original
        released = kept & ~default
        scores[key] = dict(
            kept_n=int(kept.sum()),
            lost_original_n=int((original & ~kept).sum()),
            new_n=int(new.sum()),
            new_core_n=int((new & core_windows).sum()),
            new_gap_core_n=int((new & at_core_gap).sum()),
            lost_outside_n=int((original & ~kept & ~at_gap).sum()),
            restored_n=int((released & original).sum()),
            added_core_n=int((released & core_windows).sum()),
            review_removed_n=int((masks["default"] & ~masks[key]).sum()),
        )
    return dict(
        status="evaluated",
        erased_core_n=int(core[a:b].sum()),
        target_original_n=int((original & at_gap).sum()),
        target_core_n=int(at_core_gap.sum()),
        review_n=int(masks["default"][a:b].sum()),
        partial_contact_n=int(obs["prop_incomplete"].sum()),
        checks=checks,
        arms=scores,
    )


def diagnose(m, f, cfg=SceneConfig()):
    if (
        not np.array_equal(m.frames, f["frame"])
        or not np.array_equal(m.time, f["time"])
        or not np.array_equal(m.valid, f["valid"])
        or float(f["dt"]) != m.dt
        or len(m.props) != f["prop_scores"].shape[1]
    ):
        raise ValueError("unpaired observations")
    if not m.props:
        return dict(status="no_objects", cases=[])
    fixed = _fixed(f, len(m.props))
    full = {**f, **classify(f, cfg, "fusion")}
    baseline = replay(m, fixed, cfg)
    for name in (
        "interaction_observed",
        "interaction_bits",
        "asset_review",
        "prop_incomplete",
        "prop_gap",
    ):
        if not np.array_equal(full[name], baseline[name]):
            raise ValueError("replay differs from original " + name)
    original = _centers(full)
    possible = _centers({**f, **classify(f, cfg, "fusion-no-V")})
    core = full["interaction_bits"] != 0
    core_windows = exposure(possible, core, Windows.from_seconds(m.dt))
    if (original & (~possible | core_windows)).any():
        raise ValueError("inconsistent baseline windows")
    visible = np.column_stack(list(m.prop_valid.values())).all(1) & ~full["prop_gap"]
    usable = np.zeros_like(visible)
    for i, j in _spans(f):
        if j - i >= 5:
            usable[i:j] = True
    cases = []
    for row, placement in _placement(full, original, core):
        if placement is not None:
            a, b = placement
            if not usable[a:b].all():
                row.update(status="unavailable_span")
            elif not visible[a:b].all():
                row.update(status="preexisting_gap")
            else:
                row.update(_stats(m, fixed, cfg, a, b, original, possible, core, core_windows))
        cases.append(row)
    return dict(
        status="passed",
        object_count=len(m.props),
        original_n=int(original.sum()),
        possible_n=int(possible.sum()),
        original_core_n=int(core.sum()),
        possible_core_n=int(core_windows.sum()),
        cases=cases,
    )


def _job(job):
    meta, root, path, checksum, cfg = job
    if meta["split"] not in ("development", "calibration"):
        raise ValueError("no blind access")
    record = desc(meta)
    if not meta["props"]:
        return dict(**record, status="no_objects", cases=[])
    f = load_arrays(_checked(path, checksum))
    m = load_source(root, meta)
    if [m.names[p] for p in m.props] != meta["props"]:
        raise ValueError("object identity mismatch")
    return dict(**record, **diagnose(m, f, cfg))


def aggregate(records):
    """One parent per row of evidence. Average distinct placements within each parent first."""
    paired = [r for r in records if r["status"] == "passed"]
    if len({(r["source"], r["parent_take"]) for r in paired}) != len(paired):
        raise ValueError("repeated parent recording")
    for group, data in strata(paired, fields=("rate", "family", "difficulty")):
        for anchor in ANCHORS:
            for length in LENGTHS:
                by_take = []
                counts = Counter()
                for r in data:
                    subs = [s for s in r["cases"] if s["anchor"] == anchor and s["length"] == length]
                    counts.update(s["status"] for s in subs)
                    valid = [s for s in subs if s["status"] == "evaluated"]
                    if valid:
                        by_take.append((r, valid))
                for arm in ARMS:
                    totals = Counter()
                    bounds = Counter()
                    for take, valid in by_take:
                        dt = float(take["dt"])
                        totals["original_s"] += take["original_n"] * dt
                        totals["possible_core_s"] += take["possible_core_n"] * dt
                        for row in valid:
                            if arm in row["checks"]:
                                info = row["checks"][arm]
                                bounds[info["status"]] += 1
                                totals["conditional_clear_s"] += info["clear_n"] * dt / len(valid)
                            for name in (
                                "target_original_n",
                                "target_core_n",
                                "erased_core_n",
                                "review_n",
                            ):
                                totals[name[:-2] + "_s"] += row[name] * dt / len(valid)
                            for name, n in row["arms"][arm].items():
                                totals[name[:-2] + "_s"] += n * dt / len(valid)
                    yield dict(
                        **group,
                        anchor=anchor,
                        length=length,
                        arm=arm,
                        tracked_takes=len(data),
                        evaluated_takes=len(by_take),
                        placements=counts,
                        bounds=bounds,
                        any_loss_takes=sum(
                            any(c["arms"][arm]["lost_original_n"] for c in rows) for _, rows in by_take
                        ),
                        any_new_core_takes=sum(
                            any(c["arms"][arm]["new_core_n"] for c in rows) for _, rows in by_take
                        ),
                        totals_s=dict(totals) if by_take else None,
                    )


def controls():
    """Same visible endpoints, either static or an unobserved out-and-back motion."""
    m = control_motion("static", 60)
    cfg = SceneConfig()
    sites, _, kinds, _ = body_sites(m)
    palms = sites[0, kinds == "palm"]
    near = palms[palms[:, 0].argmax()] + [0.1, 0, 0]
    # Each trip has two 100 ms velocity ramps and 700 ms at peak speed.
    a, b = 120, 240
    u = np.clip(np.minimum(m.time - 2, 4 - m.time), 0, 0.9)
    progress = np.where(u < 0.1, 5 * u**2, np.where(u < 0.8, u - 0.05, 0.8 - 5 * (0.9 - u) ** 2)) / 0.8
    for distance in (2.0, 3.6, 6.6):
        far = near + [distance, 0, 0]
        for moving in (False, True):
            center = np.broadcast_to(far, (len(m.time), 3)).copy()
            if moving:
                center += progress[:, None] * (near - far)
            q = with_box(m, center, (0.10, 0.10, 0.10))
            f, _ = scene_scan(q, np.zeros(len(m.frames), np.int8), cfg)
            full = {**f, **classify(f, cfg, "fusion")}
            core = full["interaction_bits"] != 0
            possible = _centers({**f, **classify(f, cfg, "fusion-no-V")})
            data = _stats(
                q,
                _fixed(f, 1),
                cfg,
                a,
                b,
                _centers(full),
                possible,
                core,
                exposure(possible, core, Windows.from_seconds(m.dt)),
            )
            yield dict(
                source="synthetic",
                fps=60,
                gap=[a, b],
                offset_m=distance,
                moving=moving,
                generated_peak_m_s=distance / 0.8 if moving else 0,
                **data,
            )


def run_study(out, *, run, tag, root, workers=1):
    if not 1 <= workers <= 8:
        raise ValueError("invalid worker count")
    run, root, out = Path(run), Path(root), Path(out)
    work, receipt = _jobs(run, tag)
    if read(run / "scans" / tag / "params.json")["variant"] != "G+D+V":
        raise ValueError("requires matched A1 with G+D+V")
    jobs = [(row, root, path, checksum, cfg) for row, _, path, checksum, cfg in work]
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            scan=receipt,
            tag=tag,
            workers=workers,
            authority="diagnostic",
            approved_training_seconds=0,
            input="non-test paired A1, fixed G D v4 and policy, V replay in fusion",
            controls="static body and cube, hidden approach and return or stationary. Peak is generated, never a gate input",
            targets="earliest longest original flat center run and visible tracked core",
            anchor="j = first + floor(q*(length-1)/4), q in 0..4. Erase L frames starting j - floor(L/2)",
            lengths=LENGTHS,
            arms=ARMS,
            speed_m_s=SPEEDS,
            clearance_m=CLEARANCE,
            shape_tolerance_m=SHAPE_ATOL,
            bounds="adjacent endpoints in same valid span, fixed rigid boxes, assumed center speed throughout gap",
            witnesses="all human joints, all contact sites and hip minus 0.105m, per frame across all objects",
            decision="only direct gap review may change. Conflict, partial contact, paired reach and unknown persist",
            metrics="unique HFD centers vs intact, core if any dependency touches an original tracked positive",
            denominator="possible centers apply fusion-no-V. Exclude repeated, truncated and unavailable gaps",
            strata="mean distinct placements within each parent then sum seconds over parents, separately per cell",
            limits="no validated speed or full surface or load, no inference of true absence or human error",
        ),
    )
    records = list(parallel(_job, jobs, workers))
    lines(out / "controls.jsonl", controls())
    lines(out / "by_take.jsonl", records)
    lines(out / "strata.jsonl", aggregate(records))
    summary = dict(
        authority="diagnostic",
        approved_training_seconds=0,
        eligible_takes=receipt["eligible_takes"],
        unavailable=len(receipt["unavailable"]),
        splits={
            split: dict(
                takes=dict(Counter(r["status"] for r in records if r["split"] == split)),
                placements=dict(
                    Counter(c["status"] for r in records if r["split"] == split for c in r["cases"])
                ),
            )
            for split in sorted({r["split"] for r in records})
        },
    )
    write(out / "summary.json", summary)
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--tag", required=True)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    print(encode(run_study(**vars(cli.parse_args()))))
