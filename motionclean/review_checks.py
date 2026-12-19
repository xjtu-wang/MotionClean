"""Local observations to challenge the locked visual hypotheses on development data.

One side of every gap is treated as a separate sequence. Measured and inferred
quantities remain distinct. In particular, a low sole is not a load measurement.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .core import digest, interval, lines, ranges, read, rows, write
from .geometry import prop_geometry, signed_box_distance, support_margin
from .inventory import environment, frozen, load_arrays, load_source, parallel
from .pipeline import verify_snapshot


def _num(x):
    return None if not np.isfinite(x) else round(float(x), 6)


def _vector(x):
    return list(map(_num, x))


def _limits(x):
    ok = np.asarray(x)[np.isfinite(x)]
    return _vector((ok.min(), ok.max())) if ok.size else [None, None]


def _speed(x, t):
    if len(t) < 2:
        return np.full_like(x, np.nan, dtype=float)
    return np.gradient(x, t, axis=0)


def _props(m, sl, hands, p):
    records = []
    t = m.time[sl]
    for idx in m.props:
        geom = prop_geometry(m, idx, sl)
        if geom is None:
            records.append(dict(geometry="missing"))
            continue
        c, R, _, ext = geom
        points = (hands - c[:, None]) @ R
        distance = signed_box_distance(points, ext)
        visible = np.isfinite(points).all((1, 2))
        speeds = np.full(distance.shape, np.nan)
        body = np.full(len(c), np.nan)
        for a, b in ranges(visible):
            speeds[a:b] = np.linalg.norm(_speed(points[a:b], t[a:b]), axis=2)
            body[a:b] = np.linalg.norm(_speed(c[a:b], t[a:b]), axis=1)
        tracks = []
        for h in range(points.shape[1]):
            near = np.abs(distance[:, h]) < 0.05
            same = (speeds[:, h] < 0.2) & (body > 0.09)
            tracks.append(
                dict(
                    gap_m=_num(distance[p, h]),
                    relative_m_s=_num(speeds[p, h]),
                    signed_range_m=_limits(distance[:, h]),
                    within_5cm_s=round(near.sum() * m.dt, 5),
                    moving_together_near_s=round((near & same).sum() * m.dt, 5),
                )
            )
        records.append(
            dict(geometry="estimated", valid_n=int(visible.sum()), box_m_s=_num(body[p]), palms=tracks)
        )
    return records


def probe(m, f, case, radius_s=0.6):
    if not np.array_equal(f["frame"], m.frames) or not np.array_equal(f["time"], m.time):
        raise ValueError("timeline drift")
    if not (case["start"] <= case["peak"] < case["end"] and m.sha256 == case["sha256"]):
        raise ValueError("foreign source or peak outside review")
    j = int(np.searchsorted(m.frames, case["peak"]))
    if j >= len(m.frames) or m.frames[j] != case["peak"]:
        raise ValueError("missing source sample")
    this = dict(case_id=case["case_id"], peak=case["peak"], sha256=m.sha256)
    if f["span"][j] < 0:
        return dict(**this, status="unassessed")
    # Do not let a pose on the opposite side of a cut corroborate continuity.
    lo, hi = next((a, b) for a, b in m.pieces(f["span"] == f["span"][j], f["cut_edges"]) if a <= j < b)
    w = round(radius_s / m.dt)
    a, b = max(lo, j - w), min(hi, j + w + 1)
    sl = slice(a, b)
    p = j - a
    t = m.time[sl]
    xyz = m.xyz[sl]
    hip = xyz[:, m.root]
    root_v = _speed(hip, t)
    sites = f["sites"][sl]
    k = f["kinds"]
    palms = sites[:, k == "palm"]
    soles = sites[:, k == "foot"]
    low = soles[:, :, 2].min(1)
    point_v = _speed(sites, t)
    plane = f["plane"][sl]
    ground = f["grounded"][sl][:, k == "foot"]
    com = f["com"][sl]
    foot_v = point_v[:, k == "foot"]
    # Unsmoothed finite differences and original skeleton only for the second look.
    side = []
    for name in ("Left", "Right"):
        indices = np.flatnonzero((k == "foot") & (f["sides"] == name))
        if not len(indices):
            continue
        feet = sites[:, indices]
        speed = np.linalg.norm(point_v[:, indices, :2], axis=2)
        heights = feet[:, :, 2]
        face = feet[:, -1] - feet[:, 0]
        pitch = np.arctan2(face[:, 2], np.linalg.norm(face[:, :2], axis=1))
        support = f["grounded"][sl][:, indices].any(1)
        changes = [int(m.frames[a + i]) for i in (np.flatnonzero(support[:-1] != support[1:]) + 1)]
        travel = np.linalg.norm(feet[-1, :, :2] - feet[0, :, :2], axis=1)
        side.append(
            dict(
                side=name,
                z_m=_vector(heights[p]),
                horizontal_m_s=_vector(speed[p]),
                delta_xy_m=_vector(travel),
                low_range_m=_limits(heights.min(1)),
                sole_pitch_deg=_num(np.rad2deg(pitch[p])) if len(indices) > 1 else None,
                grounded=bool(support[p]),
                support_s=_num(support.sum() * m.dt),
                changes=changes,
            )
        )
    other = {}
    for part in ("palm", "knee"):
        ids = k == part
        if ids.any():
            d = sites[p, ids, 2] - low[p]
            other[part] = dict(
                above_low_foot_m=_vector(d), speed_m_s=_vector(np.linalg.norm(point_v[p, ids], axis=-1))
            )
    if palms.shape[1] == 2:
        other["palm"]["separation_m"] = _num(np.linalg.norm(palms[p, 0] - palms[p, 1]))
        other["palm"]["min_above_low_m"] = _limits(palms[:, :, 2] - low[:, None])[0]
    for part, aliases in (
        ("elbow", ("ForeArm", "Elbow")),
        ("chest", ("Spine3", "Chest")),
        ("ankle", ("Foot", "Ankle")),
    ):
        ii = [
            i
            for i in m.human
            if any(m.names[i] == prefix + alias for prefix in ("Left", "Right", "") for alias in aliases)
        ]
        if not ii:
            continue
        other[part] = dict(above_low_foot_m=_vector(xyz[p, ii, 2] - low[p]))
        if len(ii) == 2:
            sep = np.linalg.norm(xyz[:, ii[0]] - xyz[:, ii[1]], axis=1)
            other[part].update(separation_m=_num(sep[p]), range_m=_limits(sep))
    wrist_knee = None
    if (k == "knee").any() and palms.shape[1]:
        wrist_knee = _num(
            np.min(np.linalg.norm(palms[p, :, None] - sites[p, k == "knee"][None], axis=2))
        )
    step = np.linalg.norm(np.diff(hip, axis=0), axis=1)
    turns = {}
    human = [i for i in m.human if m.nodes[i].channels and "Estimated" not in m.names[i]]
    unchanged = 0
    if b - a >= 2:
        local = m.local[sl][:, human]
        rotation = Rotation.from_quat(local.reshape(-1, 4)).as_matrix().reshape(len(t), len(human), 3, 3)
        delta = rotation[1:] @ np.swapaxes(rotation[:-1], -1, -2)
        angle = Rotation.from_matrix(delta.reshape(-1, 3, 3)).magnitude().reshape(len(t) - 1, -1)
        unchanged = int(np.sum((angle.max(1) < 1e-10) & (step < 1e-10)))
        for i, q in enumerate(human):
            if m.names[q].endswith(
                ("Hips", "Head", "Hand", "Shoulder", "Spine3", "Chest", "Foot", "Leg", "Arm")
            ):
                turns[m.names[q]] = _num(np.rad2deg(angle[:, i].max()))
    gap = ~ground.any(1)
    off = [list(interval(m.frames, a + i, a + stop)) for i, stop in ranges(gap)]
    # Static projection onto *all* feet is an intentionally optimistic control.
    margins = support_margin(com, soles, np.ones_like(ground))
    footprint = soles[:, :, :2].mean(1)
    around = slice(max(0, p - 2), min(len(t), p + 3))
    selected_v = foot_v[p, soles[p, :, 2].argmin()]
    return dict(
        **this,
        status="passed",
        checked=list(interval(m.frames, a, b)),
        samples=len(t),
        body_height_m=_num(np.ptp(xyz[p, m.human, 2])),
        root_step_m=_vector(np.linalg.norm(np.diff(hip[around], axis=0), axis=1)),
        root_peak_m_s=_vector(root_v[p]),
        root_speed_range=_limits(np.linalg.norm(root_v, axis=1)),
        root_height_range_m=_limits(hip[:, 2]),
        root_min_frame=int(m.frames[a + hip[:, 2].argmin()]),
        root_minus_feet_xy_m=_num(np.linalg.norm(hip[p, :2] - footprint[p])),
        root_above_low_m=_num(hip[p, 2] - low[p]),
        unchanged_steps=unchanged,
        max_turn_deg=turns,
        planes_m=_limits(plane),
        lowest_xy_m_s=_num(np.linalg.norm(selected_v[:2])),
        sides=side,
        ground_gap=off,
        low_m=_num(low[p]),
        low_range_m=_limits(low),
        sites=other,
        nearest_palm_knee_m=wrist_knee,
        com_margin_all_feet_m=_num(margins[p]),
        margin_bounds_m=_limits(margins),
        acc_m_s2=_vector(f["acc"][j]),
        acc_horizontal_range=_limits(np.linalg.norm(f["acc"][sl, :2], axis=1)),
        com_velocity_m_s=_vector(f["velocity"][j]),
        com_vertical_range=_limits(f["velocity"][sl, 2]),
        force_residual_range=_limits(f["dynamic"][sl]),
        props=_props(m, sl, palms, p),
        active_v4=[k for k in ("seat", "step", "jump", "platform", "semantic") if f["v4_" + k][j]],
        contact_conflict=bool(f["conflict"][j]),
        missing_asset=not bool(f["interaction_observed"][j]),
    )


def _batch(job):
    m, root, scan, requests = job
    if m["split"] != "development":
        raise ValueError("only development observations may be reconsidered")
    source = load_source(root, m)
    f = load_arrays(scan / "cache" / (m["id"] + ".b.npz"))
    return [probe(source, f, r) for r in requests]


def run_checks(run, root, desk, out, workers=1):
    report = read(desk / "report.json")
    scan = run / "scans" / report["tag"]
    verify_snapshot(scan)
    if (
        read(desk / "batch.json")["blind"]
        or report["protocol"]["snapshot"] != digest(scan / "checksums.json")
        or read(desk / "agent_lock.json")["sha256"] != digest(desk / "agent_lock.jsonl")
    ):
        raise ValueError("requires the original locked development review")
    locked = {r["case_id"]: r for r in rows(desk / "agent_lock.jsonl")}
    lookup = {m["id"]: m for m in frozen(run) if m["split"] == "development"}
    batches = defaultdict(list)
    for r in rows(desk / "agent_review.jsonl"):
        if r["id"] not in lookup or r.get("agent") != locked.get(r["case_id"]):
            raise ValueError("altered development observation")
        if r.get("agent"):
            batches[r["id"]].append(r)
    results = [
        r
        for batch in parallel(_batch, [(lookup[k], root, scan, v) for k, v in batches.items()], workers)
        for r in batch
    ]
    if len(results) != len(locked) or {r["case_id"] for r in results} != set(locked):
        raise ValueError("incomplete coverage")
    out.mkdir(parents=True, exist_ok=False)
    lines(out / "checks.jsonl", sorted(results, key=lambda r: r["case_id"]))
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            first_pass=digest(desk / "agent_review.jsonl"),
            checks_sha256=digest(out / "checks.jsonl"),
            checked=len(results),
            takes=len(batches),
            radius_s=0.6,
            authority="non_independent_self_audit",
            truth=False,
            caveats="Unsmoothed finite differences within intact spans. Grounded, force, prop shapes and COM are hypotheses.",
        ),
    )
    print(len(results), "controlled checks across", len(batches), "development takes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "root", "desk", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    run_checks(**vars(cli.parse_args()))
