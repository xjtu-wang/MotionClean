"""Paired, single-event changes to the 14-segment COM, replayed from BVH.

All changes are diagnostic in-memory copies. The only known quantity is the
prescribed translational acceleration in the reference COM prior. These are
not observed flights, force-plate measurements or claims of feasible torques.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import validate
from .core import digest, read, write
from .dynamics import G
from .ingest import basis, forward
from .inventory import environment, parallel
from .kinematics import com_prior
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped, table
from .run_flight import LIMIT, arc_fit, episode_features, finite, replay_arms, trace

ARMS = ("source", "gravity", "half", "linear", "kink")
# Prescribe the horizontal and upward components of the missing support in units of mg.
SMOOTH = {"lat20": (0.2, 0.0), "lat30": (0.3, 0.0), "lat40": (0.4, 0.0), "lift25": (0.0, 0.25)}
PANELS = {"original": ARMS, "smooth": ("source", "gravity", *SMOOTH)}
AUDIT = "run-audit-r1"


def target(points, dt, mode):
    """Keep both endpoint positions. The kink is a 1 mm horizontal zigzag."""
    p = np.asarray(points, float)
    if (
        p.shape != (len(p), 3)
        or len(p) < 4
        or not np.isfinite(p).all()
        or dt <= 0
        or not np.isfinite(dt)
    ):
        raise ValueError("need four or more consecutive finite samples")
    if mode == "source":
        return p.copy()
    if mode not in ARMS and mode not in SMOOTH:
        raise ValueError("unknown curve")
    n = len(p) - 1
    k = np.arange(n + 1)
    out = p[0] + (k / n)[:, None] * (p[-1] - p[0])
    lateral, lift = SMOOTH.get(mode, (0.0, {"half": 0.5, "linear": 1.0}.get(mode, 0.0)))
    sag = 0.5 * G * dt**2 * k * (n - k)
    out[:, 2] += (1 - lift) * sag
    out[:, 0] -= lateral * sag
    if mode == "kink":
        out[1:-1, 0] += 0.001 * (-1) ** k[1:-1]
    out[[0, -1]] = p[[0, -1]]
    return out


def rooted(m, u, v, delta):
    if m.nodes[m.root].channels[:3] != ("Xposition", "Yposition", "Zposition") or m.root != 0:
        raise ValueError("expected root translation first")
    if not (
        0 <= u < v <= len(m.time)
        and delta.shape == (v - u, 3)
        and np.isfinite(delta).all()
        and np.all(delta[[0, -1]] == 0)
    ):
        raise ValueError("shift outside a bounded core")
    raw = m.raw.copy()
    raw[u:v, :3] += delta @ basis(m.up) / m.scale
    xyz, local, world, valid = forward(m.nodes, raw, m.scale, m.up)
    np.testing.assert_array_equal(local, m.local)
    np.testing.assert_array_equal(world, m.world)
    np.testing.assert_array_equal(valid, m.valid)
    np.testing.assert_allclose(xyz[u:v], m.xyz[u:v] + delta[:, None, :], atol=1e-12, rtol=0)
    for sl in (slice(None, u + 1), slice(v - 1, None)):
        np.testing.assert_array_equal(xyz[sl], m.xyz[sl])
    return replace(m, xyz=xyz, local=local, world=world, valid=valid, raw=raw)


def probes(points, dt):
    rms, az, rel = arc_fit(points, dt)
    # Every interior second difference is exact for a quadratic.
    r = np.linalg.norm(np.diff(points, n=2, axis=0) / (dt**2 * G) + [0, 0, 1], axis=1)
    return rms, az, rel, r


def fitted_demand(points, dt):
    """Least-squares COM acceleration in the phase vs gravity, in units of g."""
    if len(points) < 3 or not np.isfinite(dt) or dt <= 0 or not np.isfinite(points).all():
        raise ValueError("missing curvature")
    t = dt * (np.arange(len(points)) - (len(points) - 1) / 2)
    q = 0.5 * (t**2 - np.mean(t**2))
    return q @ (points - np.mean(points, axis=0)) / ((q @ q) * G) + [0.0, 0.0, 1.0]


def verify_audit(d):
    checks = read(d / "checksums.json")
    tables = {"arms", "events", "gaps", "spans", "channels", "takes", "noise", "analytic", "summary"}
    if set(checks) != {"receipt.json"} | {k + ".csv" for k in tables}:
        raise ValueError("incomplete Run evidence")
    for name, expected in checks.items():
        if digest(d / name) != expected:
            raise ValueError("changed Run evidence " + name)
    return read(d / "receipt.json")


def select(archive, root):
    meta = validate(root)
    if members(archive) != {name: r["member"] for name, r in meta.items()}:
        raise ValueError("changed archive")
    d = root / AUDIT
    receipt = verify_audit(d)
    if receipt["archive_sha256"] != ARCHIVE_SHA256 or receipt["source"] != digest(
        root / "bridge-r1/checksums.json"
    ):
        raise ValueError("changed study parent")
    with open(d / "events.csv", newline="", encoding="utf8") as fp:
        events = [r for r in csv.DictReader(fp) if r["opposite"] == "1" and int(r["core_n"]) >= 4]
    if len(events) != 96 or len({(r["take"], r["start"]) for r in events}) != len(events):
        raise ValueError("unpaired selection")
    for e in events:
        if meta[e["take"]]["family"] != "run" or e["gate"] != "1":
            raise ValueError("unexpected Run stratum")
        yield archive, meta[e["take"]], e


def _one(job):
    archive, meta, e, panel = job
    m, _ = load(archive, meta["member"])
    if m.sha256 != meta["sha256"] or m.take != e["take"]:
        raise ValueError("wrong source")
    a, b, u, v = [int(e[k]) for k in ("start", "end", "core_start", "core_end")]
    full, core, inner = slice(a, b), slice(u, v), slice(u + 1, v - 1)
    original = com_prior(m)[core]
    if not (0 < a <= u < v <= b < len(m.time) and v - u >= 4 and b - a == int(e["frames"])):
        raise ValueError("bad interval")
    rows = []
    for mode in PANELS[panel]:
        p = target(original, m.dt, mode)
        shift = p - original
        changed = m if mode == "source" else rooted(m, u, v, shift)
        t = trace(changed)
        np.testing.assert_allclose(t.com[core], p, atol=1e-12, rtol=0)
        rms, az, rel, r = probes(t.com[core], m.dt)
        if mode == "gravity":
            np.testing.assert_allclose(r, 0, atol=1e-9, rtol=0)
        if mode in ("half", "linear"):
            np.testing.assert_allclose(r, 0.5 if mode == "half" else 1.0, atol=1e-9, rtol=0)
        if mode == "kink" and (r <= LIMIT).any():
            raise ArithmeticError("weak zigzag")
        if mode in SMOOTH:
            lateral, lift = SMOOTH[mode]
            np.testing.assert_allclose(r, np.hypot(lateral, lift), atol=1e-9, rtol=0)
        events = list(episode_features(t))
        masks = replay_arms(t, events)
        match = next((g for g in events if (g["start"], g["end"]) == (a, b)), None)
        same = bool(match and (match["core_start"], match["core_end"]) == (u, v))
        if mode == "source" and (
            not same or int(e["kept"]) != t.keep[full].sum() or int(e["core_kept"]) != t.keep[core].sum()
        ):
            raise ValueError("frozen core changed")
        ok = bool(
            (t.low_min[core] > 0).all()
            and t.x["eligible"][core].all()
            and not t.contact[core].any()
            and not t.cuts[a : b + 1].any()
            and t.schedule.gate[core].all()
        )
        status = dict(
            take=m.take,
            start=a,
            end=b,
            core_start=u,
            core_end=v,
            mode=mode,
            rms_mm=finite(rms, 1000),
            az=finite(az),
            relative=finite(rel),
            max_shift_mm=finite(np.linalg.norm(shift, axis=1).max(), 1000),
            min_clearance_mm=finite(t.low_min[core].min(), 1000),
            min_demand=finite(r.min()),
            max_demand=finite(r.max()),
            cases=1,
            comparable=int(ok),
            same_phase=int(same),
            same_guard=int(t.schedule.gate[core].all()),
            air_samples=v - u,
            interior=v - u - 2,
            sg_high=int((t.distance[inner] > LIMIT).sum()),
            sg_high_empty=int(((t.distance[inner] > LIMIT) & ~t.contact[inner]).sum()),
            crosses_phase=int(t.reads_stance[inner].sum()),
            three_high=int((r > LIMIT).sum()),
            fixed_fit=int(rel <= LIMIT),
            review_fit=int(rel <= 0.35 and rms <= 0.002 and abs(az + G) <= 0.35 * G),
        )
        for code in ("bridge", "arc_core", "arc_event", "arc_anchored", "three_point", "ignore_empty"):
            y = masks[code]
            status[code + "_inner"] = int(y[inner].sum())
            status[code + "_full"] = int(y[full].all())
            status[code + "_core"] = int(y[core].all())
        if panel == "smooth":
            fit = fitted_demand(t.com[core], m.dt)
            probe = np.linalg.norm(fit)
            if mode in SMOOTH:
                np.testing.assert_allclose(fit, [lateral, 0.0, lift], atol=1e-9, rtol=0)
            for k, h in {
                "fit_horiz": np.linalg.norm(fit[:2]),
                "fit_vertical": fit[2],
                "fit_mg": probe,
            }.items():
                status[k] = finite(h)
            for name, check in (
                ("curvature", probe <= LIMIT),
                ("all_points", (r <= LIMIT).all()),
                ("position", rel <= LIMIT),
            ):
                # Constrain only this event's proposed additions. Existing
                # acceptances are recorded even if the new check disagrees.
                allowed = bool(check and same and match["arc_flanks"])
                status[name + "_review"] = int(allowed)
                status[name + "_full"] = int(allowed or status["bridge_full"])
                status[name + "_inner"] = len(r) if allowed else status["bridge_inner"]
        rows.append(status)
    shared = all(r["comparable"] for r in rows)
    same_all = all(r["same_phase"] for r in rows)
    return [dict(r, shared=int(shared), shared_phase=int(same_all)) for r in rows]


def aggregate(rows):
    start = list(rows[0]).index("cases")
    metrics = [k for k in list(rows[0])[start:] if not k.startswith("fit_")]
    for name, eligible in (
        ("all", lambda r: True),
        ("shared", lambda r: r["shared"]),
        ("stable", lambda r: r["shared"] and r["shared_phase"]),
    ):
        for r in rows:
            if eligible(r):
                yield dict(scope=name, mode=r["mode"], **{k: r[k] for k in metrics})


def run(archive, root, dest, workers, panel="original"):
    if dest.exists() or not 1 <= workers <= 4:
        raise ValueError("check output and worker count")
    tic = perf_counter()
    env = environment()
    jobs = [(*job, panel) for job in select(archive, root)]
    data = []
    for i, items in enumerate(parallel(_one, jobs, workers), 1):
        data.extend(items)
        if i % 4 == 0 or i == len(jobs):
            print(
                i,
                "/",
                len(jobs),
                "events",
                len(data),
                "rows",
                round(perf_counter() - tic, 1),
                flush=True,
            )
    dest.mkdir(exist_ok=False, parents=True)
    table(dest, "paired", data)
    table(dest, "summary", grouped(aggregate(data), ("scope", "mode")))
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            source=digest(root / AUDIT / "checksums.json"),
            archive_sha256=ARCHIVE_SHA256,
            events=len(jobs),
            rows=len(data),
            workers=workers,
            panel=panel,
            authority="reference_com_intervention",
            wall_s=round(perf_counter() - tic, 3),
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--panel", choices=tuple(PANELS), default="original")
    args = p.parse_args()
    run(args.archive, args.root, args.dest, args.workers, args.panel)
