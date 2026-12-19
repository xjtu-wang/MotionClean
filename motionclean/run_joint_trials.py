"""Single-intervention replay of the joint transfer rules on the four original Run takes.

Each edit starts from the original file. The test never supplies times, geometry,
labels or the chosen acceleration to a detector. Only the reporting region is
limited to the edited transfer. No output is an exportable training index.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import validate
from .core import digest, read, write
from .dynamics import G
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load
from .lafan_report import grouped, table
from .run_flight import LIMIT, finite, trace
from .run_intervention import rooted, target
from .run_joint import ARMS, plan
from .run_level_study import choose, read_csv
from .run_phase_trials import ARC, STEP, jobs, loft, persistent_step

JOINT = "run-joint-r1"
PARENTS = {"arc": "run-phase-arc-r1", "step": "run-phase-step-r1", "selected": JOINT}
WIDTHS = (20, 30, 40, 60)
PROBES = (
    "source",
    "gravity",
    "linear",
    "lat20",
    "lat30",
    "cancel20",
    "cancel275",
    "cancel45",
    "cancel75",
)
EXTRAS = ("time_shift", "time_grid", "no_shape", "no_high", "joint_100", "joint_200")


def prescribed(c, dt, mode):
    """Invert second differences with fixed positions on both contact frames."""
    n = len(c) - 2
    if n < 1 or c.shape != (n + 2, 3) or dt <= 0 or not np.isfinite(c).all() or not np.isfinite(dt):
        raise ValueError("invalid bounded interval")
    if mode not in PROBES or mode == "source":
        raise ValueError("unknown test")
    load = np.zeros((n, 3))
    if mode == "linear":
        load[:, 2] = 1.0
    elif mode.startswith("lat"):
        load[:, 0] = 0.01 * int(mode[3:])
    elif mode.startswith("cancel"):
        if n == 1:
            raise ValueError("two samples required")
        amp = float("0." + mode[6:])
        s = (-1.0) ** np.arange(n)
        load[:, 0] = amp * (s - s.mean())
    d = np.diff(np.eye(n + 2), n=2, axis=0)
    y = np.linspace(c[0], c[-1], n + 2)
    y[1:-1] += np.linalg.solve(d[:, 1:-1], (load - [0, 0, 1]) * G * dt**2)
    np.testing.assert_allclose(
        np.diff(y, n=2, axis=0) / (G * dt**2) + [0, 0, 1], load, rtol=0, atol=1e-9
    )
    return y, load


def checked(root, panel):
    folder = root / PARENTS[panel]
    c = read(folder / "checksums.json")
    if set(c) != {p.name for p in folder.iterdir() if p.name != "checksums.json"} or any(
        digest(folder / f) != d for f, d in c.items()
    ):
        raise ValueError("changed parent")
    receipt = read(folder / "receipt.json")
    if (
        receipt["source"] != digest(root / "bridge-r1/checksums.json")
        or receipt["archive_sha256"] != ARCHIVE_SHA256
    ):
        raise ValueError("parent source changed")
    return read_csv(folder, "events.csv" if panel == "selected" else "trials.csv")


def panels(archive, root):
    records = validate(root)
    for panel in ("arc", "step"):
        prev = checked(root, panel)
        spec = ARC if panel == "arc" else STEP
        index = {(r["take"], int(r["start"]), r["mode"]): r for r in prev}
        if len(index) != len(prev):
            raise ValueError("repeated controls")
        for data in jobs(archive, root, panel):
            _, _, r, _, _, a, b, _, _ = data
            prior = {mode: index.pop((r["take"], a, mode)) for mode in spec}
            if any(int(f["end"]) != b for f in prior.values()):
                raise ValueError("changed trial")
            yield data, prior
        if index:
            raise ValueError("unpaired controls")
    for _, r, group, a, b, _ in choose(root, records, archive):
        if group == "additional":
            yield (archive, root, r, "extra", group, a, b, a, b), {}
    for event in checked(root, "selected"):
        if int(event["parent_kept"]) == int(event["frames"]):
            continue
        keys = [key for key in ("C", "J", "CJ") if event[key + "_pass"] == "1"]
        if keys:
            a, b = int(event["start"]), int(event["end"])
            r = records[event["take"]]
            yield (archive, root, r, "selected", "+".join(keys), a, b, a, b), {}


def modes(panel, n):
    if panel == "arc":
        return ARC
    if panel == "step":
        return STEP + ("up30", "down30")
    if panel == "extra":
        return ("source",) + tuple(d + str(w) for w in WIDTHS for d in ("up", "down"))
    if panel != "selected":
        raise ValueError(panel)
    return (
        tuple(k for k in PROBES if n >= 2 or not k.startswith("cancel"))
        + tuple(d + str(w) for w in (30, 40, 60, 80, 170) for d in ("up", "down"))
        + (("loft3", "loft12", "loft24") if n >= 3 else ())
    )


@lru_cache(maxsize=1)
def original(archive, root, name, member, sha):
    m, _ = load(archive, member)
    if m.take != name or m.sha256 != sha:
        raise ValueError("different input")
    t = trace(m, load_arrays(root / "bridge-r1/masks" / (name + ".npz")))
    return m, t, plan(m, t, sweep=True)


def modify(m, t, a, b, u, v, panel, mode):
    if mode == "source":
        return m
    if panel == "arc":
        c = t.com[u:v]
        return rooted(m, u, v, target(c, m.dt, mode) - c)
    if mode.startswith("loft"):
        return loft(m, t, a, b, int(mode[4:]) * 0.001)
    if mode.startswith(("up", "down")):
        mm = int(mode[2:]) if mode.startswith("up") else -int(mode[4:])
        return persistent_step(m, a, b, mm * 0.001)
    if panel != "selected":
        raise ValueError(mode)
    c = t.com[a - 1 : b + 1]
    y, _ = prescribed(c, m.dt, mode)
    return rooted(m, a - 1, b + 1, y - c)


def one(job):
    (archive, root, r, panel, group, a, b, u, v), parent = job
    m, t, full = original(archive, root, r["take"], r["member"], r["sha256"])
    rows = []
    for mode in modes(panel, b - a):
        edit = modify(m, t, a, b, u, v, panel, mode)
        other = t if mode == "source" else trace(edit)
        replay = plan(edit, other, sweep=True, region=(a, b))
        masks = {**replay.masks, **{k: replay.sweep[k] for k in EXTRAS}}
        base = masks["base"]
        sl = slice(a, b)
        core = slice(u, v)
        if mode == "source":
            for k, value in masks.items():
                frozen = full.masks[k] if k in full.masks else full.sweep[k]
                np.testing.assert_array_equal(frozen[sl], value[sl], err_msg=k)
        changed = other.com[core] - t.com[core]
        low = t.low_min[core] + changed[:, 2]
        if mode.startswith("loft"):
            np.testing.assert_allclose(low.min(), 0.001 * int(mode[4:]), atol=1e-10)
        # Exact three-point truth is prescribed at the inner samples only,
        # or on all gap frames when both support boundaries are included.
        bound = panel == "selected" and mode in PROBES and mode != "source"
        region = slice(u - 1, v + 1) if bound else core
        q = np.diff(other.com[region], n=2, axis=0) / (G * m.dt**2) + [0, 0, 1]
        if bound:
            _, expected = prescribed(t.com[region], m.dt, mode)
            np.testing.assert_allclose(q, expected, rtol=0, atol=1e-8)
        if mode == "gravity":
            np.testing.assert_allclose(q, 0, atol=1e-8)
        elif mode.startswith("loft"):
            np.testing.assert_allclose(q, np.repeat([[0, 0, 1]], len(q), axis=0), atol=1e-8)
        # Separate inherited errors from additions. For height changes,
        # the evaluated transition itself is the geometry risk set.
        high = bool((other.low_min[core] > 0).all())
        free = not other.contact[core].any()
        stable = bool(
            high and free and other.schedule.gate[core].all() and not other.cuts[a : b + 1].any()
        )
        aligned = any(e["start"] == a and e["end"] == b for e in replay.events)
        stage = np.zeros(len(base), bool)
        if mode.startswith(("up", "down")):
            stage[core] = True
        elif mode != "source":
            stage[core if bound else slice(u + 1, v - 1)] = np.linalg.norm(q, axis=1) > LIMIT
        row = dict(
            panel=panel,
            group=group,
            take=m.take,
            start=a,
            end=b,
            core_start=u,
            core_end=v,
            mode=mode,
            original_low_mm=finite(low.min(), 1000),
            reestimated_mm=finite(other.low_min[core].min(), 1000),
            displacement_mm=finite(np.linalg.norm(changed, axis=1).max(), 1000),
            cases=1,
            frames=b - a,
            core=v - u,
            special=int(stage.sum()),
            clear=int(high),
            unoccupied=int(free),
            cut=int(other.cuts[a : b + 1].any()),
            gate=int(other.schedule.gate[core].all()),
            opportunity=int(bool(replay.events)),
            aligned=int(aligned),
            stable=int(stable and aligned),
            height=int(replay.flags["all"][core].sum()),
            original=int(other.keep[core].sum()),
            outside_review=int(
                (other.keep & replay.flags["all"]).sum()
                - (other.keep[core] & replay.flags["all"][core]).sum()
            ),
        )
        if mode in parent:
            p = parent[mode]
            if int(p["rms_attach_full"]) != int(base[sl].all()) or int(p["rms_attach_add"]) != int(
                (base[core] & ~other.keep[core]).sum()
            ):
                raise ValueError("prior experiment did not replay")
        for k, y in masks.items():
            gain = y & ~base
            row.update(
                {
                    k + "_kept": int(y[core].sum()),
                    k + "_full": int(y[sl].all()),
                    k + "_new": int(y[sl].all() and not base[sl].all()),
                    k + "_add": int(gain[core].sum()),
                    k + "_lost": int((base[core] & ~y[core]).sum()),
                    k + "_special": int((y & stage).sum()),
                    k + "_exposure": int((gain & stage).sum()),
                }
            )
        rows.append(row)
    return rows


def study(archive, root, dest, workers):
    if dest.exists() or not 1 <= workers <= 4:
        raise ValueError("output or workers")
    env = environment()
    start = perf_counter()
    tasks = list(panels(archive, root))
    rows = []
    print("panels", len(tasks), flush=True)
    for i, result in enumerate(parallel(one, tasks, workers), 1):
        rows.extend(result)
        if i % 10 == 0 or i == len(tasks):
            print("done", i, len(rows), round(perf_counter() - start, 2), flush=True)
    skip = (
        "take",
        "start",
        "end",
        "core_start",
        "core_end",
        "original_low_mm",
        "reestimated_mm",
        "displacement_mm",
    )
    totals = grouped(rows, ("panel", "mode"), skip=(*skip, "group"))
    strata = grouped(rows, ("panel", "group", "mode"), skip=skip)
    stable = grouped([r for r in rows if r["stable"]], ("panel", "mode"), skip=(*skip, "group"))
    dest.mkdir(parents=True, exist_ok=False)
    for key, data in dict(trials=rows, summary=totals, strata=strata, stable=stable).items():
        table(dest, key, data)
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            parents={k: digest(root / v / "checksums.json") for k, v in PARENTS.items()},
            methods=ARMS + EXTRAS,
            workers=workers,
            positions=len(tasks),
            edits=len(rows) - len(tasks),
            rows=len(rows),
            wall_s=round(perf_counter() - start, 3),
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
