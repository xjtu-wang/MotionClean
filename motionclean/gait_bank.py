"""Capture immutable stride evidence for repeated paired scoring on 62.

Only detector outputs and source observables are given to decision functions.
Reference masks and editing coordinates are saved separately for the evaluator.
No pickle, BVH copies, or modified training indexes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .bridge_report import risk_flags
from .core import digest, read, write
from .gait_challenge import SHAPES, build, controls, edit
from .gait_contrasts import targets
from .gait_dynamics import mass_tracks
from .gait_resolution import slopes
from .gait_sequence_study import intervene, marks, sample
from .gait_stability import brackets
from .gait_study import PARENT, frozen, records
from .gait_trials import get, jobs
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256
from .lafan_report import ROOT, read_refs
from .run_flight import trace
from .run_gait import plan

TRACE = "keep cuts com contact side z low low_min low_max speed".split()
SCENE = "valid quality dt plane cut_edges".split()
FLAGS = "risk unassigned rolling seen rejected disagree".split()
CALCULATED = "level heel missing rising blind steady pair bias spin coherent phase single weight fit joint_fit union_fit danger".split()
PARENT_ARMS = ("original", "phase")
SCHEMA = 1


def capture(m, t, s, full=True):
    masks, w, _ = sample(m, t, s)
    parts = dict(
        trace={k: getattr(t, k) for k in TRACE},
        scene={k: t.f[k] for k in SCENE},
        flags={k: s.flags[k] for k in FLAGS},
        masks={k: masks[k] for k in PARENT_ARMS},
        measured={k: w[k] for k in CALCULATED},
        local=brackets(m, t),
        derived={"grade": slopes(t)},
    )
    if full:
        parts["derived"]["tracks"] = mass_tracks(m, t)
    return parts, w


def freeze(path, parts):
    arrays = {f"{k}__{name}": np.asarray(v) for k, x in parts.items() for name, v in x.items()}
    if any(a.dtype.hasobject for a in arrays.values()):
        raise TypeError("object not allowed")
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    return digest(path)


def restore(path, signature):
    if digest(path) != signature:
        raise ValueError("altered evidence")
    data = {}
    with np.load(path, allow_pickle=False) as src:
        for key in src.files:
            group, name = key.split("__", 1)
            data.setdefault(group, {})[name] = src[key]
    return data


def inputs(data):
    t = SimpleNamespace(**data["trace"], f=data["scene"])
    t.f["dt"] = float(t.f["dt"])
    s = SimpleNamespace(masks={"base": data["masks"]["original"]}, flags=data["flags"])
    return t, s, data["measured"], data["local"], data["derived"]


def raw(job):
    archive, root, r, ref = job
    m, t = get(archive, root, r["member"], r["take"], r["sha256"])
    s = plan(m, t)
    parts, w = capture(m, t, s)
    rel = Path("masks") / (m.take + ".npz")
    src = risk_flags(
        m, ref, *(load_arrays(root / folder / rel) for folder in ("probes-r1", "local-r2", "bridge-r1"))
    )
    if r["family"] == "run":
        for arm in ("base", "P", "MPE"):
            np.testing.assert_array_equal(s.masks[arm], frozen(root, m.take, len(t.keep), arm))
        src.update({"test_" + key: v for key, v in marks(t, s, w).items()})
    return parts, dict(flags=src), [dict(take=m.take, family=r["family"], sha256=r["sha256"])]


def simulation(job):
    panel, kind, value, hz, p, kw = job
    c = build(job)
    m = c.motion
    t = trace(m)
    s = plan(m, t)
    parts, _ = capture(m, t, s)
    core, support = targets(c, panel, kind)
    wrong = support & (~np.isfinite(t.f["plane"]) | (np.abs(t.f["plane"] - c.level) > 0.020 + 1e-9))
    row = dict(
        panel=panel,
        kind=kind,
        value=value,
        hz=hz,
        phase=p,
        steps=kw.get("count", 0),
        stride=kw.get("stride", 12),
        airtime=kw.get("airtime", 5),
        gap_mm=round(kw.get("low_gap", 0) * 1000),
        pitch_mm=round(kw.get("pitch_heel", 0) * 1000),
        frames=int(core.sum()),
        stance=int(support.sum()),
        wrong=int(wrong.sum()),
        loaded=int((core & c.loaded).sum()),
        visible=int((core & np.isfinite(t.z).all(1)).sum()),
        quality=int((core & (t.f["quality"] != 0)).sum()),
    )
    if not core.any():
        raise ValueError(f"empty target {job}")
    return parts, dict(test=dict(core=core, support=support, wrong=wrong)), [row]


def replay(job, full):
    archive, root, r, mode, locations = job
    bundle = {}

    def store(m, t, s):
        parts, w = capture(m, t, s, full)
        bundle.update(parts)
        return parts["masks"], w

    rows = intervene(job, methods=PARENT_ARMS, assess=store, edit=edit)
    ref = {}
    if mode.startswith("shift"):
        # Use the frozen plane only for evaluating the shifted stance.
        _, original = get(archive, root, r["member"], r["take"], r["sha256"])
        plane = bundle["scene"]["plane"]
        difference = plane - original.f["plane"] - int(mode[5:]) * 0.001
        ref["wrong"] = ~np.isfinite(plane) | (np.abs(difference) > 0.020 + 1e-9)
    for row, loc in zip(rows, locations, strict=True):
        row.update(landing=loc.j, release=loc.toeoff)
        if mode in SHAPES and (row["old_min_mm"] is None or row["old_min_mm"] < 21.999):
            raise ValueError("insufficient intended clearance")
        if row["stance"] and int(ref["wrong"][loc.j : loc.toeoff].sum()) != row["wrong"]:
            raise ValueError("stance mismatch")
    return bundle, dict(test=ref), rows


def tasks(archive, root, items, panel):
    if panel == "ik":
        yield from controls()
    elif panel == "target":
        from .gait_target import jobs as restored_jobs

        yield from restored_jobs(archive, root, items)
    elif panel == "raw":
        refs = read_refs(ROOT, items)
        for key, r in items.items():
            if r["family"] in ("run", "obstacles"):
                yield archive, root, r, refs[key]
    else:
        for job in jobs(archive, root, items, panel):
            yield job
            if job[3] == "source":
                for mode in SHAPES:
                    choices = job[4]
                    for locs in [choices] if panel == "batch" else [[x] for x in choices]:
                        yield *job[:3], mode, locs


def collect(arg):
    dest, panel, i, job = arg
    if panel == "ik":
        obs, ref, info = simulation(job)
    elif panel == "raw":
        obs, ref, info = raw(job)
    else:
        obs, ref, info = replay(job, panel not in ("single", "target"))
    signs = {}
    for group, pack in (("measure", obs), ("truth", ref)):
        signs[group] = freeze(dest / group / f"{i:05d}.npz", pack)
    return dict(index=i, **signs, info=info)


def check(dest):
    files = read(dest / "checksums.json")
    if set(files) != {"receipt.json", "index.json"} or any(
        digest(dest / name) != d for name, d in files.items()
    ):
        raise ValueError("invalid evidence index")
    r = read(dest / "receipt.json")
    rows = read(dest / "index.json")
    if (
        r["schema"] != SCHEMA
        or r["archive_sha256"] != ARCHIVE_SHA256
        or len(rows) != r["jobs"]
        or [row["index"] for row in rows] != list(range(len(rows)))
    ):
        raise ValueError("invalid evidence metadata")
    return r, rows


def study(archive, root, dest, workers, panel):
    if dest.exists() or not 1 <= workers <= 8:
        raise ValueError("new destination and 1–8 workers required")
    at = perf_counter()
    env = environment()
    items = records(archive, root)
    todo = list(tasks(archive, root, items, panel))
    (dest / "measure").mkdir(parents=True, exist_ok=False)
    (dest / "truth").mkdir()
    rows = []
    for j, row in enumerate(
        parallel(collect, [(dest, panel, i, x) for i, x in enumerate(todo)], workers), 1
    ):
        rows.append(row)
        if j % 10 == 0 or j == len(todo):
            print(j, len(todo), round(perf_counter() - at, 1), flush=True)
    write(dest / "index.json", rows)
    write(
        dest / "receipt.json",
        dict(
            schema=SCHEMA,
            selection=digest(root / "run-gait-bounds-raw-r1" / "checksums.json")
            if panel == "target"
            else None,
            panel=panel,
            jobs=len(rows),
            cases=sum(len(r["info"]) for r in rows),
            archive_sha256=ARCHIVE_SHA256,
            parent=digest(root / PARENT / "checksums.json"),
            environment=env,
            workers=workers,
            elapsed_s=round(perf_counter() - at, 2),
        ),
    )
    write(
        dest / "checksums.json", {name: digest(dest / name) for name in ("receipt.json", "index.json")}
    )
    check(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "root", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--panel", choices=("raw", "ik", "batch", "single", "target"), required=True)
    p.add_argument("--workers", type=int, default=2)
    study(**vars(p.parse_args()))
