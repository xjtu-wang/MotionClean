"""Record original denominators, source provenance and freeze groups before calibration."""

from __future__ import annotations

import platform
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, lines, read, stable_seed, write
from .ingest import load_bvh
from .quality_scan import features

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "9ce3d2f2a9d679f51ce73a7e7a7eddca877c0697"
PREVIEWED = {"J1", "H1", "N1", "S0_normal_walk_0"}
SPLITS = ("development", "calibration", "test")


def revision():
    if (ROOT / ".git/HEAD").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    path = ROOT / ".work/deployment.json"
    return read(path)["commit"] if path.exists() else "unversioned"


def environment():
    return dict(
        code=revision(),
        baseline=BASELINE,
        python=platform.python_version(),
        libraries={k: version(k) for k in ["numpy", "scipy", "osqp", "pillow", "openpyxl", "ezc3d"]},
        machine=platform.machine(),
        lock_sha256=digest(ROOT / "uv.lock"),
    )


def family(take, props):
    """Weak strata for sampling only. Never ground truth or a scan input."""
    p = " ".join(props).lower()
    name = take.lower()
    for needle, value in [("chair", "chair_track"), ("crate", "crate_track"), ("box", "box_track")]:
        if needle in p:
            return value
    for needle, value in [
        ("squat", "squat"),
        ("sprint", "sprint"),
        ("turn", "turn"),
        ("jog", "jog"),
        ("push", "push_name"),
        ("walk", "walk"),
        ("reach", "reach"),
        ("sidestep", "sidestep"),
        ("shuffle", "shuffle"),
        ("step", "step_name"),
        ("blade", "blade"),
        ("mixed", "mixed"),
    ]:
        if needle in name:
            return value
    return "unspecified"


def freeze(rows, seed):
    grouped = defaultdict(list)
    for r in rows:
        key = r["actor"] if r["source"] == "kuopio" else r["parent_take"]
        grouped[(r["source"], key)].append(r)
    strata = defaultdict(list)
    assigned = {}
    for key, group in grouped.items():
        r = sorted(group, key=lambda x: x["take"])[0]
        if key[0] == "synthetic" or (key[0] == "hold" and key[1] in PREVIEWED):
            assigned[key] = "development"
        else:
            strata[(key[0], r["family"], r["difficulty"])].append(key)
    # A deterministic stagger prevents many small strata from all entering the same split.
    offset = 0
    for stratum in sorted(strata):
        order = sorted(strata[stratum], key=lambda k: stable_seed(k, seed))
        for i, key in enumerate(order):
            phase = (i + offset) % 5
            assigned[key] = "calibration" if phase == 2 else "test" if phase == 4 else "development"
        offset += len(order)
    for key, group in grouped.items():
        for row in group:
            row["split"] = assigned[key]
    return rows


def parallel(job, items, workers):
    if workers == 1:
        yield from map(job, items)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(job, items, chunksize=1)


def _profile(item):
    start = perf_counter()
    path, source, actor, expected, cache = item
    take = path.stem
    base = dict(
        source=source,
        actor=actor,
        take=take,
        parent_take=take,
        sha256=expected,
        file=path.name,
        family="unknown",
        difficulty="unknown",
        id=f"{source}-{expected[:16]}",
    )
    try:
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(path.name)
        m = load_bvh(path, source=source, actor=actor)
        if m.sha256 != expected:
            raise ValueError("source checksum mismatch")
        ingested = perf_counter()
        f = features(m)
        computed = perf_counter()
        meta = m.metadata()
        height = np.ptp(m.xyz[m.valid][:, m.human, 2], axis=1)
        if not len(height):
            raise ValueError("no valid FK sample")
        bones = [
            (j, m.nodes[j].parent)
            for j in m.human
            if j != m.root and not any(c.endswith("position") for c in m.nodes[j].channels)
        ]
        a, b = map(list, zip(*bones))
        lengths = np.linalg.norm(m.xyz[:, a] - m.xyz[:, b], axis=2)
        errors = np.abs(lengths - np.array([np.linalg.norm(m.nodes[i].offset) * m.scale for i in a]))
        feet = [i for i in m.human if "Sole" in m.names[i] and "_tip" not in m.names[i]]
        h = float(np.quantile(height, 0.95))
        # Prone and floor-only motion can have very little vertical span.
        extent = np.ptp(m.xyz[m.valid][:, m.human], axis=1).max(axis=1)
        unit_check = float(np.quantile(extent, 0.95))
        if not 0.40 < unit_check < 2.60 or np.nanmax(errors) > 1e-5:
            raise ValueError("coordinate units or FK bone-length check failed")
        with (cache / (base["id"] + ".a.npz")).open("xb") as out:
            np.savez_compressed(out, **f)
        return {
            **base,
            **meta,
            "family": family(m.take, meta["props"]),
            "cache_sha256": digest(cache / (base["id"] + ".a.npz")),
            "difficulty": str(f["group"]).split("/")[-1],
            "p95_root_speed_m_s": float(f["activity"]),
            "height_p95_m": h,
            "max_axis_extent_p95_m": unit_check,
            "processing_s": dict(
                ingest=ingested - start,
                quality_features=computed - ingested,
                validation_cache=perf_counter() - computed,
            ),
            "max_bone_error_m": float(np.nanmax(errors)),
            "initial_hip_xyz_m": m.xyz[np.flatnonzero(m.valid)[0], m.root].tolist(),
            "initial_low_sole_m": float(np.min(m.xyz[np.flatnonzero(m.valid)[0], feet, 2]))
            if feet
            else None,
            "duration_s": len(m.frames) * m.dt,
            "status": "ready",
        }
    except (OSError, ValueError, IndexError, RuntimeError, StopIteration) as exc:
        return {
            **base,
            "status": "missing_data" if isinstance(exc, FileNotFoundError) else "failed",
            "reason": f"{type(exc).__name__}: {exc}",
            "duration_s": None,
        }


def inventory(source, root, out, seed=20261219, workers=1, subset=None):
    started = perf_counter()
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    cache = out / "cache"
    cache.mkdir()
    root = Path(root)
    if source == "hold":
        from scripts.hold_objects import manifest

        objs = list(manifest(root))
        version = objs[0]["commit"]
        actor = "hold-performer"
        todo = [
            (root / obj["path"], source, actor, obj["sha256"], cache)
            for obj in objs
            if subset is None or Path(obj["path"]).stem in subset
        ]
        if subset is not None and (len(todo) != len(subset) or not set(subset) <= PREVIEWED):
            raise ValueError("use only predeclared development previews before freezing the full pool")
    elif source == "synthetic":
        p = root / "synthetic.bvh"
        todo = [(p, source, "fixture", digest(p), cache)]
        version = BASELINE
    else:
        raise ValueError("use the separate Kuopio sensor adapter")
    if not todo:
        raise ValueError("empty manifest")
    write(
        out / "protocol.json",
        dict(
            **environment(),
            source=source,
            source_commit=version,
            seed=seed,
            source_count=len(todo),
            upstream_count=len(objs) if source == "hold" else len(todo),
            preview_only=bool(subset),
            quality="A1",
            scene="G+D+V",
            authority="review",
            actor_or_take="take",
            policy_default_unchanged=True,
            license_file="SOURCES.md",
            predeclared_preview=sorted(PREVIEWED),
            split_ratio=[0.6, 0.2, 0.2],
            matching={
                "peak_tolerance_s": 0.05,
                "min_iou": 0.5,
                "assignment": "maximum cardinality then score",
            },
            evaluation="no automatic promotion or frozen-label tuning",
            budgets=None,
        ),
    )
    result = []
    for i, r in enumerate(parallel(_profile, todo, workers)):
        if i % 10 == 0 or r["status"] != "ready":
            print(i + 1, len(todo), r["id"], r["status"], r.get("reason", ""), flush=True)
        result.append(r)
    if len({r["sha256"] for r in result}) != len(result):
        raise ValueError("duplicate original detected")
    freeze(result, seed)
    lines(out / "inventory.jsonl", result)
    lines(
        out / "split.jsonl",
        (
            {
                k: r[k]
                for k in (
                    "id",
                    "source",
                    "take",
                    "parent_take",
                    "sha256",
                    "family",
                    "difficulty",
                    "split",
                )
            }
            for r in result
        ),
    )
    summary = defaultdict(list)
    for r in result:
        summary[(r["source"], r["family"], r["difficulty"], r["split"], r["status"])].append(r)
    lines(
        out / "coverage.jsonl",
        (
            dict(
                source=key[0],
                family=key[1],
                difficulty=key[2],
                split=key[3],
                status=key[4],
                samples=len(group),
                independent_takes=len({r["parent_take"] for r in group}),
                seconds=sum(r["duration_s"] or 0 for r in group),
            )
            for key, group in sorted(summary.items())
        ),
    )
    write(
        out / "inventory_cost.json",
        dict(
            workers=workers,
            wall_s=perf_counter() - started,
            worker_seconds={
                k: sum(m.get("processing_s", {}).get(k, 0) for m in result)
                for k in ("ingest", "quality_features", "validation_cache")
            },
        ),
    )
    write(
        out / "freeze.json",
        {
            name: digest(out / name)
            for name in (
                "inventory.jsonl",
                "split.jsonl",
                "protocol.json",
                "coverage.jsonl",
                "inventory_cost.json",
            )
        },
    )
    print(
        "inventory",
        Counter(r["status"] for r in result),
        Counter(r["split"] for r in result),
        flush=True,
    )
    return result


def frozen(run):
    from .core import rows

    for name, expected in read(run / "freeze.json").items():
        if digest(run / name) != expected:
            raise ValueError("frozen input changed " + name)
    return list(rows(run / "inventory.jsonl"))


def load_source(root, meta):
    path = root / ("data/bvh/100_percent_scale" if meta["source"] == "hold" else "") / meta["file"]
    m = load_bvh(path, source=meta["source"], actor=meta["actor"], parent_take=meta["parent_take"])
    if m.sha256 != meta["sha256"]:
        raise ValueError("source changed since inventory")
    return m


def load_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data}
