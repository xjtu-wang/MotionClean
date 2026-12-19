"""Run the paired A matrix on every non-blind original and fresh single-fault copies."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .compare import event_score, events_cost
from .core import digest, lines, read, stable_seed, write
from .evaluate import FAULTS, HIDDEN, inject
from .inventory import environment, frozen, load_source, parallel
from .kinematics import landmark_ids, norm
from .quality_scan import MODES, features, quality_scan
from .rawclean import FUSION, MODULES, V1, VOTE_POLICIES, fuse_events, inspect_raw, raw_events

PRIMARY = MODES + ("rawclean", "raw_adaptive", "fusion")
METHODS = (
    PRIMARY
    + tuple("raw-no-" + k for k in MODULES)
    + tuple("fusion-no-" + k for k in FUSION)
    + tuple("fusion-" + p for p in VOTE_POLICIES if p != "vote")
    + (
        "raw-no-pace-repeat",
        "raw-no-surface",
        "raw-proximity-review",
        "fusion-v1",
        "fusion-drift",
        "A1-pre-restart",
        "fusion-exact",
        "fusion-rotation",
        "fusion-root",
    )
)
CHALLENGES = (
    FAULTS
    + HIDDEN
    + (
        "pulse15",
        "pulse30",
        "pulse60",
        "jitter",
        "twist",
        "rounded1",
        "rounded3",
        "rounded6",
        "noisy1",
        "noisy3",
        "noisy6",
    )
)
PAIR_SEED = 20261219


def observations(m, calibration):
    """Return independent event lists; raw branches share observations only within one copy."""
    t = perf_counter()
    f = features(m)
    cost = dict(features=perf_counter() - t)
    arms = {}
    for method in MODES:
        t = perf_counter()
        arms[method] = quality_scan(f, method, calibration=calibration)["events"]
        cost[method] = perf_counter() - t
    t = perf_counter()
    raw = inspect_raw(m, f, calibration)
    cost["raw_observations"] = perf_counter() - t
    t = perf_counter()
    arms["rawclean"] = raw_events(raw)
    cost["rawclean"] = perf_counter() - t
    t = perf_counter()
    arms["raw_adaptive"] = raw_events(raw, adaptive=True)
    cost["raw_adaptive"] = perf_counter() - t
    base = dict(events=arms["A1"])
    t = perf_counter()
    arms["fusion"] = fuse_events(raw, base)
    cost["fusion"] = perf_counter() - t
    t = perf_counter()
    for name in MODULES:
        arms["raw-no-" + name] = raw_events(raw, set(MODULES) - {name})
    for name in FUSION:
        arms["fusion-no-" + name] = fuse_events(raw, base, set(FUSION) - {name})
    for policy in VOTE_POLICIES:
        if policy != "vote":
            arms["fusion-" + policy] = fuse_events(raw, base, policy=policy)
    arms["raw-no-pace-repeat"] = raw_events(raw, set(MODULES) - {"pace", "repeat"})
    arms["raw-no-surface"] = raw_events(raw, MODULES[:-4])
    # A sensitivity analysis of the old segment-only review burden. No claim of penetration.
    arms["raw-proximity-review"] = [
        dict(e, action="review", status="uncertain") if e["module"] == "proximity" else e
        for e in arms["rawclean"]
    ]
    early_base = quality_scan(f, "A1", confirm_restart=False)
    arms["fusion-v1"] = fuse_events(raw, early_base, V1, policy="multi")
    arms["fusion-drift"] = fuse_events(raw, base, (*FUSION, "drift"))
    arms["A1-pre-restart"] = early_base["events"]
    arms["fusion-exact"] = fuse_events(raw, base, tolerance=1e-8, interpolation="rotation")
    arms["fusion-rotation"] = fuse_events(raw, base, interpolation="rotation")
    arms["fusion-root"] = fuse_events(raw, base, interpolation="root")
    cost["ablation_replay"] = perf_counter() - t
    assert tuple(arms) == METHODS
    return arms, dict(
        group=str(f["group"]),
        factors=raw["factors"],
        scale=raw["scale"],
        sole_sites=raw["estimated"],
        cost_s=cost,
    )


def round_trip(m, j, b, decimals=5, *, noise_deg=0.0, seed=0):
    """Encode only the interpolated samples in the original BVH channel order and redo FK.

    The original samples are bitwise preserved. The caller retains the key and
    rounding diagnostics, the detector receives only the reloaded observations.
    """
    from .ingest import basis, forward

    clip = m.select(slice(j, b))
    values = []
    rng = np.random.default_rng(seed)
    for i, node in enumerate(m.nodes):
        if not node.channels:
            continue
        p = node.parent
        axes = [name[0] for name in node.channels if name.endswith("rotation")]
        positions = [name[0] for name in node.channels if name.endswith("position")]
        if positions:
            if not all(c.endswith("position") for c in node.channels[: len(positions)]):
                raise ValueError("mixed translation order not supported by re-encoder")
            v = clip.xyz[:, i]
            if p >= 0:
                v = np.einsum("nji,nj->ni", clip.world[:, p], v - clip.xyz[:, p])
            else:
                v = v @ basis(m.up)
            v = v / m.scale - np.asarray(node.offset)
            values.extend(v[:, "XYZ".index(axis)] for axis in positions)
        if axes:
            if len(axes) != 3:
                raise ValueError("requires three rotation channels")
            angles = Rotation.from_quat(clip.local[:, i]).as_euler("".join(axes), degrees=True)
            if noise_deg and i in m.human and "Estimated" not in node.name:
                angles = angles + rng.normal(0, noise_deg, angles.shape)
            values.extend(angles.T)
    channel_values = np.stack(values, axis=1)
    if decimals is not None:
        channel_values = channel_values.round(decimals)
    xyz, local, world, valid = forward(m.nodes, channel_values, m.scale, m.up)
    out = replace(m.select(slice(None)), raw=None)
    out.xyz[j:b] = xyz
    out.local[j:b] = local
    out.world[j:b] = world
    out.valid[j:b] = valid
    return out, float(norm(clip.xyz - xyz).max())


def _challenge(m, kind, seed, j):
    if kind.startswith(("rounded", "noisy")):
        filled, key = inject(m, "fill" + kind[-1], seed, j)
        noise = 1e-4 if kind.startswith("noisy") else 0.0
        x, err = round_trip(filled, j, j + key["samples"], noise_deg=noise, seed=seed)
        return x, dict(key, decimals=5, noise_deg=noise, round_trip_max_m=err)
    if kind.startswith("pulse") and kind != "pulse":
        return inject(m, "pulse", seed, j, int(kind[5:]) / 270.0)
    if kind not in ("jitter", "twist"):
        return inject(m, kind, seed, j)
    # A single 300 ms high-frequency perturbation on an independent input.
    out = replace(m.select(slice(None)), raw=None)
    stop = j + round(0.3 / m.dt)
    sl = slice(j, stop)
    d = (-1.0) ** np.arange(stop - j)
    if kind == "jitter":
        part, unit, amplitude = "all", "m", 0.008
        out.xyz[sl, m.human, 0] += d[:, None] * amplitude
    else:
        ids = landmark_ids(m)
        s, e, w = ids[11:14]
        if m.nodes[e].parent != s or m.nodes[w].parent != e:
            raise ValueError("requires contiguous arm")
        part, unit, amplitude = m.names[s], "rad", 0.15
        # Rotate the upper arm as a unit about the shoulder-to-wrist line.
        # Restore the hand and all descendants, compensating locally at the wrist.
        axis = m.xyz[sl, w] - m.xyz[sl, s]
        if (norm(axis) < 1e-4).any():
            raise ValueError("degenerate shoulder-to-wrist line")
        rot = Rotation.from_rotvec(amplitude * d[:, None] * axis / norm(axis)[:, None]).as_matrix()
        branch = sorted(set(m.subtree(s)) - set(m.subtree(w)))
        base = m.xyz[sl, s, None]
        out.xyz[sl, branch] = base + (m.xyz[sl, branch] - base) @ rot.transpose(0, 2, 1)
        out.world[sl, branch] = rot[:, None] @ m.world[sl, branch]
        for joint in (s, w):
            parent = m.nodes[joint].parent
            local = out.world[sl, parent].transpose(0, 2, 1) @ out.world[sl, joint]
            out.local[sl, joint] = Rotation.from_matrix(local).as_quat()
    return out, dict(
        kind=kind,
        source=m.source,
        parent_take=m.parent_take,
        sha256=m.sha256,
        seed=seed,
        severity=1.0,
        part=part,
        unit=unit,
        amplitude=amplitude,
        start=int(m.frames[j]),
        end=int(m.frames[stop]),
        peak=int(m.frames[j]),
        affected_end=int(m.frames[stop]),
        samples=stop - j,
        start_s=m.time[j],
        seconds=(stop - j) * m.dt,
        dt=m.dt,
        action="invalidate",
        matching="iou",
    )


def intervention_window(m, uid, seed):
    if not m.valid.all() or not m.clock_valid.all() or len(m.time) * m.dt < 1.3:
        raise ValueError("insufficient contiguous valid samples")
    length = min(len(m.time), round(5.0 / m.dt))
    v = norm(np.diff(m.xyz[:, m.root], axis=0))
    lo = int(np.clip(v.argmax() - length // 2, 0, len(m.time) - length))
    clip = m.select(slice(lo, lo + length))
    if (
        m.source == "synthetic"
        and m.sha256 == "489eb7ac45dcd605f266e955f7b21f8b7c627fafedff12ad7aa02b019e97e1d1"
    ):
        clip.xyz[clip.frames == 145, :, 1] -= 0.27
    # The scanner receives no raw Euler channels in either arm of an injection.
    # No access to original timestamps or identifiers in hidden/fill variants.
    clean = replace(clip, raw=None)
    rng = np.random.default_rng(stable_seed(uid, seed))
    j = int(rng.integers(round(0.30 * length), round(0.55 * length)))
    return clean, j


def desc(meta):
    return dict(
        **{
            k: meta[k]
            for k in ("id", "source", "family", "difficulty", "split", "parent_take", "sha256")
        },
        dt=meta.get("dt"),
        rate=round(1 / meta["dt"]) if "dt" in meta else None,
    )


def run_one(job):
    meta, root, out, cal, seed = job
    uid = meta["id"]
    folder = out / "takes" / uid
    folder.mkdir()
    record = desc(meta)
    if meta["split"] == "test":
        raise ValueError("blind split forbidden")
    if meta["status"] != "ready":
        return dict(**record, status="missing_data", reason=meta.get("reason"))
    t = perf_counter()
    m = load_source(root, meta)
    io_s = perf_counter() - t
    arms, info = observations(m, cal)
    lines(
        folder / "original.jsonl",
        (
            dict(
                method=k,
                **events_cost(m, events),
                modules=Counter(e.get("module", e["reason"]) for e in events),
                events=events,
            )
            for k, events in arms.items()
        ),
    )
    coverage = dict(**record, original=info, ingest_s=io_s, seconds=len(m.frames) * m.dt)
    try:
        clip, j = intervention_window(m, uid, seed)
    except ValueError as exc:
        return dict(**coverage, status="insufficient_labels", reason=str(exc))
    control, ctrl_info = observations(clip, cal)
    coverage.update(clip=[int(clip.frames[0]), int(clip.frames[-1]) + 1], control=ctrl_info)
    keys = []
    metrics = []
    changes = []
    failed = {}
    for fault in ("unchanged", *CHALLENGES):
        if fault == "unchanged":
            sample, key, scan, diag = clip, None, control, ctrl_info
        else:
            try:
                # Drift has a separate earlier start so its observable duration can reach 3 s.
                target = min(j, round(1 / clip.dt)) if fault == "drift" else j
                sample, key = _challenge(clip, fault, stable_seed((uid, fault), seed), target)
            except ValueError as exc:
                failed[fault] = str(exc)
                continue
            scan, diag = observations(sample, cal)
            keys.append(
                dict(
                    **key,
                    fault=fault,
                    observed_n=len(sample.frames),
                    observation_group=diag["group"],
                    start_offset=target,
                )
            )
        for method, events in scan.items():
            row = event_score(sample, key, events, control[method])
            metrics.append(dict(method=method, fault=fault, **row))
            if method in PRIMARY:
                changes.append(dict(method=method, fault=fault, events=events))
    lines(folder / "interventions.jsonl", keys)
    lines(folder / "metrics.jsonl", metrics)
    lines(folder / "predictions.jsonl", changes)
    return dict(
        **coverage,
        status="passed" if not failed else "failed",
        skipped=failed,
        injections=len(keys),
        wall_s=perf_counter() - t,
    )


def benchmark(run, root, out, tag="v3", seed=PAIR_SEED, workers=1):
    started = perf_counter()
    data = [m for m in frozen(run) if m["split"] != "test"]
    base = run / "scans" / tag
    calibration = base / "calibration.json"
    if (
        read(base / "params.json")["source_freeze"] != digest(run / "freeze.json")
        or digest(calibration) != read(base / "checksums.json")["calibration.json"]
    ):
        raise ValueError("stale calibration or mismatched source")
    cal = read(calibration)
    authorized = {m["parent_take"] for m in data if m["split"] == "calibration"}
    if any(set(c["takes"]) - authorized for c in cal.values()):
        raise ValueError("non-calibration take in thresholds")
    out.mkdir(parents=True, exist_ok=False)
    (out / "takes").mkdir()
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            seed=seed,
            methods=METHODS,
            primary=PRIMARY,
            source_freeze=digest(run / "freeze.json"),
            tag=tag,
            calibration=digest(calibration),
            workers=workers,
            scope="development_and_calibration",
            source_n=len(data),
            challenges=CHALLENGES,
            limits="observed clock of each arm",
            matching=dict(peak_s=0.05, iou=0.5),
            windows_s=[0.25, 0.50, 0.12],
            authority="review",
            caveat="untouched originals have no independent quality labels",
        ),
    )
    tasks = [(m, root, out, cal, seed) for m in data]
    reports = []
    for i, r in enumerate(parallel(run_one, tasks, workers), 1):
        reports.append(r)
        if i % 5 == 0 or r["status"] != "passed":
            print(i, len(data), r["status"], r["id"], round(perf_counter() - started, 2), flush=True)
    lines(out / "results.jsonl", reports)
    summary = dict(
        status=Counter(r["status"] for r in reports),
        injections=sum(r.get("injections", 0) for r in reports),
        wall_s=perf_counter() - started,
        methods=len(METHODS),
    )
    write(out / "summary.json", summary)
    write(
        out / "checksums.json",
        {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "root", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--tag", default="v3")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    parser.add_argument("--seed", type=int, default=PAIR_SEED)
    a = parser.parse_args()
    result = benchmark(a.run, a.root, a.out, a.tag, a.seed, a.workers)
    raise SystemExit(int("failed" in result["status"]))
