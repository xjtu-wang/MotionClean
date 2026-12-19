"""Pair virtual hidden deletions across identical edge locations, clocks and channel noise.

All hit counts are diagnostics for the isolated temporal vote. Repeated positions,
seeds and frame rates from a take remain one cluster. Nothing is fed into the scan.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .benchmark_a import desc
from .build_views import Windows
from .compare import strata
from .core import digest, interval, lines, stable_seed, write
from .counterfactual import from_raw
from .inventory import environment, frozen, load_source, parallel
from .kinematics import norm
from .quality_scan import rotation_increment
from .tempo import pose_channels, survey

ARMS = ("vote", "strict", "scale3", "scale5", "multi", "noise")
SIGMAS = (0.0, 0.025, 0.05, 0.1)
SEEDS = (2026, 2027, 2028)
SKIPS = (1, 3, 6)
SELECTION = 7913


def sample(m, uid, seed=SELECTION):
    if m.raw is None or not m.valid.all() or not m.clock_valid.all():
        raise ValueError("need intact source samples with raw channels")
    if not np.allclose(np.diff(m.time), m.dt, rtol=1e-4, atol=0):
        raise ValueError("nominal-rate diagnostic cannot consume irregular timestamps")
    n = min(len(m.time), round(4.0 / m.dt))
    if n * m.dt < 1.3:
        raise ValueError("too short for matched observations")
    rng = np.random.default_rng(stable_seed(uid, seed))
    lo = int(rng.integers(0, len(m.time) - n + 1))
    return m.select(slice(lo, lo + n))


def rotation_columns(m):
    cols = []
    cursor = 0
    human = set(m.human)
    for i, node in enumerate(m.nodes):
        for name in node.channels:
            if i in human and "Estimated" not in node.name and name.endswith("rotation"):
                cols.append(cursor)
            cursor += 1
    if cursor != m.raw.shape[1] or not cols:
        raise ValueError("unexpected Euler channel layout")
    return cols


def noisy(m, cols, sigma, uid, seed):
    if sigma == 0:
        return m
    rng = np.random.default_rng(stable_seed(uid, seed))
    x = m.raw.copy()
    x[:, cols] += rng.normal(0, sigma, (len(x), len(cols)))
    return from_raw(m, x)


def _noise(d2):
    return (np.rad2deg(np.quantile(norm(d2), 0.25, axis=-1)) / np.sqrt(6.0)).astype(np.float32)


def use_scale3(q, j, skip):
    """Recompute the deployed 13-sample noise estimate on each *shortened* observation."""
    dq = rotation_increment(q)
    original = _noise(np.diff(dq, axis=0))
    # The two accelerations adjacent to each virtual edge change. All other
    # differences are taken from the surviving samples at their native times.
    a = original[j[:, None] + np.arange(-7, -2)]
    b = original[j[:, None] + skip + np.arange(0, 6)]
    jump = rotation_increment(np.stack((q[j - 1], q[j + skip])))[0]
    left = _noise(jump - dq[j - 2])
    right = _noise(dq[j + skip] - jump)
    estimates = np.column_stack((a, left, right, b))
    return np.median(estimates, axis=1) >= 0.015


def votes(rel, q, j, skip):
    if not len(j) or j.min() < 7 or j.max() >= len(q) - skip - 7:
        raise ValueError("insufficient common reference")
    hit = {}
    for w, name in ((1, "vote"), (3, "scale3"), (5, "scale5")):
        r = survey(rel, q, window=w, skip=skip)
        idx = j - (w + 1)
        if not np.array_equal(r["j"][idx], j):
            raise ValueError("changed reference phase")
        hit[name] = r["simple"][idx]
        if w == 1:
            hit["strict"] = r["strict"][idx]
    hit["multi"] = hit["vote"] | hit["scale3"]
    hit["noise"] = np.where(use_scale3(q, j, skip), hit["scale3"], hit["vote"])
    return hit


def lost_centers(n, dt, cuts):
    w = Windows.from_seconds(dt)
    margin = w.history + w.future + 2 * w.derivative
    edges = np.r_[0, cuts, n]
    if (np.diff(edges) <= 0).any():
        raise ValueError("unordered or invalid cut location")
    return max(0, n - margin) - int(np.maximum(0, np.diff(edges) - margin).sum())


def evaluate(rel, q, dt, positions, skips, *, study, rate, sigma, seed):
    ref = votes(rel, q, positions, 0)
    lost = {key: lost_centers(len(rel), dt, positions[ref[key]]) for key in ARMS}
    for count in skips:
        actual = votes(rel, q, positions, count)
        for key in ARMS:
            yield dict(
                study=study,
                rate=rate,
                dt=dt,
                sigma=sigma,
                seed=seed,
                skip=count,
                gap_s=dt * count,
                arm=key,
                n=len(positions),
                hit=actual[key].sum(),
                prior=ref[key].sum(),
                added=(actual[key] & ~ref[key]).sum(),
                prior_lost_center_s=dt * lost[key],
            )


def probe(m, uid, sigmas=SIGMAS, seeds=SEEDS):
    # All widths, skip lengths and seeds share these exact pre-gap frames.
    columns = rotation_columns(m)
    j = np.arange(7, len(m.time) - max(SKIPS) - 7)
    rate = round(1 / m.dt)
    for sigma in sigmas:
        for seed in seeds if sigma else seeds[:1]:
            rel, q = pose_channels(noisy(m, columns, sigma, uid, seed))
            yield from evaluate(rel, q, m.dt, j, SKIPS, study="noise", rate=rate, sigma=sigma, seed=seed)
    # Decimate without interpolation. Lose the same elapsed time, with the
    # same last observed source sample before the missing interval.
    if rate in (30, 60, 120):
        rel, q = pose_channels(m)
        largest = rate // 30
        last = (np.arange(7, len(q[::largest]) - 1 - 7) - 1) * largest
        for stride in (1, 2, 4):
            if stride <= largest:
                yield from evaluate(
                    rel[::stride],
                    q[::stride],
                    m.dt * stride,
                    last // stride + 1,
                    (largest // stride,),
                    study="decimation",
                    rate=rate // stride,
                    sigma=0.0,
                    seed=seeds[0],
                )


def _job(inputs):
    meta, root, out = inputs
    if meta["split"] not in ("development", "calibration"):
        raise ValueError("blind take")
    record = desc(meta)
    if meta["status"] != "ready":
        return dict(**record, status="missing_data")
    try:
        clip = sample(load_source(root, meta), meta["id"])
        results = list(probe(clip, meta["id"]))
    except ValueError as e:
        return dict(**record, status="failed", reason=str(e))
    lines(out / "takes" / (meta["id"] + ".jsonl"), results)
    return dict(
        **record,
        status="passed",
        columns=len(rotation_columns(clip)),
        interval=interval(clip.frames, 0, len(clip.frames)),
        seconds=len(clip.frames) * clip.dt,
        estimates=results,
    )


def _group_values(item):
    d = defaultdict(list)
    for r in item["estimates"]:
        k = (r["study"], r["rate"], r["sigma"], r["skip"], r["arm"])
        d[k].append((r["n"], r["hit"], r["prior"], r["added"], r["prior_lost_center_s"], r["gap_s"]))
    return {k: np.asarray(vals, dtype=float) for k, vals in d.items()}


def aggregate(records, n_boot=2000):
    """Use equal weight per take for inference, also provide pooled position counts."""
    if len({r["parent_take"] for r in records}) != len(records):
        raise ValueError("resampling expects one observation per parent")
    data = [{**r, "estimates": _group_values(r)} for r in records if r["status"] == "passed"]
    for g, block in strata(data, fields=("rate", "family", "difficulty")):
        by_key = defaultdict(list)
        for r in block:
            for key, mat in r["estimates"].items():
                base = r["estimates"][key[:-1] + ("vote",)]
                if not np.array_equal(base[:, 0], mat[:, 0]):
                    raise ValueError("unpaired sites")
                d = (mat[:, 3] - base[:, 3]) / mat[:, 0]
                by_key[key].append(
                    [
                        *mat[:, :4].sum(0),
                        np.mean(mat[:, 3] / mat[:, 0]),
                        d.mean(),
                        mat[:, 4].mean(),
                        mat[0, 5],
                        len(mat),
                    ]
                )
        boot = {}
        for key, items in sorted(by_key.items()):
            experiment, rate, sigma, count, method = key
            mat = np.asarray(items)
            n = len(items)
            lo = hi = None
            if n > 1:
                if n not in boot:
                    boot[n] = (
                        np.random.default_rng(g["seed"]).multinomial(n, np.full(n, 1 / n), size=n_boot)
                        / n
                    )
                lo, hi = np.quantile(boot[n] @ mat[:, 5], [0.025, 0.975])
            total, hit, prior, added = mat[:, :4].sum(0).astype(np.int64)
            yield dict(
                **g,
                study=experiment,
                observed_hz=rate,
                sigma_deg=sigma,
                skip=count,
                gap_min_s=mat[:, 7].min(),
                gap_max_s=mat[:, 7].max(),
                arm=method,
                takes=n,
                draws=mat[:, 8].sum(),
                sites=total,
                hit=hit,
                prior=prior,
                added=added,
                added_per_site=added / total,
                added_per_take=mat[:, 4].mean(),
                delta_vs_vote=mat[:, 5].mean(),
                ci_low=lo,
                ci_high=hi,
                uncut_proxy_lost_center_s=mat[:, 6].sum(),
            )


def experiment(run, root, out, workers=1):
    t = perf_counter()
    data = [r for r in frozen(run) if r["split"] in ("development", "calibration")]
    out.mkdir(parents=True, exist_ok=False)
    (out / "takes").mkdir()
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            source_freeze=digest(run / "freeze.json"),
            selection_seed=SELECTION,
            workers=workers,
            upstream="HOLD or synthetic",
            scope="isolated vote on every common edge within one random 4-second clip per nonblind parent",
            noise_deg=SIGMAS,
            seeds=SEEDS,
            noise="independent human Euler axes before FK, excluding Estimated nodes",
            skips=SKIPS,
            arms=ARMS,
            rate_control="fixed elapsed gap at same pre-gap frames, direct decimation",
            prior="same edge on matched noisy take without omission",
            uncut_proxy="center loss from isolated temporal vote on common edges of matched uncut controls",
            cluster="paired 95% percentile bootstrap of take means, 2000 redraws, repeated locations correlated",
            authority="diagnostic_only",
        ),
    )
    records = list(parallel(_job, [(r, root, out) for r in data], workers))
    lines(out / "strata.jsonl", aggregate(records))
    lines(out / "results.jsonl", ({k: v for k, v in r.items() if k != "estimates"} for r in records))
    counts = Counter(r["status"] for r in records)
    summary = dict(status=counts, takes=len(records), wall_s=perf_counter() - t)
    write(out / "summary.json", summary)
    write(
        out / "checksums.json",
        {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )
    print(summary, flush=True)
    return counts["passed"] == len(records) and len(records) > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "root", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    a = parser.parse_args()
    raise SystemExit(int(not experiment(a.run, a.root, a.out, a.workers)))
