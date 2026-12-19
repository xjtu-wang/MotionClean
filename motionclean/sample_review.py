"""Draw a reproducible development queue and a distinct uniform-time blind sample."""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, interval, lines, ranges, read, stable_seed, write
from .inventory import environment, frozen, load_arrays, load_source, parallel
from .pipeline import verify_snapshot
from .render import render_case

QUOTA = {"severe": 30, "near": 25, "disagreement": 20, "random_pass": 15, "rare": 10}


def _case(meta, frame, a, b, peak, group, prob, seed, seq=0):
    start, end = interval(frame, a, b)
    token = stable_seed((meta["sha256"], start, end, peak, seq), seed)
    return dict(
        case_id=f"C{token:012X}"[:10],
        id=meta["id"],
        source=meta["source"],
        family=meta["family"],
        split=meta["split"],
        sha256=meta["sha256"],
        start=start,
        end=end,
        peak=int(frame[peak]),
        dt=meta["dt"],
        sampling_group=group,
        inclusion_probability=prob,
        seed=seed,
    )


def _candidates(meta, scan, rare, seed):
    uid = meta["id"]
    sf = load_arrays(scan / "cache" / (uid + ".b.npz"))
    af = load_arrays(scan.parents[1] / "cache" / (uid + ".a.npz"))
    frames = sf["frame"]
    dt = meta["dt"]
    # Disjoint cells are the primary sampling units. Context may extend into the neighboring cell.
    cells = []
    for r, s in ranges(sf["valid"], frames, sf["time"], dt):
        width = round(6 / dt)
        if s - r < 5:
            continue
        n = max(1, round((s - r) / width))
        edges = np.linspace(r, s, n + 1, dtype=int)
        for a, b in zip(edges, edges[1:]):
            if b - a < 5:
                continue
            left = max(a, r + 2)
            right = min(b, s - 2)
            ix = np.arange(left, right)
            if not len(ix):
                continue
            dynamic = sf["dynamic"][ix]
            q = sf["quality"][ix]
            d_high = np.nan_to_num(dynamic) > 0.3
            static = sf["static_margin"][ix]
            active = sf["interaction_bits"][ix] != 0
            near = (
                (np.abs(dynamic - 0.14) < 0.028)
                | (np.abs(static) < 0.012)
                | (np.abs(af["residual"][ix] - 0.064) < 0.015)
                | (np.abs(np.nan_to_num(sf["semantics"][ix]).max(1) - 0.4) < 0.04)
            )
            conflict = (
                sf["conflict"][ix]
                | ((static > 0.1) & (sf["support"][ix] == 2))
                | ((static < -0.04) & sf["edge"][ix])
                | active
            )
            if np.any(q == 2) or d_high.sum() >= 2:
                group = "severe"
                peak = ix[np.argmax((q == 2) * 1000 + np.nan_to_num(dynamic))]
            elif rare and (active.any() or (sf["terrain"][ix] >= 2).any() or (q == 1).any()):
                group = "rare"
                peak = ix[
                    np.argmax(
                        active * 2 + (q == 1) + sf["edge"][ix] + np.nan_to_num(af["body_step"][ix])
                    )
                ]
            elif conflict.any():
                group = "disagreement"
                rank = sf["conflict"][ix] * 4 + active * 2 + np.nan_to_num(static)
                peak = ix[np.argmax(np.where(conflict, rank, -np.inf))]
            elif near.any() or (q == 1).any():
                group = "near"
                pool = ix[near | (q == 1)]
                peak = pool[len(pool) // 2]
            elif rare:
                group = "rare"
                peak = ix[np.argmax(np.nan_to_num(af["body_step"][ix]))]
            else:
                group = "random_pass"
                peak = ix[stable_seed((uid, int(a)), seed) % len(ix)]
            w = min(s - r, round((8.0 if group in ("severe", "rare", "disagreement") else 5.0) / dt))
            lo = max(r, min(int(peak) - w // 2, s - w))
            cell = _case(meta, frames, lo, lo + w, peak, group, None, seed)
            cell["sampling_interval"] = interval(frames, a, b)
            cell["quality_alert"] = bool(q.any())
            cell["flat_excluded_at_peak"] = bool(
                sf["support"][peak] != 2 or sf["interaction_bits"][peak] != 0 or sf["quality"][peak] != 0
            )
            cell["rare"] = rare
            cells.append(cell)
    return cells


def stratify(cells, quota, seed):
    rng = np.random.default_rng(seed)
    pools = defaultdict(list)
    for row in cells:
        pools[row["sampling_group"]].append(row)
    counts = {k: len(pools[k]) for k in quota}
    draws = {k: min(quota[k], counts[k]) for k in quota}
    shortage = sum(quota.values()) - sum(draws.values())
    # Predetermine redistributed counts before the uniform within-stratum draws.
    for _ in range(shortage):
        if all(draws[k] == counts[k] for k in quota):
            break
        k = max(quota, key=lambda name: counts[name] - draws[name])
        draws[k] += 1
    chosen = []
    for k in quota:
        if not counts[k]:
            continue
        for i in rng.choice(counts[k], draws[k], replace=False):
            chosen.append(dict(pools[k][int(i)], inclusion_probability=draws[k] / counts[k]))
    if len({r["case_id"] for r in chosen}) != len(chosen):
        raise ValueError("duplicate sample")
    return chosen, dict(available=counts, requested=quota, drawn=draws, redistributed=shortage)


def uniform_time(metas, n, seed):
    """Independent draws with replacement over source time, before consulting predictions."""
    if not metas or not n:
        return []
    rng = np.random.default_rng(seed)
    total = sum(m["duration_s"] for m in metas)
    cumulative = np.cumsum([m["duration_s"] for m in metas])
    out = []
    for seq, t in enumerate(rng.random(n) * total):
        k = int(np.searchsorted(cumulative, t, side="right"))
        m = metas[k]
        peak = int((t - (cumulative[k - 1] if k else 0.0)) / m["dt"])
        frames = np.arange(*m["frame_range"])
        w = min(len(frames), round(6 / m["dt"]))
        a = int(np.clip(peak - w // 2, 0, len(frames) - w))
        c = _case(m, frames, a, a + w, peak, "uniform_time", 1 - (1 - m["dt"] / total) ** n, seed, seq)
        c["draw_probability"] = m["dt"] / total
        c["denominator_s"] = total
        out.append(c)
    return out


def _render_group(job):
    meta, cases, root, folder = job
    start = perf_counter()
    try:
        m = load_source(root, meta)
    except (OSError, ValueError, RuntimeError) as exc:
        return [
            dict(case_id=c["case_id"], render_status="render_error", error=type(exc).__name__)
            for c in cases
        ]
    out = []
    for c in cases:
        try:
            row = render_case(m, c, folder / c["case_id"])
        except (OSError, ValueError, RuntimeError, IndexError, subprocess.SubprocessError) as exc:
            row = dict(case_id=c["case_id"], render_status="render_error", error=type(exc).__name__)
        row["elapsed_s"] = perf_counter() - start
        start = perf_counter()
        out.append(row)
    return out


def batch_render(selected, metas, root, out, workers):
    out.mkdir(parents=True, exist_ok=False)
    lookup = {m["id"]: m for m in metas}
    by_id = defaultdict(list)
    for c in selected:
        by_id[c["id"]].append(c)
    results = {}
    tasks = [(lookup[key], cases, root, out) for key, cases in by_id.items()]
    for i, group in enumerate(parallel(_render_group, tasks, workers)):
        for row in group:
            results[row["case_id"]] = row
        if i % 10 == 0:
            print(out.name, len(results), len(selected), flush=True)
    return [results[c["case_id"]] for c in selected]


def prepare(run, tag, root, out, workers=1, blind_n=24, limit=100):
    scan = run / "scans" / tag
    verify_snapshot(scan)
    metas = frozen(run)
    seed = read(run / "protocol.json")["seed"]
    out.mkdir(parents=True, exist_ok=False)
    private = out / "evaluation_only"
    private.mkdir(mode=0o700)
    allowed = [
        m
        for m in metas
        if m["status"] == "ready"
        and m["split"] == "development"
        and read(scan / "records" / (m["id"] + ".json"))["status"] == "passed"
    ]
    denom = Counter(m["family"] for m in allowed)
    candidates = [c for m in allowed for c in _candidates(m, scan, denom[m["family"]] <= 5, seed)]
    quota = QUOTA.copy()
    if limit != 100:
        quota = {k: int(v * limit / 100) for k, v in QUOTA.items()}
        quota["random_pass"] += limit - sum(quota.values())
    selected, summary = stratify(candidates, quota, seed)
    if not selected:
        raise ValueError("no eligible original footage")
    blind = uniform_time(
        [m for m in metas if m["split"] == "test" and m["status"] == "ready"], blind_n, seed + 1
    )
    lines(private / "development_key.jsonl", selected)
    lines(private / "test_key.jsonl", blind)
    write(
        private / "protocol.json",
        dict(
            **environment(),
            snapshot=digest(scan / "checksums.json"),
            dev_method="disjoint cells, no replacement, context may overlap",
            summary=summary,
            original_denominators=denom,
            blind_n=len(blind),
            blind_method="independent uniform-time draws with replacement",
            total_originals=len(metas),
            source=read(run / "protocol.json")["source"],
            seed=seed,
        ),
    )
    status = {}
    for name, batch in (("development", selected), ("blind", blind)):
        folder = out / name
        # Blind directory contains only random IDs, media and public frame maps.
        ordered = sorted(batch, key=lambda r: r["case_id"])
        media = batch_render(ordered, metas, root, folder, workers)
        lines(folder / "index.jsonl", ({k: v for k, v in r.items() if k != "elapsed_s"} for r in media))
        lines(
            private / (name + "_timing.jsonl"),
            ({k: r[k] for k in ("case_id", "render_status", "elapsed_s") if k in r} for r in media),
        )
        status[name] = dict(
            counts=Counter(r["render_status"] for r in media),
            seconds=sum(r.get("elapsed_s", 0) for r in media),
        )
    write(private / "render_status.json", status)
    print(status)
    return status


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("tag")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    p.add_argument("--blind-n", type=int, default=24)
    p.add_argument("--limit", type=int, default=100)
    a = p.parse_args()
    prepare(a.run, a.tag, a.root, a.out, a.workers, a.blind_n, a.limit)
