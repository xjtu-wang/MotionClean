"""Draw a reproducible development queue and a distinct uniform-time blind sample."""

from __future__ import annotations

import argparse
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .build_views import flat_mask
from .core import digest, interval, lines, ranges, read, stable_seed, write
from .inventory import environment, frozen, load_arrays, load_source, parallel
from .pipeline import verify_snapshot
from .render import render_case, renderer_environment

QUOTA = {"severe": 30, "near": 25, "disagreement": 20, "random_pass": 15, "rare": 10}
CONTRASTS = (
    "walking",
    "moving_with_object",
    "squat_style",
    "potential_seat",
    "high_swing",
    "level_transition",
)


def contrast_masks(meta, f, a, flat):
    """Development probes only. A matching shape or motion is not a verified load or support."""
    if meta["source"] != "hold":
        return {}
    moving = np.nan_to_num(a["jump"]) / meta["dt"] > 0.23
    hip = a["hip"][:, 2] - f["plane"]
    side_height = []
    for side in ("Left", "Right"):
        feet = (f["kinds"] == "foot") & (f["sides"] == side)
        if not feet.any():
            return {}
        side_height.append(f["sites"][:, feet, 2].min(1) - f["plane"])
    low, high = np.minimum(*side_height), np.maximum(*side_height)
    ready = (f["quality"] == 0) & f["valid"]
    empty = len(meta["props"]) == 0
    carrying = (f["interaction_bits"] & (1 << 1)) != 0
    seat = (f["interaction_bits"] & (1 << 4)) != 0
    chair = any("chair" in name.lower() for name in meta["props"])
    return {
        "walking": flat & moving & empty & (meta["family"] == "walk"),
        "moving_with_object": ready & moving & carrying,
        "squat_style": ready & (meta["family"] == "squat") & (hip < 0.80) & (hip > 0.15) & empty,
        "potential_seat": ready & ((chair & (hip < 0.85)) | seat),
        "high_swing": ready & empty & (f["terrain"] == 1) & (low < 0.045) & (high > 0.24),
        "level_transition": ready & f["edge"] & (f["terrain"] == 2),
    }


def add_contrasts(chosen, cells, report, seed):
    """Reuse existing context where possible. Fill only missing sides from unused source cells."""
    group = "contrast"
    used = {(c["id"], tuple(c["sampling_interval"])): c for c in chosen}
    start = len(chosen)
    summary = {}
    for key in CONTRASTS:
        pool = [c["contrasts"][key] for c in cells if key in c.get("contrasts", {})]
        present = []
        unused = []
        for candidate in pool:
            prior = used.get((candidate["id"], tuple(candidate["sampling_interval"])))
            if prior is None:
                unused.append(candidate)
            elif prior["start"] <= candidate["peak"] < prior["end"]:
                present.append((prior, candidate["peak"]))
        if present:
            case, frame = min(present, key=lambda t: abs(t[0]["peak"] - t[1]))
            method = "existing_context"
        elif unused:
            num = stable_seed(("contrast", key), seed) % len(unused)
            case = dict(unused[num], selection_stage="contrast", inclusion_probability=1 / len(unused))
            frame = case["peak"]
            chosen.append(case)
            used[case["id"], tuple(case["sampling_interval"])] = case
            method = "supplement"
        else:
            summary[key] = dict(status="missing_data", eligible_cells=len(pool))
            continue
        case.setdefault("contrast_probes", {})[key] = frame
        summary[key] = dict(
            status="ready",
            eligible_cells=len(pool),
            remaining=len(unused),
            selection=method,
            case_id=case["case_id"],
            frame=frame,
            confirmed=False,
        )
    report["contrasts"] = summary
    for k in ("drawn", "requested", "available"):
        report[k][group] = (
            len(chosen) - start if k != "available" else sum(bool(c.get("contrasts")) for c in cells)
        )
    if len({r["case_id"] for r in chosen}) != len(chosen):
        raise ValueError("contrast sample collision")
    return chosen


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
    flat = (sf["quality"] == 0) & flat_mask(sf)
    probes = contrast_masks(meta, sf, af, flat)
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
            if "asset_review" in sf:
                active |= sf["asset_review"][ix] | sf["policy_review"][ix]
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
                group = "reserve"
                peak = ix[stable_seed((uid, int(a)), seed) % len(ix)]
            w = min(s - r, round((8.0 if group in ("severe", "rare", "disagreement") else 5.0) / dt))
            lo = max(r, min(int(peak) - w // 2, s - w))
            cell = _case(meta, frames, lo, lo + w, peak, group, None, seed)
            cell["sampling_interval"] = interval(frames, a, b)
            cell["quality_alert"] = bool(q.any())
            cell["flat_excluded_at_peak"] = not bool(flat[peak])
            cell["rare"] = rare
            # Before ranking any alarms, choose one unweighted reference time per disjoint cell.
            # Controls are selected first. Their entire cells are removed from the challenge pools.
            center = ix[stable_seed(("reference", uid, int(a)), seed) % len(ix)]
            w = min(s - r, round(5.0 / dt))
            lo = max(r, min(int(center) - w // 2, s - w))
            quiet = not sf["quality"][min(a, lo) : max(b, lo + w)].any()
            group = "random_pass" if quiet else "risk_only"
            control = _case(
                meta,
                frames,
                lo,
                lo + w,
                center,
                group if flat[center] else "random_excluded",
                None,
                seed,
            )
            control.update(
                sampling_interval=cell["sampling_interval"],
                rare=rare,
                quality_alert=bool(sf["quality"][center]),
                flat_excluded_at_peak=not bool(flat[center]),
                center_probability=1 / len(ix),
            )
            cell["reference"] = control
            cell["contrasts"] = {}
            for name, signal in probes.items():
                points = ix[signal[ix]]
                if not len(points):
                    continue
                point = int(points[len(points) // 2])
                size = min(s - r, round(8.0 / dt))
                start = max(r, min(point - size // 2, s - size))
                row = _case(meta, frames, start, start + size, point, "contrast", None, seed)
                row.update(
                    sampling_interval=cell["sampling_interval"],
                    rare=rare,
                    quality_alert=bool(q.any()),
                    flat_excluded_at_peak=not bool(flat[point]),
                )
                cell["contrasts"][name] = row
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


def draw_queue(cells, limit, seed, extra_excluded=5):
    """Stage-conditional probabilities. Never pool challenge examples as population estimates."""
    if limit <= 0 or extra_excluded < 0:
        raise ValueError("invalid review size")
    quota = {k: int(v * limit / 100) for k, v in QUOTA.items()}
    quota["random_pass"] += limit - sum(quota.values())
    desired = {
        "random_pass": quota.pop("random_pass"),
        "random_excluded": min(extra_excluded, max(0, len(cells) - limit)),
    }
    rng = np.random.default_rng(seed + 2)
    reserved, controls = set(), []
    available, drawn = {}, {}
    for group, n in desired.items():
        pool = [i for i, c in enumerate(cells) if c["reference"]["sampling_group"] == group]
        available[group] = len(pool)
        drawn[group] = min(len(pool), n)
        for i in rng.choice(pool, size=drawn[group], replace=False):
            reserved.add(int(i))
            controls.append(
                dict(
                    cells[i]["reference"],
                    inclusion_probability=drawn[group] / len(pool),
                    selection_stage="reference",
                )
            )
    pool = [
        {k: v for k, v in c.items() if k not in ("reference", "contrasts")}
        for i, c in enumerate(cells)
        if i not in reserved
    ]
    # Shuffle redistributions across the remaining eligible cells, with no repeated cell.
    quota["reserve"] = 0
    missing = sum(desired.values()) - sum(drawn.values())
    original = quota.copy()
    if missing:
        quota["reserve"] = missing
    ranked, report = stratify(pool, quota, seed)
    report["redistributed"] = sum(max(0, report["drawn"][k] - original[k]) for k in original)
    report["requested"] = dict(original, **desired)
    report["available"].update(available)
    report["drawn"].update(drawn)
    report["unfilled"] = sum(report["requested"].values()) - sum(report["drawn"].values())
    report.update(
        total_cells=len(cells),
        extra_excluded=desired["random_excluded"],
        probability_basis="conditional on the seeded reference time and the phase pool, cells without replacement",
    )
    selected = controls + [dict(row, selection_stage="risk") for row in ranked]
    if len({(r["id"], tuple(r["sampling_interval"])) for r in selected}) != len(selected):
        raise ValueError("a source cell occurred twice")
    if len({r["case_id"] for r in selected}) != len(selected):
        raise ValueError("anonymous ID collision")
    return selected, report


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


def prepare(run, tag, root, out, workers=1, blind_n=24, limit=100, extra_excluded=5):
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
    selected, summary = draw_queue(candidates, limit, seed, extra_excluded)
    if read(run / "protocol.json")["source"] == "hold" and limit >= 100:
        add_contrasts(selected, candidates, summary, seed)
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
            renderer=renderer_environment(),
            keys={g: digest(private / (g + "_key.jsonl")) for g in ("development", "test")},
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
            index_sha256=digest(folder / "index.jsonl"),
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
    p.add_argument("--extra-excluded", type=int, default=5)
    a = p.parse_args()
    prepare(a.run, a.tag, a.root, a.out, a.workers, a.blind_n, a.limit, a.extra_excluded)
