"""Counterfactual object visibility, paired windows and equal review budgets.

Replay V only. The same human motion, G, D and policy restrictions are fixed.
Tracked interactions are a proxy reference. Absence of tracks cannot establish
an empty environment. None of the interventions below changes a release index.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import maximum_filter1d

from .benchmark_a import desc
from .build_views import flat_mask
from .compare import paired_ci, strata
from .core import digest, interval, lines, ranges, read, stable_seed, write
from .counterfactual import hide_props, overlap_control
from .geometry import prop_geometry, prop_signals, signed_box_distance, velocity
from .inventory import environment, frozen, load_arrays, load_source, parallel
from .kinematics import landmark_ids, norm
from .pipeline import verify_snapshot
from .risk_audit import exposure
from .scene_scan import SceneConfig, _spans, classify
from .training import Windows, center_mask

BUDGETS = (0.0, 0.01, 0.025, 0.05, 0.10, 0.20, 0.50, 1.0)
SEED = 18459


def _centers(f, extra=None):
    keep = f["valid"] & (f["quality"] == 0) & flat_mask(f)
    if extra is not None:
        keep &= ~extra
    return center_mask(f, keep, constant_plane=True)


def far_object(m):
    """Place each rigid prop beyond a 4 m margin from every human joint.

    All reported positions are world-coordinate FK witnesses. The replay uses
    no Euler channels or local prop transforms from the source copy.
    """
    pos = m.xyz.copy()
    world = m.world.copy()
    edge = float(np.nanmax(pos[:, m.human, 0])) + 4
    for i in m.props:
        idx = m.subtree(i)
        valid = np.isfinite(m.xyz[:, idx]).all((1, 2))
        if not valid.any():
            raise ValueError("missing object geometry")
        ref = np.flatnonzero(valid)[0]
        pos[:, idx] = pos[ref, idx]
        world[:, idx] = world[ref, idx]
        pos[:, idx, 0] += edge - np.min(pos[ref, idx, 0])
        edge = float(np.max(pos[:, idx, 0])) + 4
    return replace(m, xyz=pos, world=world, raw=None)


def _replay(m, f, cfg):
    """Reuse only the human branch, recomputing every per-object V input."""
    data = {
        k: np.zeros_like(f[k])
        for k in ("prop_observed", "prop_gap", "prop_deep", "prop_remote", "prop_timing", "paired_reach")
    }
    data["prop_scores"] = np.zeros((len(m.time), len(m.props), f["prop_scores"].shape[2]))
    for a, b in _spans(f):
        sl = slice(a, b)
        diag = {}
        prop_signals(m, sl, f["sites"][sl], f["kinds"], f["plane"][sl], diagnostics=diag)
        for key, arr in data.items():
            arr[sl] = diag[key]
    if not np.array_equal(data["paired_reach"], f["paired_reach"]):
        raise ValueError("human observations changed")
    observed = {**f, **data}
    return {**observed, **classify(observed, cfg, "fusion")}


def _squat(m, f):
    """Exploratory stance proxy with both descent and return, never a label."""
    ids = landmark_ids(m)
    hips = m.xyz[:, ids[[3, 7]]]
    knees = m.xyz[:, ids[[4, 8]]]
    ankles = m.xyz[:, ids[[5, 9]]]
    toes = m.xyz[:, ids[[6, 10]]]
    upper, lower = hips - knees, knees - ankles
    lengths = norm(upper) + norm(lower)
    cosine = np.sum(upper * lower, axis=2) / np.maximum(norm(upper) * norm(lower), 1e-12)
    height = ((hips[:, :, 2] - ankles[:, :, 2]) / np.maximum(lengths, 1e-9)).mean(1)
    bent = (cosine <= np.cos(np.deg2rad(55))).all(1) & (height >= 0.24) & (height <= 0.78)
    near = np.abs(toes[:, 0, 2] - toes[:, 1, 2]) < 0.10
    hold = np.zeros(len(m.time), bool)
    radius = round(3.5 / m.dt)
    for a, b in _spans(f):
        if b - a < 3:
            continue
        slow = np.minimum(
            norm(velocity(ankles[a:b], m.time[a:b])), norm(velocity(toes[a:b], m.time[a:b]))
        )
        for i, k in ranges((slow < 0.4).all(1) & near[a:b] & bent[a:b]):
            i += a
            k += a
            if (k - i) * m.dt < 0.12:
                continue
            floor = max(0.8, np.min(height[i:k]) + 0.18)
            if (height[max(a, i - radius) : i] > floor).any() and (
                height[k : min(b, k + radius)] > floor
            ).any():
                hold[i:k] = True
    return hold


def _pad(f, mask, seconds):
    radius = int(np.ceil(seconds / float(f["dt"]) - 1e-9))
    result = np.zeros_like(mask)
    for a, b in _spans(f):
        result[a:b] = maximum_filter1d(mask[a:b], 2 * radius + 1)
    return result


def near_box(m, f, a, b):
    """Adversarial geometry constructed from the hands. A compatibility witness only.

    Local x joins the hands and has fixed extent, the remaining dimensions
    are 10 by 8 cm. This hypothetical object is not an observed asset.
    """
    palms = f["sites"][a:b, f["kinds"] == "palm"]
    out = np.zeros(b - a, bool)
    if len(palms) < 3 or palms.shape[1] != 2:
        return out
    axis = palms[:, 1] - palms[:, 0]
    length = norm(axis)
    center = palms.mean(1)
    x = axis / np.maximum(length[:, None], 1e-9)
    y = np.cross([0, 0, 1], x)
    if length.min() < 0.03 or norm(y).min() < 1e-6:
        return out
    y /= norm(y)[:, None]
    rotation = np.stack((x, y, np.cross(x, y)), axis=2)
    extent = np.array([np.median(length) / 2, 0.05, 0.04])
    offsets = extent * np.array(list(product((-1.0, 1.0), repeat=3)))
    bottom = center[:, 2] + (offsets @ rotation[:, 2, :, None])[:, :, 0].min(1)
    local = (palms - center[:, None]) @ rotation
    hand_error = np.abs(signed_box_distance(local, extent)).max(1)
    deep = (
        signed_box_distance((m.xyz[a:b, m.human] - center[:, None]) @ rotation, extent).min(1) < -0.015
    )
    time = m.time[a:b]
    joint = norm(velocity(local, time)).max(1) < 0.20
    close = (
        (hand_error < 0.015)
        & joint
        & ~deep
        & (bottom - f["plane"][a:b] > 0.08)
        & (norm(velocity(center, time)) > 0.09)
    )
    for i, j in ranges(close):
        if (j - i) * m.dt >= 0.12 - 1e-9:
            out[i:j] = True
    return out


def policies(m, hidden):
    stance = _squat(m, hidden)
    around = _pad(hidden, stance, 0.65)
    base = hidden["asset_review"].copy()
    loose = base.copy()
    tight = base.copy()
    box = np.zeros_like(base)
    feet = hidden["kinds"] == "foot"
    for start, r in _spans(hidden):
        for i, k in ranges(base[start:r] & hidden["paired_reach"][start:r]):
            i += start
            k += start
            if not around[i:k].any():
                continue
            loose[i:k] = False
            spread = norm(np.ptp(hidden["sites"][i:k, feet, :2], axis=0)).max()
            travel = norm(np.ptp(m.xyz[i:k, m.root, :2], axis=0))
            if spread < 0.08 and travel < 0.12:
                tight[i:k] = False
                box[i:k] = near_box(m, hidden, i, k)
    return (
        dict(
            no_V=np.zeros_like(base),
            default=base,
            guard20=_pad(hidden, base, 0.20),
            guard35=_pad(hidden, base, 0.35),
            stance=loose,
            still_stance=tight,
        ),
        stance,
        box,
    )


def _window_sum(mask, slots, w):
    if len(slots) and (
        slots.min() < w.history + w.derivative or slots.max() + w.future + w.derivative >= len(mask)
    ):
        raise ValueError("incomplete source window")
    c = np.r_[0, np.cumsum(mask)]
    return c[slots + w.future + w.derivative + 1] - c[slots - w.history - w.derivative]


def tie_expectation(scores, positive, k):
    """Expected covered positives under uniform sampling within the cutoff tie."""
    if k == 0:
        return 0.0
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    certain = scores > cutoff
    tie = scores == cutoff
    return positive[certain].sum() + (k - certain.sum()) * positive[tie].mean()


def review_curve(uid, available, core, risk, dt):
    """Each policy spends exactly the same number of *unique centers per take*.

    Fractions are not estimates of review labor. A draw cannot consume a
    label and is evaluated only after ranking is complete.
    """
    slots = np.flatnonzero(available)
    w = Windows.from_seconds(dt)
    tie_break = np.random.default_rng(stable_seed(uid, SEED)).random(len(slots))
    strength = _window_sum(risk, slots, w)
    order = np.lexsort((tie_break, -strength))
    overlap = _window_sum(core, slots, w) > 0
    n = len(order)
    for fraction in BUDGETS:
        k = round(n * fraction)
        total = int(overlap.sum())
        protected = int(overlap[order[:k]].sum())
        expected = total * k / n if n else 0
        by_window = tie_expectation(strength, overlap, k)
        by_center = tie_expectation(risk[slots].astype(int), overlap, k)
        yield dict(
            fraction=fraction,
            centers=n,
            review=k,
            reference=total,
            eligible_s=n * dt,
            review_s=k * dt,
            reference_s=total * dt,
            protected_s=protected * dt,
            random_expected_s=expected * dt,
            zero_priority=int((strength[order[:k]] == 0).sum()),
            window_expected_s=by_window * dt,
            center_expected_s=by_center * dt,
            paired_advantage_s=(by_window - expected) * dt,
            paired_center_delta_s=(by_window - by_center) * dt,
            residual_s=(total - protected) * dt,
            unflagged_review_s=(k - protected) * dt,
        )


def diagnose(m, uid, f, cfg):
    if not np.array_equal(m.frames, f["frame"]) or not np.array_equal(m.time, f["time"]):
        raise ValueError("source clock mismatch")
    full = {**f, **classify(f, cfg, "fusion")}
    if m.props:
        alternate = hide_props(m)
        hidden = _replay(alternate, f, cfg)
        far = _replay(far_object(m), f, cfg)
        if far["interaction_bits"].any():
            raise ValueError("remote object elicited a tracked interaction")
        if not np.array_equal(m.xyz[:, m.human], alternate.xyz[:, alternate.human], equal_nan=True):
            raise ValueError("human FK changed")
    else:
        hidden = full
        far = None
    original = _centers(full)
    current = _centers(hidden)
    arms, stance, box = policies(m, hidden)
    open_set = _centers({**f, **classify(f, cfg, "fusion-no-V")})
    dt = m.dt
    w = Windows.from_seconds(dt)
    core = full["interaction_bits"] != 0
    unknown = ~hidden["interaction_observed"] & (hidden["interaction_bits"] == 0)
    if not unknown.all():
        raise ValueError("unexpected evidence of an object after erasure")
    if far is not None:
        negative = _centers(far)
        if np.any(negative & ~open_set):
            raise ValueError("unsupported remote centers")
    else:
        negative = None
    rows = []
    for name, mask in arms.items():
        kept = _centers({**hidden, "asset_review": mask})
        if name == "default" and not np.array_equal(kept, current):
            raise ValueError("default changed")
        if name == "no_V" and not np.array_equal(kept, open_set):
            raise ValueError("unpaired no-V")
        gained = kept & ~current
        effect = overlap_control(original, kept, core, unknown, dt)
        rows.append(
            dict(
                arm=name,
                original_s=original.sum() * dt,
                reference_s=core.sum() * dt,
                eligible_s=open_set.sum() * dt,
                review_s=mask.sum() * dt,
                kept_s=kept.sum() * dt,
                lost_original_s=(original & ~kept).sum() * dt,
                added_s=gained.sum() * dt,
                tracked_exposure_s=exposure(kept, core, w).sum() * dt if m.props else None,
                lost_remote_s=(negative & ~kept).sum() * dt if m.props else None,
                uncovered_remote_s=(open_set & ~negative).sum() * dt if m.props else None,
                stance_s=exposure(kept, stance, w).sum() * dt,
                added_stance_s=exposure(gained, stance, w).sum() * dt,
                constructed_box_s=exposure(gained, box, w).sum() * dt,
                **effect,
            )
        )
    return dict(
        observation="masked" if m.props else "missing",
        confirmed_empty=None,
        observed_objects=len(m.props),
        geometries=sum(prop_geometry(m, i, slice(None)) is not None for i in m.props),
        stances=[interval(m.frames, a, b) for a, b in ranges(stance, cut_edges=f["cut_edges"])],
        possible_box=[interval(m.frames, a, b) for a, b in ranges(box, cut_edges=f["cut_edges"])],
        arms=rows,
        budget=list(review_curve(uid, open_set, core, arms["default"], dt)) if m.props else [],
    )


def _job(job):
    meta, root, scan, cfg = job
    if meta["split"] not in ("development", "calibration"):
        raise ValueError("blind take")
    record = desc(meta)
    if meta["status"] != "ready":
        return dict(**record, status="missing_data")
    m = load_source(root, meta)
    f = load_arrays(scan / "cache" / (meta["id"] + ".b.npz"))
    return dict(**record, status="passed", **diagnose(m, meta["id"], f, cfg))


def aggregate(records):
    data = [r for r in records if r["status"] == "passed"]
    if len(set(r["parent_take"] for r in data)) != len(data):
        raise ValueError("one observation per take required")
    for g, items in strata(data, fields=("rate", "family", "difficulty")):
        for observation in ("masked", "missing"):
            sub = [r for r in items if r["observation"] == observation]
            if not sub:
                continue
            base = dict(
                **g,
                observation=observation,
                takes=len(sub),
                takes_with_stance=sum(bool(r["stances"]) for r in sub),
                takes_with_constructed_box=sum(bool(r["possible_box"]) for r in sub),
            )
            for kind, index in (("arms", "arm"), ("budget", "fraction")):
                for batch in zip(*(r[kind] for r in sub), strict=True):
                    if len(set(r[index] for r in batch)) != 1:
                        raise ValueError("inconsistent intervention order")
                    totals = {}
                    for k in batch[0]:
                        if k == index:
                            continue
                        values = [r[k] for r in batch]
                        if all(v is None for v in values):
                            totals[k] = None
                        elif k == "max_overlap_frames":
                            totals[k] = max(values)
                        else:
                            totals[k] = sum(values)
                    ci = middle = None
                    if kind == "budget":
                        ci = paired_ci([r["paired_advantage_s"] for r in batch], g["seed"])
                        middle = paired_ci([r["paired_center_delta_s"] for r in batch], g["seed"])
                    yield dict(
                        **base,
                        **{index: batch[0][index]},
                        **totals,
                        paired_vs_random_s=ci,
                        paired_vs_center_s=middle,
                    )


def experiment(run, root, tag, out, workers=1):
    start = perf_counter()
    scan = run / "scans" / tag
    data = [r for r in frozen(run) if r["split"] in ("development", "calibration")]
    verify_snapshot(scan)
    cfg = read(scan / "params.json")
    if (
        cfg["mode"] != "A1"
        or cfg["variant"] != "G+D+V"
        or cfg["source_freeze"] != digest(run / "freeze.json")
    ):
        raise ValueError("requires matched A1 and G+D+V source")
    args = SceneConfig.from_snapshot(cfg["scene"])
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            scan=digest(scan / "checksums.json"),
            tag=tag,
            source_freeze=cfg["source_freeze"],
            seed=SEED,
            workers=workers,
            treatment="V replay in fusion on fixed A1 G D v4 and policy, no tuning on test",
            reference="tracked object bits with original geometry, proxy only",
            physically_remote="all prop witnesses frozen >=4 m outside the body's x range",
            missing="a missing track has no confirmed empty label",
            constructed="fixed dimensions from median hand span, kinematically compatible with a prop, no measured load",
            budgets=BUDGETS,
            rank="paired reach frames inside full HFD window, seeded ties",
            comparison="random and exact cutoff tie expectation vs center and full window rankings, equal count per parent",
            limits="centers have overlapping dependencies; missing labels, no R or F inference",
            authority="review",
        ),
    )
    records = list(parallel(_job, [(r, root, scan, args) for r in data], workers))
    lines(out / "results.jsonl", records)
    lines(out / "strata.jsonl", aggregate(records))
    counts = Counter(r["status"] for r in records)
    result = dict(status=counts, wall_s=perf_counter() - start)
    write(out / "summary.json", result)
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(result, flush=True)
    return counts["passed"] == len(records) and bool(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("tag")
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    a = parser.parse_args()
    raise SystemExit(int(not experiment(a.run, a.root, a.tag, a.out, a.workers)))
