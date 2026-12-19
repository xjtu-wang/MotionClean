"""Same-take scene ablations and independent replay of the documented export policy."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .ablate import _decision
from .benchmark_a import desc
from .build_views import flat_mask
from .compare import window_cost
from .controls import synthetic_controls
from .core import digest, interval, lines, ranges, read, rows, stable_seed, write
from .counterfactual import hide_props, overlap_control
from .evaluate import routing_metrics
from .hoi_v4 import legacy_features
from .inventory import environment, frozen, load_arrays, load_source, parallel
from .pipeline import verify_snapshot
from .rawclean import layers
from .scene_controls import control_rows
from .scene_scan import B_ABLATIONS, B_VARIANTS, SceneConfig, classify, scene_scan
from .score_a import verify
from .training import center_mask

VARIANTS = B_VARIANTS + B_ABLATIONS


def segments(m, allowed, cuts, minimum_s):
    labels = np.full(len(allowed), -1, np.int32)
    for i, (a, b) in enumerate(m.pieces(allowed, cuts)):
        if (b - a) * m.dt >= minimum_s - 1e-9:
            labels[a:b] = i
    return labels


def legacy_masks(m, events):
    """Document export only. Apply both 1 s gates independently of any training windows."""
    q, cut = layers(m.frames, events)
    spans = segments(m, q == 0, cut, 1.0)
    after_a = spans >= 0
    evidence, detail = legacy_features(m, spans)
    semantic = evidence["v4_semantic"] & after_a
    kin = evidence["v4_kinematic"] & after_a & ~semantic
    eligible = after_a & ~semantic & ~kin
    after_b = segments(m, eligible, cut, 1.0) >= 0
    return detail, dict(
        raw_pass=(q == 0) & m.valid,
        raw_cut=cut,
        raw_mask=q,
        raw_kept=after_a,
        legacy_kept=after_b,
        legacy_sem=semantic,
        legacy_kin=kin,
    )


def legacy(m, events):
    """Opt-in training diagnostics for the frozen HOLD comparison."""
    detail, masks = legacy_masks(m, events)
    after_a, after_b = masks["raw_kept"], masks["legacy_kept"]
    semantic, kin = masks["legacy_sem"], masks["legacy_kin"]
    q, cut = masks["raw_mask"], masks["raw_cut"]
    eligible = after_a & ~semantic & ~kin
    base = dict(frame=m.frames, time=m.time, dt=m.dt, valid=m.valid, cut_edges=cut)
    r = window_cost(base, invalid=q == 2, review=q == 1, cuts=cut)
    retained = center_mask(base, after_b)
    a_centers = center_mask(base, after_a)
    report = dict(
        input_s=r["source_s"],
        native_invalid_s=r["native_invalid_s"],
        direct_s=r["direct_s"],
        review_s=r["review_s"],
        short_a_s=r["short_s"],
        after_a_s=m.dt * after_a.sum(),
        after_a_center_s=m.dt * a_centers.sum(),
        semantic_s=m.dt * semantic.sum(),
        kinematic_s=m.dt * kin.sum(),
        short_b_s=m.dt * (eligible & ~after_b).sum(),
        after_b_s=m.dt * after_b.sum(),
        after_b_center_s=m.dt * retained.sum(),
        long_no_center_s=r["long_no_center_s"],
        cuts=int(cut.sum()),
        semantic_source=detail["filename_source"],
        semantic_rule=detail["semantic_rule"],
        events=detail["events"],
        annotation="missing",
    )
    if not np.isclose(
        report["input_s"],
        sum(
            report[k]
            for k in (
                "native_invalid_s",
                "direct_s",
                "review_s",
                "short_a_s",
                "semantic_s",
                "kinematic_s",
                "short_b_s",
                "after_b_s",
            )
        ),
    ):
        raise AssertionError("legacy export costs do not conserve time")
    return report, dict(masks, raw_centers=a_centers, legacy_centers=retained)


def event_catalog(f):
    """Common, unlabeled time anchors; unavailable context stays in the denominator."""
    radius = int(np.ceil(2 / float(f["dt"])))
    witnesses = dict(
        track=f["interaction_bits"] != 0,
        step=f["v4_step_core"],
        jump=f["v4_jump_core"],
        seat=f["v4_seat_core"],
        terrain=np.isin(f["terrain"], [2, 3]),
    )
    for kind, witness in witnesses.items():
        for a, b in ranges(witness, f["frame"], f["time"], float(f["dt"]), f["cut_edges"]):
            yield dict(
                kind=kind,
                a=a,
                b=b,
                start=int(f["frame"][a]),
                end=int(f["frame"][b - 1]) + 1,
                left=a - radius,
                right=b + radius,
                available=(a >= radius and b + radius <= len(witness)),
            )


def survival(catalog, selected, cuts):
    """Count whole cores and cores plus complete +/-2s context, with no interior cuts."""

    def fits(a, b):
        return selected[a:b].all() and not cuts[a + 1 : b].any()

    by_kind = {}
    for e in catalog:
        d = by_kind.setdefault(e["kind"], Counter(total=0, whole=0, available=0, context=0))
        d["total"] += 1
        d["whole"] += int(fits(e["a"], e["b"]))
        d["available"] += int(e["available"])
        d["context"] += int(e["available"] and fits(e["left"], e["right"]))
    return by_kind


def boundaries(f, plane=False):
    cuts = f["cut_edges"].copy()
    if plane:
        cuts[1:] |= ~np.isclose(f["plane"][:-1], f["plane"][1:], rtol=0, atol=1e-9, equal_nan=True)
    return cuts


def context_mask(f, view, dt):
    window = np.zeros(len(f["frame"]), bool)
    flag = (
        (f["interaction_bits"] != 0) | f["hoi_proposal"]
        if view == "hoi"
        else np.isin(f["terrain"], [2, 3]) | f.get("terrain_proposal", False)
    )
    radius = int(np.ceil(2 / dt))
    for a, b in ranges(f["valid"] & (f["quality"] != 2), f["frame"], f["time"], dt, f["cut_edges"]):
        for i, j in ranges(flag[a:b]):
            window[max(a, a + i - radius) : min(b, a + j + radius)] = True
    return window


def assess_arm(f, cfg, variant, catalog):
    """Separate baseline detector semantics from a uniform v3 candidate export."""
    t = perf_counter()
    pred = classify(f, cfg, variant)
    elapsed = perf_counter() - t
    z = {**f, **pred}
    q = f["quality"]
    dt = float(f["dt"])
    route = _decision(z, q)
    flat = route == "flat"
    if not np.array_equal(flat, f["valid"] & (q == 0) & flat_mask(z)):
        raise AssertionError("classifier disagrees with exported mask")
    windows = window_cost(
        f, invalid=q == 2, review=q == 1, cuts=f["cut_edges"], extra=~flat_mask(z), constant_plane=True
    )
    centers = center_mask(z, flat, constant_plane=True)
    if not np.isclose(windows["center_s"], centers.sum() * dt):
        raise AssertionError("center accounting mismatch")
    bits = z["interaction_bits"]
    unknown = ~z["interaction_observed"] & (bits == 0)
    metrics = routing_metrics([None] * len(q), route, dt)
    meaningful = (q == 0) & f["valid"]
    # A historical file/kinematic veto is a filter, not a counterfactual label.
    record = dict(
        variant=variant,
        eligible_a_s=meaningful.sum() * dt,
        route=metrics,
        common=windows,
        classify_s=elapsed,
        detector_pass_s=((z["support"] == 2) & meaningful).sum() * dt,
        detector_veto_s=((z["support"] == 3) & meaningful).sum() * dt,
        interaction_s=(bits != 0).sum() * dt,
        unknown_s=unknown.sum() * dt,
        unknown_in_flat_s=(unknown & flat).sum() * dt,
        observed_negative_s=(~unknown & (bits == 0)).sum() * dt,
        risk_review_s=z["asset_review"].sum() * dt,
        policy_review_s=z["policy_review"].sum() * dt,
        paired_reach_s=(f["paired_reach"] & z["asset_review"]).sum() * dt,
        v4_review_s=z["v4_review"].sum() * dt,
        conflict_s=z["conflict"].sum() * dt,
        core_survival=survival(catalog, flat, boundaries(f, True)),
    )
    return record, flat, centers


def missing_guard(f, original, reference, dt):
    """Cost of expanding an uncertain *asset* interval, never at a new anatomical cue.

    The high-risk signal and the original interaction proposal come from two
    distinct observations of the same motion. Neither is a ground-truth label.
    """
    from scipy.ndimage import maximum_filter1d

    uncertain = f["asset_review"]
    unknown = ~f["interaction_observed"] & (f["interaction_bits"] == 0)
    ok = flat_mask(f) & (f["quality"] == 0) & f["valid"]
    cuts = f["cut_edges"]
    for seconds in (0, 0.10, 0.20, 0.35, 0.50, 1.0):
        radius = int(np.ceil(seconds / dt - 1e-9))
        protected = uncertain.copy()
        for a, b in ranges(f["span"] >= 0, f["frame"], f["time"], dt, cuts):
            protected[a:b] = maximum_filter1d(uncertain[a:b].astype(np.uint8), 2 * radius + 1) > 0
        centers = center_mask(f, ok & ~protected, constant_plane=True)
        yield dict(
            seconds=seconds,
            center_s=centers.sum() * dt,
            extra_review_s=(ok & protected).sum() * dt,
            lost_center_s=(original & ~centers).sum() * dt,
            gained_center_s=(centers & ~original).sum() * dt,
            **overlap_control(original, centers, reference, unknown, dt),
        )


def _hide(m, f, cfg):
    hidden = hide_props(m)
    if not np.array_equal(m.xyz[:, m.human], hidden.xyz[:, hidden.human], equal_nan=True):
        raise AssertionError("changed human motion")
    cache, _ = scene_scan(hidden, f["quality"], cfg, False, f["cut_edges"])
    for key in ("plane", "terrain", "grounded", "dynamic", "quality", "cut_edges"):
        if not np.array_equal(cache[key], f[key], equal_nan=True):
            raise AssertionError("asset-only intervention changed " + key)
    for arm in ("G", "G+D", "G+V", "G+D+V", "fusion"):
        d = dict(variant=arm)
        original = None
        for stem, src in (("original", f), ("hidden", cache)):
            p = {**src, **classify(src, cfg, arm)}
            flat = flat_mask(p) & (f["quality"] == 0) & f["valid"]
            centers = center_mask(p, flat, constant_plane=True)
            if original is None:
                original = centers
            d[stem] = dict(
                center_s=centers.sum() * m.dt,
                interaction_s=(p["interaction_bits"] != 0).sum() * m.dt,
                asset_review_s=p["asset_review"].sum() * m.dt,
                flat_s=flat.sum() * m.dt,
                gained_center_s=(centers & ~original).sum() * m.dt,
                lost_center_s=(original & ~centers).sum() * m.dt,
                **overlap_control(
                    original,
                    centers,
                    f["interaction_bits"] != 0,
                    ~p["interaction_observed"] & (p["interaction_bits"] == 0),
                    m.dt,
                ),
            )
            if arm == "fusion" and stem == "hidden":
                d["guard_curve"] = list(missing_guard(p, original, f["interaction_bits"] != 0, m.dt))
        yield d


def _indexes(meta, stored, arm, frame, eligible, cuts, centers, plane=None):
    """Publish reversible diagnostic masks as source intervals with one constant offset."""
    for a, b in ranges(eligible, frame, cut_edges=cuts):
        start, end = interval(frame, a, b)
        usable = np.flatnonzero(centers[a:b]) + a
        if len(usable) > 1 and not np.all(np.diff(usable) == 1):
            raise ValueError("non-contiguous center mask within a span")
        delta = 0.0 if plane is None else -float(plane[a])
        stored.append(
            dict(
                id=meta["id"],
                source=meta["source"],
                parent_take=meta["parent_take"],
                split=meta["split"],
                sha256=meta["sha256"],
                dt=meta["dt"],
                variant=arm,
                start=start,
                end=end,
                center=interval(frame, usable[0], usable[-1] + 1) if len(usable) else None,
                translation_z_m=delta,
                inverse_z_m=-delta,
                authority="review",
            )
        )


def _compare(job):
    meta, root, a_data, scan, candidate, out, cfg = job
    uid = meta["id"]
    if meta["split"] == "test":
        raise ValueError("test data prohibited in development comparisons")
    t0 = perf_counter()
    if meta["status"] != "ready" or any(
        read(folder / "records" / (uid + ".json"))["status"] != "passed" for folder in (scan, candidate)
    ):
        return dict(**desc(meta), status="failed", reason="source or scan unavailable")
    folder = out / "takes" / uid
    folder.mkdir()
    m = load_source(root, meta)
    f = load_arrays(scan / "cache" / (uid + ".b.npz"))
    final = load_arrays(candidate / "cache" / (uid + ".b.npz"))
    if not all(
        np.array_equal(x["frame"], m.frames) and np.array_equal(x["time"], m.time) for x in (f, final)
    ):
        raise ValueError("unpaired clock")
    ae = {r["method"]: r["events"] for r in rows(a_data / "takes" / uid / "original.jsonl")}
    for name, z in (("A1", f), ("fusion", final)):
        mask, cut = layers(m.frames, ae[name])
        if not np.array_equal(mask, z["quality"]) or not np.array_equal(
            cut | ~m.clock_valid, z["cut_edges"]
        ):
            raise ValueError("mismatched independent A scan " + uid + "/" + name)
    old, cache = legacy(m, ae["rawclean"])
    catalog = list(event_catalog(f))
    base = f["valid"] & (f["quality"] == 0)
    cache.update(
        frame=m.frames,
        time=m.time,
        dt=np.array(m.dt),
        native=m.valid,
        native_centers=center_mask({**f, "cut_edges": None}, m.valid),
        quality=base,
        quality_centers=center_mask(f, base),
        quality_cut=f["cut_edges"],
        fusion_quality=final["valid"] & (final["quality"] == 0),
        fusion_cut=final["cut_edges"],
    )
    cache["fusion_quality_centers"] = center_mask(final, cache["fusion_quality"])
    fixed = []
    indexes = []
    selection_cuts = boundaries(f, True)
    cache["common_cut"] = selection_cuts
    for arm in VARIANTS:
        r, flat, centers = assess_arm(f, cfg, arm, catalog)
        fixed.append(r)
        cache[arm] = flat
        cache[arm + "_centers"] = centers
        if arm in B_VARIANTS:
            _indexes(meta, indexes, arm, m.frames, flat, selection_cuts, centers, f["plane"])
    joint = final["valid"] & (final["quality"] == 0) & flat_mask(final)
    cache["joint"] = joint
    cache["joint_cut"] = boundaries(final, True)
    cache["joint_centers"] = center_mask(final, joint, constant_plane=True)
    cache["hoi"] = context_mask(final, "hoi", m.dt)
    cache["terrain"] = context_mask(final, "terrain", m.dt)
    cache["scene_union"] = cache["hoi"] | cache["terrain"]
    _indexes(
        meta,
        indexes,
        "joint",
        m.frames,
        joint,
        cache["joint_cut"],
        cache["joint_centers"],
        final["plane"],
    )
    _indexes(
        meta,
        indexes,
        "legacy",
        m.frames,
        cache["legacy_kept"],
        cache["raw_cut"],
        cache["legacy_centers"],
    )
    _indexes(meta, indexes, "raw", m.frames, cache["raw_kept"], cache["raw_cut"], cache["raw_centers"])
    events = {}
    for name, flag, cut in (
        ("A1", "quality", "quality_cut"),
        ("fusion_A", "fusion_quality", "fusion_cut"),
        ("joint", "joint", "joint_cut"),
        ("legacy", "legacy_kept", "raw_cut"),
        ("raw", "raw_kept", "raw_cut"),
        ("hoi", "hoi", "fusion_cut"),
        ("terrain", "terrain", "fusion_cut"),
        ("scene_union", "scene_union", "fusion_cut"),
    ):
        events[name] = survival(catalog, cache[flag], cache[cut])
    contrasts = list(_hide(m, f, cfg)) if m.props else []
    lines(folder / "arms.jsonl", fixed)
    lines(folder / "events.jsonl", catalog)
    lines(folder / "indexes.jsonl", indexes)
    write(folder / "legacy.json", old)
    with (folder / "selection.npz").open("xb") as fp:
        np.savez_compressed(fp, **cache)
    version_pairs = {}
    diff_rows = []
    for pair, before, after, bcut, acut in (
        ("A", "raw_pass", "fusion_quality", "raw_cut", "fusion_cut"),
        ("B", "HOI_v4", "fusion", "common_cut", "common_cut"),
        ("G", "G+D+V", "fusion", "common_cut", "common_cut"),
        ("full", "legacy_kept", "joint", "raw_cut", "joint_cut"),
    ):
        x, y = cache[before], cache[after]
        both_cuts = cache[bcut] | cache[acut]
        version_pairs[pair] = dict(
            old_s=x.sum() * m.dt,
            new_s=y.sum() * m.dt,
            gained_s=(y & ~x).sum() * m.dt,
            lost_s=(x & ~y).sum() * m.dt,
            agree_keep_s=(x & y).sum() * m.dt,
            agree_out_s=(~x & ~y).sum() * m.dt,
        )
        for kind, mask in (("gained", y & ~x), ("lost", x & ~y)):
            for a, b in m.pieces(mask, both_cuts):
                start, end = interval(m.frames, a, b)
                diff_rows.append(
                    dict(
                        pair=pair,
                        change=kind,
                        id=uid,
                        start=start,
                        end=end,
                        seconds=(end - start) * m.dt,
                        corrected_leak_s=None,
                        new_false_reject_s=None,
                        source_truth="unlabeled",
                    )
                )
    lines(folder / "changes.jsonl", diff_rows)
    old.pop("events")
    cost_guard = []
    if not m.props:
        cost_guard = list(missing_guard(final, cache["joint_centers"], f["interaction_bits"] != 0, m.dt))
    return dict(
        **desc(meta),
        status="passed",
        seconds=len(m.time) * m.dt,
        tracked_props=len(m.props),
        legacy=old,
        pairs=version_pairs,
        hidden=contrasts,
        no_assets_curve=cost_guard,
        event_survival=events,
        joint_center_s=cache["joint_centers"].sum() * m.dt,
        raw_quality_s=cache["raw_pass"].sum() * m.dt,
        fused_quality_center_s=cache["fusion_quality_centers"].sum() * m.dt,
        kinematic_available_s=f["v4_kinematic_available"].sum() * m.dt,
        v4_s={
            k: float(m.dt * f["v4_" + k].sum())
            for k in ("semantic", "kinematic", "seat", "step", "jump", "platform")
        },
        wall_s=perf_counter() - t0,
    )


def _selection(folder, takes, seed, n_each=5):
    """Uniform source-time draws in each old/new agreement cell, with replacement.

    Keep exact inclusion probabilities and repeated draws. No draw is a label.
    """
    segments = []
    for meta in takes:
        if meta["status"] != "passed" or meta["split"] != "development":
            continue
        cache = load_arrays(folder / "takes" / meta["id"] / "selection.npz")
        frame = cache["frame"]
        for pair, old, new in (
            ("A", "raw_pass", "fusion_quality"),
            ("B", "HOI_v4", "fusion"),
            ("G", "G+D+V", "fusion"),
            ("full", "legacy_kept", "joint"),
        ):
            x, y = cache[old], cache[new]
            for name, mask in (
                ("gained", y & ~x),
                ("lost", x & ~y),
                ("agree_keep", x & y),
                ("agree_out", ~x & ~y),
            ):
                eligible = mask.copy()
                eligible[:2] = eligible[-2:] = False
                if eligible.any():
                    ids = np.flatnonzero(eligible)
                    segments.append((meta, pair, name, frame, ids))
    draws = []
    for pair in ("A", "B", "G", "full"):
        for name in ("gained", "lost", "agree_keep", "agree_out"):
            candidates = [s for s in segments if s[1:3] == (pair, name)]
            if not candidates:
                continue
            weights = np.array([len(s[-1]) * s[0]["dt"] for s in candidates])
            draw_seed = stable_seed((pair, name), seed)
            rng = np.random.default_rng(draw_seed)
            for i, idx in enumerate(rng.choice(len(candidates), n_each, p=weights / weights.sum())):
                meta, _, _, frames, ids = candidates[idx]
                j = rng.choice(ids)
                dt = meta["dt"]
                a = max(0, j - round(3 / dt))
                b = min(len(frames), j + round(3 / dt) + 1)
                start, end = interval(frames, a, b)
                p = dt / weights.sum()
                token = stable_seed((meta["sha256"], j, pair, name, i), draw_seed)
                draws.append(
                    dict(
                        case_id=f"C{token:012X}"[:10],
                        id=meta["id"],
                        source=meta["source"],
                        family=meta["family"],
                        split="development",
                        sha256=meta["sha256"],
                        start=start,
                        end=end,
                        peak=int(frames[j]),
                        dt=dt,
                        sampling_group=name,
                        pair=pair,
                        seq=i,
                        seed=draw_seed,
                        eligible_s=weights.sum(),
                        draw_probability=p,
                        inclusion_probability=1 - (1 - p) ** n_each,
                        flat_excluded_at_peak=name in ("lost", "agree_out"),
                        authority="diagnostic",
                    )
                )
    return draws


def benchmark(run, root, tag, candidate, a_data, out, workers=1):
    t = perf_counter()
    records = [m for m in frozen(run) if m["split"] != "test"]
    scan = run / "scans" / tag
    final = run / "scans" / candidate
    verify(a_data)
    if read(a_data / "protocol.json")["source_freeze"] != digest(run / "freeze.json"):
        raise ValueError("A study has a different source denominator")
    for path in (scan, final):
        verify_snapshot(path)
    config = read(scan / "params.json")
    other = read(final / "params.json")
    if (
        config["mode"] != "A1"
        or config["variant"] != "G+D+V"
        or other["mode"] != "fusion"
        or other["variant"] != "fusion"
        or config["scene"] != other["scene"]
    ):
        raise ValueError("expected matched A1 + G+D+V and fused A/B caches")
    cfg = SceneConfig.from_snapshot(config["scene"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "takes").mkdir()
    seed = read(run / "protocol.json")["seed"]
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            workers=workers,
            seed=seed,
            variants=VARIANTS,
            scan=digest(scan / "checksums.json"),
            candidate=digest(final / "checksums.json"),
            quality=digest(a_data / "checksums.json"),
            source_freeze=digest(run / "freeze.json"),
            scope="development_and_calibration",
            common_A="A1",
            authority="review",
            n=len(records),
            note="Historical veto is not a ground truth label. All real R, F and pollution remain unmeasured.",
        ),
    )
    status = []
    tasks = [(m, root, a_data, scan, final, out, cfg) for m in records]
    for i, r in enumerate(parallel(_compare, tasks, workers), 1):
        status.append(r)
        if i % 10 == 0 or r["status"] != "passed":
            print(i, len(records), r["id"], r["status"], round(perf_counter() - t, 2), flush=True)
    lines(out / "results.jsonl", status)
    draws = _selection(out, status, seed)
    lines(out / "draws.jsonl", draws)
    lines(out / "analytic.jsonl", synthetic_controls())
    controls = control_rows()
    lines(out / "controls.jsonl", controls)
    summary = dict(
        status=Counter(r["status"] for r in status),
        evaluable=len(status),
        wall_s=perf_counter() - t,
        arms=len(VARIANTS),
        draws=len(draws),
        controls=len(controls),
    )
    write(out / "summary.json", summary)
    write(
        out / "checksums.json",
        {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "root", "tag", "candidate", "a_data", "out"):
        p.add_argument(arg, type=str if arg in ("tag", "candidate") else Path)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    report = benchmark(**vars(p.parse_args()))
    raise SystemExit(int("failed" in report["status"]))
