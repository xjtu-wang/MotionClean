"""Why do windows at or near fast horizontal motion disappear?

Read-only, paired A1 cache analysis. Time is counted in distinct center
samples per take. Blocker intersections are explicit. A force disagreement,
a contact gap or a speed threshold is not a verified human-motion fault.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .benchmark_a import desc
from .build_views import flat_mask
from .compare import strata
from .contact_ablation import RATES, _markers, infer
from .contact_review import FAST_M_S, PAIRS, _checked, _jobs, diagnose, gait
from .core import digest, encode, interval, lines, ranges, read, write
from .geometry import TERRAINS
from .inventory import environment, load_arrays, parallel
from .risk_audit import exposure
from .scene_scan import SceneConfig, classify
from .training import Windows, center_mask

ARMS = ("native", "A1", *PAIRS.values(), *PAIRS)
GROUPS = ("A", "cut", "level", "G", "policy", "v4", "V", "D")


def _cuts(f):
    clock = np.diff(f["time"])
    native = np.r_[
        False,
        (np.diff(f["frame"]) != 1) | ~np.isfinite(clock) | (clock <= 0) | (clock > 1.5 * float(f["dt"])),
    ]
    cut = f["cut_edges"] & ~native
    z = f["plane"]
    # Undefined heights already fail G. Only a pair of actual levels is a separate blocker.
    level = np.r_[
        False, np.isfinite(z[1:]) & np.isfinite(z[:-1]) & ~np.isclose(z[1:], z[:-1], atol=1e-9, rtol=0)
    ]
    return native, cut, level & ~native & ~cut


def _crosses(centers, edges, w):
    """First sample may be a new segment's start. Only interior edges split a window."""
    ids = np.flatnonzero(centers)
    prefix = np.r_[0, np.cumsum(edges)]
    out = np.zeros_like(centers)
    out[ids] = prefix[ids + w.future + w.derivative + 1] > prefix[ids - w.history - w.derivative + 1]
    return out


def _histogram(masks, subset, dt):
    """Exclusive groups. The same window contributes to exactly one key."""
    labels = list(masks)
    codes = np.zeros(int(subset.sum()), np.uint16)
    for i, key in enumerate(labels):
        codes |= masks[key][subset].astype(np.uint16) << i
    keys, counts = np.unique(codes, return_counts=True)
    if len(keys) and keys[0] == 0:
        raise ValueError("loss lacks a blocking witness")
    return {
        "+".join(key for i, key in enumerate(labels) if code & (1 << i)): int(n) * dt
        for code, n in zip(keys, counts, strict=True)
    }


def _event_windows(f, fast):
    dt = float(f["dt"])
    radius = int(np.ceil(2 / dt))
    for a, b in ranges(fast, f["frame"], f["time"], dt, f["cut_edges"]):
        yield dict(
            a=a,
            b=b,
            source=interval(f["frame"], a, b),
            duration_s=(b - a) * dt,
            left=a - radius,
            right=b + radius,
            arms={},
        )


def _survival(events, arm, keep, edges, centers, w):
    """Entire event, any sampled center in it, any dependency touching it and context."""
    totals = Counter(
        events=len(events),
        whole_events=0,
        center_events=0,
        all_centers_events=0,
        touched_events=0,
        context_events=0,
    )

    def fits(a, b):
        return bool(0 <= a and b <= len(keep) and keep[a:b].all() and not edges[a + 1 : b].any())

    for e in events:
        a, b = e["a"], e["b"]
        lo = max(0, a - w.future - w.derivative)
        hi = min(len(centers), b + w.history + w.derivative)
        whole = fits(a, b)
        values = dict(
            whole=whole,
            center=bool(centers[a:b].any()),
            all_centers=whole and bool(centers[a:b].all()),
            touched=bool(centers[lo:hi].any()),
            context=fits(e["left"], e["right"]),
        )
        e["arms"][arm] = [name for name, ok in values.items() if ok]
        for name, ok in values.items():
            totals[name + "_events"] += int(ok)
    return totals


def _classify(f, cfg, arm):
    """Partition the flat predicate into named tests, keeping overlaps visible."""
    valid = f["valid"]
    source, cut, level = _cuts(f)
    if arm == "native":
        return valid, source, {}, {}, {}
    good = valid & (f["quality"] == 0)
    blocks = {"A": valid & ~good}
    edges = {"cut": cut}
    if arm == "A1":
        return good, source | cut, blocks, edges, {}
    z = classify(f, cfg, arm)
    keep = good & flat_mask({**f, **z})
    on = f["grounded"]
    foot = f["kinds"] == "foot"
    nonfoot = on[:, ~foot].any(1)
    if not np.array_equal(good & z["policy_review"], good & (nonfoot | z["v4_review"])):
        raise ValueError("unsupported contact policy")
    # The production predicate also assigns support=unknown for a
    # non-foot-only contact. That veto belongs to policy, not to G.
    only = nonfoot & ~on[:, foot].any(1)
    plane = (f["terrain"] != TERRAINS.index("single_plane")) | ~np.isfinite(f["plane"]) | f["edge"]
    guard = ~f["proposal_guard"]
    support = (z["support"] != 2) & ~only & ~z["conflict"] & ~plane & ~guard
    blocks.update(
        G=good & (plane | guard | support),
        policy=good & nonfoot,
        v4=good & z["v4_review"],
        V=good & ((z["interaction_bits"] != 0) | z["asset_review"]),
        D=good & z["conflict"],
    )
    if not np.array_equal(valid & ~np.logical_or.reduce(list(blocks.values())), keep):
        raise ValueError("frame attribution disagrees with flat selector")
    edges["level"] = level
    detail = dict(
        plane=good & plane,
        guard=good & guard,
        unresolved_support=good & support,
        tracked=good & (z["interaction_bits"] != 0),
        asset_review=good & z["asset_review"],
    )
    return keep, source | cut | level, blocks, edges, detail


def _account(f, arm, cfg, fast, events, native, touched, w):
    dt = float(f["dt"])
    keep, edges, blocks, edge_groups, detail = _classify(f, cfg, arm)
    centers = center_mask(
        {**f, "cut_edges": None if arm == "native" else f["cut_edges"]},
        keep,
        w,
        constant_plane=arm not in ("native", "A1"),
    )
    blocked = {name: exposure(native, mask, w) for name, mask in blocks.items()}
    blocked.update({name: _crosses(native, mask, w) for name, mask in edge_groups.items()})
    blocked = {name: blocked[name] for name in GROUPS if name in blocked}
    union = np.logical_or.reduce(list(blocked.values())) if blocked else np.zeros_like(native)
    if not np.array_equal(native & ~union, centers):
        raise ValueError("window attribution disagrees with interval erosion")
    candidate = fast & native
    dropped = candidate & ~centers
    metrics = dict(
        fast_s=dt * int(fast.sum()),
        source_edge_s=dt * int((fast & ~native).sum()),
        fast_frame_kept_s=dt * int((keep & fast).sum()),
        native_center_s=dt * int(candidate.sum()),
        fast_center_s=dt * int((centers & fast).sum()),
        direct_s=dt * int((dropped & ~keep).sum()),
        window_only_s=dt * int((dropped & keep).sum()),
        native_touch_s=dt * int(touched.sum()),
        touch_s=dt * int((centers & touched).sum()),
        touch_only_s=dt * int((centers & touched & ~fast).sum()),
        **_survival(events, arm, keep, edges, centers, w),
    )
    causes = {name: dt * int((mask & candidate).sum()) for name, mask in blocked.items()}
    causes.update(
        {name: dt * int((exposure(native, mask, w) & candidate).sum()) for name, mask in detail.items()}
    )
    return (
        centers,
        blocks.get("D"),
        dict(
            metrics=metrics,
            overlap_s=causes,
            loss_sets_s=_histogram(blocked, dropped, dt),
            touch_loss_sets_s=_histogram(blocked, touched & ~centers, dt),
        ),
    )


def _positions(centers, conflict, w):
    ids = np.flatnonzero(centers)
    prefix = np.r_[0, np.cumsum(conflict)]
    before = np.zeros_like(centers)
    after = np.zeros_like(centers)
    before[ids] = prefix[ids] > prefix[ids - w.history - w.derivative]
    after[ids] = prefix[ids + w.future + w.derivative + 1] > prefix[ids + 1]
    return dict(before=before, at=centers & conflict, after=after)


def _dynamic(f, flags, on, off, conflict, fast, touched, w):
    """Compare D on/off with identical non-D tests. Landing is a context, never a cause by itself."""
    dt = float(f["dt"])
    lost = off & ~on
    gained = on & ~off
    if (lost & ~exposure(off, conflict, w)).any() or (gained & ~exposure(on, f["flight"], w)).any():
        raise ValueError("D changed a window without a conflict or inferred flight")
    dropped = lost & fast
    near = lost & touched
    pos = _positions(lost, conflict, w)
    air = ~f["grounded"].any(1)
    impact = flags["impact_window"]
    groups = dict(
        no_contact_impact=air & impact,
        no_contact_else=air & ~impact,
        grounded_impact=~air & impact,
        grounded_else=~air & ~impact,
    )
    kinds = {name: exposure(lost, mask & conflict, w) for name, mask in groups.items()}
    detail = dict(
        no_contact=air,
        short_gap=flags["short_gap"],
        sustained_demand=flags["sustained_demand"],
        impact=impact,
        compatible=flags["impulse_compatible"],
        excess=flags["impulse_excess"],
        unknown_impulse=flags["impulse_unknown"],
        unsampled=f["d_status"] == "not_sampled",
        failed=f["d_status"] == "solver_failed",
        slide=f["slide_review"],
        probe=flags["switch_probe"] | flags["impact_probe"],
    )
    inner = exposure(lost, conflict, Windows(w.history, w.future, 0))
    metrics = dict(
        lost_s=dt * int(dropped.sum()),
        added_s=dt * int((gained & fast).sum()),
        touch_lost_s=dt * int(near.sum()),
        touch_added_s=dt * int((gained & touched).sum()),
        direct_s=dt * int((dropped & conflict).sum()),
        neighbor_only_s=dt * int((dropped & ~conflict).sum()),
        derivative_only_s=dt * int((dropped & ~inner).sum()),
        conflict_fast_s=dt * int((conflict & fast).sum()),
    )
    some, all_hits = {}, {}
    for name, mask in detail.items():
        some[name] = dt * int(exposure(dropped, mask & conflict, w).sum())
        all_hits[name] = dt * int((dropped & ~exposure(dropped, ~mask & conflict, w)).sum())
    return dict(
        metrics=metrics,
        overlap_s=some,
        all_conflicts_s=all_hits,
        phases_s=_histogram(pos, dropped, dt),
        touch_phases_s=_histogram(pos, near, dt),
        contacts_s=_histogram(kinds, dropped, dt),
        touch_contacts_s=_histogram(kinds, near, dt),
    )


def analyze(f, hip, cfg=SceneConfig(), windows=None):
    """Use the same estimated horizontal COM-speed proxy as risk_audit."""
    dt = float(f["dt"])
    w = windows or Windows.from_seconds(dt)
    speed = np.linalg.norm(f["velocity"][:, :2], axis=1)
    source = f["valid"] & (f["span"] >= 0)
    known = source & np.isfinite(speed)
    fast = known & (speed > FAST_M_S)
    events = list(_event_windows(f, fast))
    native = center_mask({**f, "cut_edges": None}, f["valid"], w)
    touched = exposure(native, fast, w)
    flags, _ = diagnose(f, hip, cfg)
    arms, paired, centers = {}, {}, {}
    for arm in ARMS:
        centers[arm], conflict, arms[arm] = _account(f, arm, cfg, fast, events, native, touched, w)
        if arm in PAIRS:
            paired[arm] = _dynamic(
                f, flags, centers[arm], centers[PAIRS[arm]], conflict, fast, touched, w
            )
    for e in events:
        e.pop("a")
        e.pop("b")
        e.pop("left")
        e.pop("right")
    source_counts = dict(
        source_s=dt * int(source.sum()),
        no_velocity_s=dt * int((source & ~known).sum()),
        fast_s=dt * int(fast.sum()),
        fast_unreliable_derivative_s=dt * int((fast & ~f["derivative_ok"]).sum()),
        fast_force_checked_s=dt * int((fast & flags["force_checked"]).sum()),
        fast_force_unchecked_s=dt * int((fast & ~flags["force_checked"]).sum()),
        fast_no_contact_s=dt * int((fast & flags["no_contact"]).sum()),
        fast_impact_s=dt * int((fast & flags["impact_window"]).sum()),
    )
    return dict(source_counts=source_counts, windows=asdict(w), events=events, arms=arms, paired=paired)


def _case(job):
    meta, apath, bpath, checksum, cfg = job
    if meta["split"] not in ("development", "calibration"):
        raise ValueError("blind records excluded")
    q = load_arrays(_checked(apath, meta["cache_sha256"]))
    f = load_arrays(_checked(bpath, checksum))
    if (
        not all(np.array_equal(q[k], f[k]) for k in ("frame", "time", "dt", "valid"))
        or len(f["frame"]) != meta["samples"]
        or float(f["dt"]) != meta["dt"]
    ):
        raise ValueError("unpaired source timelines")
    return dict(**desc(meta), **analyze(f, q["hip"], cfg))


def _totals(records):
    """Values are already in seconds per take or integer event counts."""
    result = Counter()
    for row in records:
        result.update(row)
    return dict(result)


def aggregate(records):
    if len({(r["source"], r["parent_take"]) for r in records}) != len(records):
        raise ValueError("duplicate recording")
    for group, rows in strata(records, fields=("family", "difficulty", "rate")):
        base = dict(
            **group,
            takes=len(rows),
            fast_takes=sum(bool(r["events"]) for r in rows),
            source_counts=_totals(r["source_counts"] for r in rows),
        )
        for section, arms in (("arms", ARMS), ("paired", PAIRS)):
            for arm in arms:
                values = [r[section][arm] for r in rows]
                fields = {k: _totals(v[k] for v in values) for k in values[0]}
                yield dict(
                    **base,
                    section=section,
                    arm=arm,
                    against=PAIRS[arm] if section == "paired" else "native",
                    **fields,
                )


def _stencils():
    """Exact synthetic interval controls. Neither motion nor physical labels are implied."""
    n = 360
    dt = 1 / 120
    w = Windows.from_seconds(dt)
    ids = np.arange(n)
    native = (ids >= 45) & (ids < 285)
    # A blocked frame removes [j-75,j+46). An edge removes [j-75,j+45).
    for kind, expected in (
        ("clean", [(45, 285)]),
        ("frame", [(45, 75), (196, 285)]),
        ("cut", [(45, 105), (225, 285)]),
        ("level", [(45, 105), (225, 285)]),
        ("overlap", [(45, 75), (225, 285)]),
    ):
        bad = (ids == 150) & (kind in ("frame", "overlap"))
        edge = ids == 180
        f = dict(
            frame=ids,
            time=ids * dt,
            dt=dt,
            valid=np.ones(n, bool),
            plane=(ids >= 180).astype(float) * (kind == "level") * 0.18,
            cut_edges=edge & (kind in ("cut", "overlap")),
        )
        actual = center_mask(f, ~bad, w, constant_plane=True)
        _, cut, level = _cuts(f)
        reasons = dict(
            frame=exposure(native, bad, w),
            cut=_crosses(native, cut, w),
            level=_crosses(native, level, w),
        )
        direct = np.zeros(n, bool)
        for i in range(45, 285):
            a, b = i - 45, i + 76
            direct[i] = not (
                bad[a:b].any() or f["cut_edges"][a + 1 : b].any() or np.ptp(f["plane"][a:b]) > 0
            )
        if (
            list(ranges(actual)) != expected
            or not np.array_equal(actual, direct)
            or not np.array_equal(actual, native & ~np.logical_or.reduce(list(reasons.values())))
        ):
            raise AssertionError("independent stencil control failed")
        yield dict(
            kind="mask_control",
            case=kind,
            expected=expected,
            centers=int(actual.sum()),
            loss_sets_s=_histogram(reasons, native & ~actual, dt),
        )


def controls():
    yield from _stencils()
    for fps in RATES:
        for gap in (0, 1 / 15, 0.10):
            trace = gait(fps, gap)
            f = infer(trace, SceneConfig())
            result = analyze(f, _markers(trace).xyz[:, 0])
            yield dict(
                kind="synthetic_gait", case=trace.case, fps=fps, flight_frames=round(fps * gap), **result
            )


def run_study(out, *, run=None, tag=None, workers=1):
    if (run is None) != (tag is None) or not 1 <= workers <= 8:
        raise ValueError("specify both run and tag, 1-8 workers")
    jobs, receipt = ([], None) if run is None else _jobs(Path(run), tag)
    if run is not None and read(Path(run) / "scans" / tag / "params.json")["variant"] != "G+D+V":
        raise ValueError("expected A1 and G+D+V paired snapshot")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            scan=receipt,
            workers=workers,
            authority="diagnostic",
            approved_training_seconds=0,
            threshold_m_s=FAST_M_S,
            speed="risk_audit horizontal COM estimate, finite and strictly above threshold on valid A1 spans",
            missing="no speed label where velocity unavailable. Contact, impact and force checks require A1 pass. No ground truth or measured load",
            fixed="paired A1 G+D+V cache, non-test only. Fusion is the B arm on A1",
            groups=dict(
                A="A1 invalid or review",
                cut="A1 break",
                level="offset change",
                G="geometry or fit guard",
                policy="nonfoot",
                v4="documented subset",
                V="tracked or asset review",
                D="dynamic conflict",
            ),
            units="seconds of distinct nominal center slots per take or integer counts of contiguous fast runs",
            opportunity="native uses valid source clock and IDs before A1. Source edge, direct, window_only, kept partition fast",
            touch="full inclusive dependency [i-H-D,i+F+D] touches any fast frame. Center need not be fast",
            events="whole selected event, center in event, all event centers, any dependency touching event, or whole with +/-2s context",
            intersections="loss_sets_s are disjoint sets of window blockers. overlap_s repeats centers per contributing indicator",
            pairs=PAIRS,
            paired="D on vs off. phases_s and contacts_s each partition lost fast centers. Added includes bridging by flight",
            impulse="impact is the diagnostic neighborhood of a bracketed contact gap. Compatibility is not contact proof",
            all_conflicts_s="every D conflict within the same lost window bears the specified indicator",
            controls="five analytic dependency masks and 3.4 m/s synthetic gait with geometric contacts and analytic COM, force only",
        ),
    )
    records = list(parallel(_case, jobs, workers))
    grouped = list(aggregate(records))
    scripted = list(controls())
    lines(out / "controls.jsonl", scripted)
    lines(out / "by_take.jsonl", records)
    lines(out / "strata.jsonl", grouped)
    summary = dict(
        authority="diagnostic",
        approved_training_seconds=0,
        controls=len(scripted),
        takes=len(records),
        unavailable=len(receipt["unavailable"]) if receipt else 0,
        splits={
            g["split"]: dict(takes=g["takes"], fast_takes=g["fast_takes"], **g["source_counts"])
            for g in grouped
            if g["stratum"] == "all" and g["arm"] == "native"
        },
    )
    write(out / "summary.json", summary)
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--tag")
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    print(encode(run_study(**vars(cli.parse_args()))))
