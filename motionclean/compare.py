"""Common duration and event accounting for the documented and v3 baselines.

The reference consists of source samples, not exported clips. A cut protects both
sides, an invalid pose also consumes the pose itself. Review is charged only once.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .build_views import Windows, center_mask
from .core import ranges, stable_seed
from .evaluate import center_cost, event_metrics, match_events
from .rawclean import layers


def window_cost(
    q, *, invalid, review, cuts, extra=None, constant_plane=False, min_seconds=1.0, windows=None
):
    """Disjoint costs in fixed order: direct, review, policy, length, protection.

    Also include centers before the length filter, and separate the marginal
    effect on centers of boundaries as opposed to removed observations.
    """
    n = len(q["frame"])
    dt = float(q["dt"])
    windows = windows or Windows.from_seconds(dt)
    native = np.asarray(q.get("valid", np.ones(n, bool)), bool)
    invalid = native & np.asarray(invalid, bool)
    review = native & ~invalid & np.asarray(review, bool)
    allowed = native & ~invalid & ~review
    if extra is None:
        extra = np.zeros(n, bool)
    policy = allowed & extra
    allowed &= ~policy
    data = {**q, "cut_edges": cuts}
    if constant_plane:
        from .build_views import _level_ranges

        pieces = _level_ranges(allowed, data)
    else:
        pieces = ranges(allowed, q["frame"], q["time"], dt, cuts)
    short = np.zeros(n, bool)
    no_center = 0
    fragments = 0
    for a, b in pieces:
        fragments += 1
        if (b - a) * dt < min_seconds - 1e-9:
            short[a:b] = True
        elif windows.centers(a, b) is None:
            no_center += b - a
    centers = center_mask(data, allowed, windows, constant_plane=constant_plane)
    legacy = center_mask(data, allowed & ~short, windows, constant_plane=constant_plane)
    before = center_mask({**q, "cut_edges": None}, allowed, windows)
    base = center_mask({**q, "cut_edges": None}, native, windows)
    return dict(
        source_s=n * dt,
        native_invalid_s=(~native).sum() * dt,
        direct_s=invalid.sum() * dt,
        review_s=review.sum() * dt,
        policy_s=policy.sum() * dt,
        short_s=short.sum() * dt,
        kept_s=allowed.sum() * dt,
        after_1s_s=(allowed & ~short).sum() * dt,
        fragments=fragments,
        long_no_center_s=no_center * dt,
        base_center_s=base.sum() * dt,
        segment_guard_s=(allowed.sum() - before.sum()) * dt,
        cut_or_level_guard_s=(before.sum() - centers.sum()) * dt,
        center_s=centers.sum() * dt,
        after_1s_center_s=legacy.sum() * dt,
    )


def events_cost(m, events, windows=None):
    mask, cut = layers(m.frames, events)
    q = dict(frame=m.frames, time=m.time, dt=m.dt, valid=m.valid)
    return dict(
        **window_cost(q, invalid=mask == 2, review=mask == 1, cuts=cut, windows=windows),
        invalid_n=int((mask == 2).sum()),
        review_n=int((mask == 1).sum()),
        cuts=int(cut.sum()),
        hints=sum(e["action"] == "hint" for e in events),
        alerts=len(clusters([e for e in events if e["action"] != "hint"])),
    )


def clusters(events):
    """Peak clusters are only used for time-only scoring, never for excluding centers."""
    merged = []
    for e in sorted(events, key=lambda r: (r["start"], r["end"])):
        if merged and e["start"] < merged[-1]["end"]:
            last = merged[-1]
            if last["score"] < e["score"]:
                last.update(peak=e["peak"], score=e["score"])
            last["end"] = max(last["end"], e["end"])
        else:
            merged.append(e.copy())
    return merged


def _cause(label, e):
    kind = label["kind"]
    reason = e["reason"]
    if kind.startswith("drop"):
        return reason == "missing_frames"
    if kind.startswith("hidden"):
        return reason in ("suspected_skip", "cross_region_rate_change")
    if kind.startswith("fill"):
        return reason == "interpolation_signature"
    if kind.startswith("freeze") or kind == "local_freeze":
        return reason in ("freeze_catchup", "identical_channels", "identical_human_pose")
    if kind == "drift":
        return reason == "slow_drift_or_slope"
    if kind == "step":
        return reason in ("synchronous_step", "step_m")
    if kind == "pulse":
        return reason in ("synchronous_pulse", "return_m", "paired_root_residual")
    if kind == "jitter":
        return reason == "direction_reversals"
    if kind == "twist":
        return reason == "compensating_chain"
    if kind in ("wrist", "knee"):
        return reason in ("return_rad", "local_rotation")
    return False


def _part(label, e):
    part = label["part"]
    parts = e["part"].split(",")
    if part == "all":
        return bool(set(parts).intersection({"all", "whole_body", "root", "height", "Pelvis", "Hips"}))
    return part in parts


def event_score(m, key, events, prior=(), *, tolerance=0.05, iou=0.50, windows=None):
    """Exactly one intervention per copy. Never merge events when counting protected centers."""
    label = [key] if key is not None else []
    limits = int(m.frames[0]), int(m.frames[-1]) + 1
    w = windows or Windows.from_seconds(m.dt)
    guard = w.future + w.derivative, w.history + w.derivative
    active = [e for e in events if e["action"] != "hint"]
    direct = [e for e in active if e["action"] != "review"]
    pre = [e for e in prior if e["action"] != "hint"]
    alarms = clusters(active)
    out = event_metrics(label, alarms, limits, m.dt, guard, tolerance, iou)
    raw = event_metrics(label, alarms, limits, m.dt, (0, 0), tolerance, iou)
    out.update(center_cost(label, active, limits, guard))
    out.update(raw_missed_s=raw["missed_s"], raw_normal_loss_s=raw["normal_lost_s"])
    centers = center_cost(label, direct, limits, guard)
    out.update(
        direct_excess=centers["excess_lost_centers"],
        direct_unsafe=centers["unsafe_centers"],
        review_cost_centers=centers["usable_centers"] - out["usable_centers"],
    )
    prior_hit = int(bool(match_events(label, clusters(pre), m.dt, tolerance, iou)))

    def hit(f):
        return int(bool(match_events(label, [e for e in active if f(e)], m.dt, tolerance, iou)))

    out.update(
        prior_hit=prior_hit,
        new_hit=int(out["matches"] and not prior_hit),
        same_part=hit(lambda e: _part(key, e)) if key else 0,
        same_cause=hit(lambda e: _cause(key, e)) if key else 0,
        same_action=hit(lambda e: key["action"] == e["action"]) if key else 0,
        strict=hit(lambda e: _cause(key, e) and _part(key, e) and key["action"] == e["action"])
        if key
        else 0,
        exact=hit(
            lambda e: (
                e["start"] == key["start"] and e["end"] == key["end"] and e["action"] == key["action"]
            )
        )
        if key
        else 0,
        direct_matches=len(match_events(label, clusters(direct), m.dt, tolerance, iou)),
        guarded_leak_s=out.pop("missed_s"),
        guarded_proxy_lost_s=out.pop("normal_lost_s"),
    )
    return out


def paired_ci(pairs, seed, n=2000):
    """Cluster paired deltas by original take before resampling, never by frame."""
    values = np.array(list(pairs), dtype=float)
    if not len(values):
        return dict(n=0, delta=None, lo=None, hi=None)
    if not np.isfinite(values).all():
        raise ValueError("unpaired or invalid input")
    point = values.mean(axis=0)
    if len(values) < 2:
        return dict(n=1, delta=point, lo=None, hi=None)
    rng = np.random.default_rng(seed)
    estimates = rng.integers(0, len(values), (n, len(values)))
    resampled = values[estimates].mean(axis=1)
    lo, hi = np.quantile(resampled, [0.025, 0.975], axis=0)
    return dict(n=len(values), delta=point, lo=lo, hi=hi)


def strata(rows, *, fields=("family", "difficulty", "rate", "source")):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["split"], "all", "all"].append(row)
        for field in fields:
            buckets[row["split"], field, str(row[field])].append(row)
    for key, group in sorted(buckets.items()):
        yield dict(split=key[0], stratum=key[1], group=key[2], seed=stable_seed(key, 20261219)), group
