"""Review-only LAFAN Run candidates. Invoke with python -m motionclean.run_dynamic.

No smoothing, retargeting, training export or changes to the default cleaner.
"""

import argparse
import json
from copy import copy
from pathlib import Path

import numpy as np

from .core import ranges
from .gait_speed import speed
from .gait_tolerance import DYNAMIC, LOCAL, Budget, Review, combined, persist
from .lafan import load, members
from .tolerance_controls import cases, control, replay
from .tolerance_study import STATS, stat, validate

# (local lower bound in mm, normalized residual peak). No integrated dose veto.
LEVELS = ((3, 0.65), (5, 1.0), (8, 1.3), (10, 1.5), (12, 1.6), (15, 2.0))
PROTECT = ("constant", "flat", "tensile", "low_load", "pair", "triplet", "proximity", "echo")


def repeated_load(low, contact, q, ids):
    """Flag two large demands separated by near-free fall in one unsupported interval."""
    mag = np.linalg.norm(q, axis=1)
    air = (low > 0.003 + 1e-9) & ~contact & np.isfinite(mag)
    veto = np.zeros_like(air)
    for a, b in ranges(air, cut_edges=np.r_[True, np.diff(ids) != 0]):
        peaks = np.flatnonzero(mag[a:b] > 1.6 + 1e-9)
        if len(peaks) >= 2 and (mag[a + peaks[0] : a + peaks[-1]] <= 0.14 + 1e-9).any():
            veto[a:b] = True
    return veto


def brief_veto(base, q, ids, dt, seconds):
    """Review whole gaps on the frozen parent clock. Never chain partial joins.

    Here the load bound is a limit on the magnitude of the original estimate,
    including inferred stance. It is not the cone residual in Budget.
    """
    if not (dt > 0 and seconds > 0 and np.isfinite([dt, seconds]).all()):
        raise ValueError("invalid time scale")
    cuts = np.r_[True, np.diff(ids) != 0]
    long = persist(~base, cuts, int(np.floor(seconds / dt + 1e-6)) + 1)
    shear = (np.linalg.norm(q[:, :2], axis=1) > 0.30) & (abs(q[:, 2]) < 0.14)
    sustained = persist(shear, cuts, max(3, round(0.08 / dt)))
    return long | sustained | ~(np.linalg.norm(q, axis=1) <= 2.0)


def terrain_pockets(terrain, cuts, dt):
    """Avoid new bridges on short islands between two observed level changes."""
    blocked = np.zeros_like(terrain)
    for a, b in ranges(~terrain, cut_edges=cuts):
        if (b - a) * dt < 1.0 and a and b < len(terrain) and terrain[a - 1] and terrain[b]:
            blocked[a:b] = True
    return blocked


def sliding_windows(xy, height, side, ids, dt, seconds=0.5, distance=0.08):
    """Diagnostic only. Both feet translate together throughout a low double stance.

    Test world positions of toes and estimated heels. No evidence crosses
    airborne samples, scene cuts, invalid inputs or reference level changes.
    """
    steps = max(1, round(seconds / dt))
    low = (side == 3) & (np.abs(height) <= 0.020).all(axis=1)
    out = np.zeros_like(low)
    for a, b in ranges(low, cut_edges=np.r_[True, np.diff(ids) != 0]):
        if b - a <= steps:
            continue
        delta = xy[a + steps : b] - xy[a : b - steps]
        mean = delta.mean(axis=1)
        length = np.linalg.norm(delta, axis=2)
        cosine = np.sum(delta * mean[:, None, :], axis=2) / np.maximum(
            1e-10, length * np.linalg.norm(mean, axis=1)[:, None]
        )
        active = ((length > distance) & (cosine > 0.95)).all(axis=1)
        for i, j in ranges(active):
            out[a + i : a + j + steps] = True
    return out


def jump_review(review, gate, keep):
    """Separate, optional two-foot jump diagnostic. Requires original scene gate."""
    t, dt = review.t, review.dt
    f = review.field(10)
    count = max(2, int(np.ceil(0.08 / dt)))
    ok = review.safety & gate & ~review.fixed
    out = keep.copy()
    for a, b in ranges(~keep, cut_edges=t.cuts):
        if a < count or b + count > len(out) or not (0.18 <= (b - a) * dt <= 0.80):
            continue
        left, right = a - count, b + count
        if f.ids[left] != f.ids[right - 1] or not ok[left:right].all() or t.contact[a:b].any():
            continue
        anchors = np.r_[left:a, b:right]
        if not (keep[a - 1] and keep[b] and (t.side[anchors] == 3).all()):
            continue
        if np.max(np.abs(np.minimum(t.z[anchors, :2], t.z[anchors, 2:]))) > 0.003 + 1e-9:
            continue
        elevated = np.flatnonzero(t.low[a:b] > 0.003) + a
        if len(elevated) * dt < 0.15 or np.any(np.diff(elevated) != 1) or max(t.low[a:b]) < 0.055:
            continue
        if t.low[a:b].min() < -0.003 or not (f.residual[a:b] <= 0.5).all():
            continue
        if not (np.linalg.norm(f.q[elevated[1:-1]], axis=1) <= 0.14).all():
            continue
        out[a:b] = True
    return out


def proposals(review):
    """Keep all original protections on source integrity, location and props.

    Apply every flag within a candidate interval. No partial joins or bootstrapping.
    Local thresholds describe rejection tests, not a feasible full-body solution.
    """
    guard = np.logical_or.reduce([review.pre[k] for k in PROTECT])
    f = review.field(10)
    guard |= repeated_load(review.t.low, review.t.contact, f.q, f.ids)
    y = {"incomplete": review.current}
    for mm, peak in LEVELS:
        veto = review.detect(Budget(mm, 10, peak, 0))
        y[f"M{mm}"] = review.reopen(guard | veto)
    y["R12"] = review.reopen(guard | review.pre["alternating"] | review.detect(Budget(12, 10, 1.6, 0)))
    # Only the six weak pattern screens become advisory for short gaps.
    strict = review.pre["constant"] | review.pre["tensile"]
    strict |= repeated_load(review.t.low, review.t.contact, f.q, f.ids)
    strict |= review.detect(Budget(12, 10, 1.6, 0))
    strict |= terrain_pockets(review.pre["terrain"], review.t.cuts, review.dt)
    for ms in (150, 200, 250, 300, 400, 600):
        veto = brief_veto(review.current, f.q, f.ids, review.dt, ms / 1000)
        y[f"W{ms}"] = y["M12"] | review.reopen(strict | veto)
    y["no_force_screen"] = review.reopen(np.zeros(review.n, bool))
    validate(review.t, y)
    return y


def release_cycle(review, permitted, previous):
    """Substitute frame-level scene eligibility for cycle coverage only.

    Rebuild both closure stages on their frozen parents. Also check the
    reintroduced CJH samples, which bypass the second-stage outside flag.
    """
    if permitted.shape != previous.shape or permitted.dtype != bool:
        raise ValueError("expected one scene decision per frame")
    candidate = copy(review)
    late = dict(review.fresh, outside=~permitted)
    candidate.unrestricted = review.refit(review.fixed, combined(late, review.n, LOCAL))
    tentative = proposals(candidate)["W300"]
    pocket = terrain_pockets(review.pre["terrain"], review.t.cuts, review.dt)
    deny = ~tentative | ~permitted | pocket
    return previous | review.connect(np.zeros_like(previous), deny)


def stance_pair(t, f, minimum=0.5):
    # Both samples must share a foot, a plane and a clock. No hand/knee support.
    foot = np.where((t.side >= 1) & (t.side <= 3), t.side, 0)
    valid = (t.low >= -0.020) & (t.low <= 0.015) & (f.q[:, 2] >= minimum)
    edge = valid[:-1] & valid[1:] & (f.ids[:-1] == f.ids[1:])
    edge &= (foot[:-1] & foot[1:]) != 0
    return np.r_[False, edge] | np.r_[edge, False]


def landing_trials(r, permitted, previous):
    """Compare short landing reviews on the same frozen gaps. No direct gap interpolation."""
    from .gait_tolerance import measures

    t = r.t
    f = r.field(10)
    good = stance_pair(t, f)
    raised = measures(t, 10, extra_near=good)
    ids = f.ids
    cut = np.r_[True, np.diff(ids) != 0]
    q = f.q
    mag = np.linalg.norm(q, axis=1)
    cap = np.where(good, 4.0, 2.0)
    shear = (np.linalg.norm(q[:, :2], axis=1) > 0.30) & (abs(q[:, 2]) < 0.14)
    deny = ~permitted | terrain_pockets(r.pre["terrain"], t.cuts, r.dt)
    deny |= r.pre["constant"] | r.pre["tensile"] | repeated_load(t.low, t.contact, q, ids)
    deny |= persist(shear, cut, max(3, round(0.08 / r.dt))) | ~(mag <= cap)
    late = combined(dict(r.fresh, outside=~permitted), r.n, LOCAL)
    # Only reconsider a short low-load airborne interval. No standing exemptions.
    rigid = r.pre["rigid"]
    clear = (t.low > 0.010) & ~t.contact & (mag <= 0.65) & (abs(q[:, 2]) <= 0.35)
    soft = rigid & clear & ~persist(rigid, cut, int(0.15 / r.dt) + 1)
    fixed = combined(dict(r.pre, rigid=rigid & ~soft), r.n, DYNAMIC | {"unanchored"})
    out = {}
    for name, seconds, field, peak, pre in [
        ("land", 0.4, f, 1.6, r.fixed),
        ("support", 0.4, raised, 1.6, r.fixed),
        ("burst", 0.4, raised, 1.85, r.fixed),
        ("stride", 0.4, raised, 1.85, fixed),
        ("longer", 0.6, raised, 1.85, fixed),
    ]:
        too_long = persist(~r.current, cut, int(np.floor(seconds / r.dt + 1e-6)) + 1)
        reject = deny | too_long | ~(field.centre_mm <= 12 + 1e-8) | ~(field.residual <= peak + 1e-9)
        allowed = r.refit(pre, late) & r.safety
        out[name] = previous | r.connect(np.zeros(r.n, bool), reject | ~allowed)
    return out


def scene_permission(m, review):
    from types import SimpleNamespace

    from .gait_cycles import gate
    from .run_flight import trace
    from .run_levels import witnesses

    full = trace(m)
    np.testing.assert_array_equal(full.cuts, review.t.cuts)
    np.testing.assert_allclose(full.f["plane"], review.t.f["plane"], equal_nan=True)
    return gate(full, SimpleNamespace(flags=witnesses(m, full)))


def excursions(x, valid, cuts, dt):
    """Find non-overlapping 0.6 s events per class, independent of all filter decisions."""
    k = round(0.3 / dt)
    ids = np.cumsum(cuts | ~valid)
    intact = valid[: -2 * k] & (ids[: -2 * k] == ids[2 * k :])
    velocity = (x[k:] - x[:-k]) / (dt * k)
    u, v = velocity[:-k], velocity[k:]
    a, b = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    angle = np.degrees(np.arccos(np.clip(np.sum(u * v, axis=1) / np.maximum(1e-8, a * b), -1, 1)))
    change = abs(a - b)
    result = {}
    for label, score, mask in [
        ("turn", angle, (a >= 1) & (b >= 1) & (angle >= 60)),
        ("speed_change", change, change >= 1.5),
    ]:
        chosen = []
        for j in sorted(np.flatnonzero(intact & mask), key=lambda i: -score[i]):
            if all(abs(i - j) > 2 * k for i in chosen):
                chosen.append(int(j))
        result[label] = [(i, i + 2 * k + 1) for i in sorted(chosen)]
    return result


def evaluate(m, target=None, *, jumps=False, independent=False):
    t, d = replay(m)
    review = Review(t, d)
    masks = proposals(review)
    if independent:
        allowed = scene_permission(m, review)
        masks["free"] = release_cycle(review, allowed, masks["W300"])
        masks.update(landing_trials(review, allowed, masks["free"]))
        validate(t, masks)
    if jumps:
        from .run_flight import trace

        full = trace(m)
        np.testing.assert_array_equal(full.cuts, t.cuts)
        masks["jump"] = jump_review(review, full.schedule.gate, masks["W300"])
        validate(t, masks)
    valid = t.f["valid"] & (t.f["quality"] == 0)
    xy = m.xyz[:, 0, :2]
    band = speed(xy, valid, t.cuts, m.dt) >= 2
    events = excursions(xy, valid, t.cuts, m.dt) if target is None else {}
    result = {}
    for name, y in masks.items():
        row = dict(
            zip(STATS, stat(y, t.cuts, m.dt, band, masks["incomplete"], closed=True), strict=True)
        )
        if target is None:
            row["intervals"] = [(int(a), int(b)) for a, b in ranges(y, cut_edges=t.cuts)]
            for key, windows in events.items():
                row[key] = sum(int(y[a:b].all()) for a, b in windows)
        else:
            row.update(
                whole=bool(y[target].all()),
                hits=int(y[target].sum()),
                added_target=int((y & ~masks["incomplete"] & target).sum()),
            )
        result[name] = row
    return dict(events=events, variants=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--archive", type=Path)
    g.add_argument("--controls", action="store_true")
    p.add_argument("--jumps", action="store_true", help="Also probe separate two-foot jumps")
    p.add_argument(
        "--independent",
        action="store_true",
        help="Remove cycle requirement and check scene evidence independently",
    )
    args = p.parse_args()
    if args.controls:
        for spec in cases():
            m, zone, meta = control(spec)
            print(
                json.dumps(
                    dict(
                        case=spec,
                        details=meta,
                        frames=int(zone.sum()),
                        **evaluate(m, zone, jumps=args.jumps, independent=args.independent),
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
    else:
        files = members(args.archive)
        for take in sorted(files):
            if take.startswith("run"):
                m, _ = load(args.archive, files[take])
                print(
                    json.dumps(
                        dict(
                            take=take,
                            sha256=m.sha256,
                            **evaluate(m, jumps=args.jumps, independent=args.independent),
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
