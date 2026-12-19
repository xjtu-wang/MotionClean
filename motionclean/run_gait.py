"""Run gait study. All outcomes are counterfactual masks, never production exports.

M uses the same set of mass and segment models for an entire recording.
P reconstructs complete strides and separately checks every flight inside.
E distinguishes contradicted, ambiguous and supported interventions. Weak
candidates are retained in the review ledger, not silently promoted.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .gait_cycles import gate, impulse_ok, observed, streaks, strides, surface
from .gait_dynamics import MODELS, mass_tracks, norm, required, summary
from .gait_evidence import bounds, flight
from .run_confidence import SIGMA, timing, trajectory
from .run_flight import finite, gap_runs
from .run_joint import plan as replay
from .run_mechanics import DEFAULT, landmarks
from .run_phase import intervals, roll

ARMS = ("base", "M", "P", "MP", "E", "ME", "PE", "MPE")
SENSITIVITY = (
    "net",
    "air_only",
    "rhythm",
    "fit_only",
    "local_only",
    "no_reversal",
    "no_height",
    "two",
    "three",
    "all_models",
    "loose",
    "tight",
    "exact_foot",
    "all_phases",
    "strict_force",
)
VOTES = 4


@dataclass
class Study:
    masks: dict
    review: dict
    sweep: dict
    flags: dict
    periods: list
    flights: list
    parent: object
    model_masks: dict


def coverage(keep, opportunity, cuts):
    """Close only observed *whole* gaps with both flanks already present."""
    y = keep.copy()
    for _, a, b, _, cut in gap_runs(keep, cuts):
        if b > a and not cut and opportunity[a:b].all():
            y[a:b] = True
    return y


def fitted(cm, cs, cap, dt, *, position=0.003):
    """One batch per length. No sample outside [onset-1,next onset] is read."""
    grouped = defaultdict(list)
    for i, c in enumerate(cs):
        grouped[c.end - c.start].append(i)
    fit = [None] * len(cs)
    for n, ids in grouped.items():
        idx = np.array([cs[i].start for i in ids])
        sample = idx[:, None] + np.arange(-1, n + 1)
        q = required(cm[:, sample], dt)
        y = summary(q, cap[sample[:, 1:-1]] * 1.0, dt, position=position)
        for j, i in enumerate(ids):
            fit[i] = {k: w[:, j] for k, w in y.items()}
    return fit


def fit_mask(v, ratio=1.0):
    return (
        (v["force_peak"] <= 0.28 * ratio)
        & (v["force_rms"] <= 0.14 * ratio)
        & (v["corr_peak"] <= 7.5 * ratio)
        & (v["corr_rms"] <= 3 * ratio)
        & (v["impulse"] <= 0.07 * ratio)
        & (v["first_moment"] <= 0.07 * ratio)
        & (v["optimality"] < 0.001)
    )


def local_models(t, cm, parent, permitted):
    """Isolate the M change: both original onset hypotheses, same eligibility."""
    base = parent.masks["CJH"]
    vote = np.zeros((len(cm), len(base)), bool)
    feet = landmarks(t)
    dt = float(t.f["dt"])
    for e, row in zip(intervals(t), parent.events, strict=True):
        a, b = e.a, e.b
        if not row["prior"] or base[a:b].all() or not permitted[a - 1 : b + 1].all():
            continue
        side, _ = roll(t, feet, e, DEFAULT)
        cap, anchor, _, _ = timing(feet, e, side, dt)
        grid = np.where(anchor != 0, DEFAULT.load_cap, 0.0)
        for k, c in enumerate(cm[:, a - 1 : b + 1]):
            ok = trajectory(c, dt, grid, SIGMA)["passed"] and trajectory(c, dt, cap, SIGMA)["passed"]
            if k == 0 and ok != bool(row["CJ_pass"]):
                raise ValueError("fixed model replay disagrees")
            vote[k, a:b] = ok
    return vote


def _measure_air(t, cm, cs, cap, roll_mask):
    dt = float(t.f["dt"])
    blocked = {k: np.zeros((len(cm), len(t.keep)), bool) for k in ("load", "lift", "corner", "reversal")}
    missing = np.zeros(len(t.keep), bool)
    uncertain = missing.copy()
    risk = missing.copy()
    raw_conflict = missing.copy()
    rows = []
    seen = {}
    for cycle in cs:
        for p, n in cycle.steps:
            a, b = p.end, n.start
            if a == b or a in seen:
                continue
            q = required(cm[:, a - 1 : b + 1], dt)
            air = flight(a, b, q, t.low, cap)
            seen[a] = air
            for key in blocked:
                blocked[key][:, a:b] = getattr(air, key)[:, None]
            # A zero-height set can only support a new high-confidence
            # verdict through independent rolling-contact evidence.
            missing[a:b] = not air.high and not roll_mask[a:b].all()
            uncertain[a:b] = bool(air.high and not air.clear.all())
            risk[a:b] = bool(air.high and (air.load.all() or air.reversal.all()))
            raw_conflict[a:b] = bool(air.free and np.nanmax(air.unloaded) > 0.14)
            row = dict(
                start=a,
                end=b,
                frames=b - a,
                high=air.high,
                inner=air.interior,
                free=air.free,
                roll=int(roll_mask[a:b].sum()),
                min_mm=finite(np.min(t.low[a:b]), 1000),
                max_mm=finite(np.max(t.low[a:b]), 1000),
                nine_mm=finite(np.max(t.low_min[a:b]), 1000),
                votes=int(air.clear.sum()),
                unknown=int(missing[a]),
            )
            for k in ("vertical", "horizontal", "sustained", "inner", "peak", "alternating", "unloaded"):
                row[k + "_ref"] = finite(getattr(air, k)[0])
            for k in blocked:
                row[k] = int(getattr(air, k)[0])
            rows.append(row)
    return blocked, missing, uncertain, risk, raw_conflict, rows


def _run(t, parent, cm, permitted, anchors, cs, cap, rolling, *, sweep):
    base = parent.masks["CJH"]
    flags = surface(t, anchors)
    height = flags["change"] | flags["trend"] | flags["mismatch"] | flags["unstable"]
    dt = float(t.f["dt"])
    data = fitted(cm, cs, cap, dt)
    veto, no_high, disagree, high_risk, raw_conflict, flights = _measure_air(t, cm, cs, cap, rolling)
    no_reverse = veto["load"] | veto["corner"] | veto["lift"]
    local = ~(no_reverse | veto["reversal"])
    check = np.zeros((len(cm), len(base)), bool)
    relax = check.copy()
    strict = check.copy()
    seen = np.zeros_like(base)
    sensitivity = {k: np.zeros_like(base) for k in SENSITIVITY}
    names = tuple(("net", "air_only", "rhythm", "fit_only"))
    rows = []
    candidates = []
    for cycle, v in zip(cs, data, strict=True):
        a, b = cycle.start, cycle.end
        sl = slice(a, b)
        q = required(cm[:, a - 1 : b + 1], dt)
        net = impulse_ok(q[0], t.contact[sl])
        balance = np.mean(q, axis=1)
        duration = (b - a) * dt
        delta = abs(2 * cycle.middle.start - a - b) / (b - a)
        ok = net & (delta <= 0.25) & (balance[:, 2] >= 0.65) & (balance[:, 2] <= 1.35)
        good = ok & fit_mask(v)
        avail = ok & fit_mask(v, 1.5)
        exact = ok & fit_mask(v, 0.65)
        check[:, sl] |= good[:, None]
        relax[:, sl] |= avail[:, None]
        strict[:, sl] |= exact[:, None]
        seen[sl] = True
        heights = np.asarray([p.height for p in cycle.landings])
        if sweep:
            if net:
                sensitivity["net"][sl] = True
                for p, n in cycle.steps:
                    sensitivity["air_only"][p.end : n.start] = True
            if ok[0]:
                sensitivity["rhythm"][sl] = True
            if good[0]:
                sensitivity["fit_only"][sl] = True
            if good.sum() >= VOTES and (local[:, sl].all(1) & good).sum() >= VOTES:
                sensitivity["all_phases"][sl] = True
        candidates.append(bool(good.sum() >= VOTES))
        row = dict(
            start=a,
            lift=cycle.first.end,
            other=cycle.middle.start,
            other_lift=cycle.middle.end,
            end=b,
            last_end=cycle.last.end,
            side=cycle.first.side,
            duration=finite(duration),
            asymmetry=finite(delta),
            height_mm=finite(np.ptp(heights), 1000),
            height_known=int(np.isfinite(heights).all()),
            conflict=int(height[sl].sum()),
            before=int(base[sl].sum()),
            net=int(net),
            rhythm=int(ok[0]),
            mean_z=finite(balance[0, 2]),
            mean_xy=finite(norm(balance[0, :2])),
            ref_fit=int(good[0]),
            votes=int(good.sum()),
            loose=int(avail.sum()),
            tight=int(exact.sum()),
            free=int((cap[sl] == 0).sum()),
            weak=int(no_high[sl].sum()),
            local_bad=int((~local[0, sl]).sum()),
            **{k: finite(val[0]) for k, val in v.items()},
        )
        for i, name in enumerate(MODELS):
            row[name] = int(good[i])
        rows.append(row)
    count = streaks(cs, candidates)
    if sweep:
        for c, row, n in zip(cs, rows, count, strict=True):
            row["successive"] = int(n)
            if n >= 2:
                sensitivity["two"][c.start : c.end] = True
            if n >= 3:
                sensitivity["three"][c.start : c.end] = True
    single = local_models(t, cm, parent, permitted)
    frame = check & local & ~height
    votes = frame.sum(0)
    masks = {}
    review = {}
    # Report disagreements separately. In E, no missing foot evidence or
    # unresolved air-vs-stance assignment may automatically close a gap.
    deny = height | high_risk
    for name in ARMS:
        periodic = "P" in name
        pool = frame if periodic else single
        if name in ("base", "E"):
            added = np.zeros_like(base)
            options = np.zeros_like(base)
        else:
            added = pool.sum(0) >= VOTES if "M" in name else pool[0]
            options = (relax & ~veto["load"]).any(0) if periodic else single.any(0)
        retained = base
        if "E" in name:
            hazard = high_risk if "M" in name else veto["load"][0] | veto["reversal"][0]
            retained = base & ~(height | hazard)
            uncertain = disagree if "M" in name else ~local[0]
            added = added & ~(height | hazard | no_high | uncertain)
        # Prevent joining only a portion of an original break, including
        # when a height review has suppressed one of its original flanks.
        y = coverage(base, added & permitted, t.cuts) & ~(base & ~retained)
        if "E" in name:
            y = coverage(retained, (y & ~base), t.cuts)
        masks[name] = y
        broader = coverage(retained, (options | added) & permitted & ~deny, t.cuts)
        review[name] = broader & ~y
    if sweep:
        sensitivity["local_only"] = seen & local[0] & ~height
        sensitivity["no_reversal"] = (check & ~no_reverse).sum(0) >= VOTES
        sensitivity["no_height"] = (check & local).sum(0) >= VOTES
        sensitivity["all_models"] = frame.all(0)
        sensitivity["loose"] = (relax & local).sum(0) >= VOTES
        sensitivity["tight"] = (strict & local).sum(0) >= VOTES
        sensitivity["exact_foot"] = (votes >= VOTES) & (rolling | t.contact | (cap == 0))
        sensitivity["strict_force"] = (votes >= VOTES) & ~raw_conflict
        for key in ("two", "three", "all_phases"):
            sensitivity[key] &= votes >= VOTES
        for key, s in sensitivity.items():
            if key in names:
                sensitivity[key] = base | s
            else:
                avoid = high_risk if key == "no_height" else deny
                uncertain = disagree
                if key == "no_reversal":
                    avoid = height | veto["load"].all(0)
                    uncertain = no_reverse.any(0)
                sensitivity[key] = coverage(base & ~avoid, s & ~(avoid | no_high | uncertain), t.cuts)
    models = {k: coverage(base, frame[j], t.cuts) for j, k in enumerate(MODELS)}
    for mask in [*masks.values(), *sensitivity.values(), *models.values(), *review.values()]:
        if np.any(mask & ~base & ~permitted):
            raise ValueError("escaped the original gate, feet or cuts")
    flags.update(
        height=height,
        seen=seen,
        unassigned=no_high,
        disagree=disagree & local.any(0),
        rejected=~local.any(0),
        risk=high_risk,
        strict_force=raw_conflict,
        vote=votes,
        fit=check.sum(0),
        raw=local.sum(0),
        free=cap == 0,
        rolling=rolling,
    )
    for k, val in veto.items():
        flags[k] = val[0]
    return Study(masks, review, sensitivity if sweep else {}, flags, rows, flights, parent, models)


def plan(m, t, *, parent=None, sweep=True):
    if parent is None:
        parent = replay(m, t)
    if m.dt != float(t.f["dt"]) or len(m.frames) != len(t.side):
        raise ValueError("different sources or clocks")
    permitted = gate(t, parent)
    anchors = list(observed(t))
    cs = [
        c
        for c in strides(t, permitted, anchors)
        if c.start > 0 and not t.cuts[c.start] and permitted[c.start - 1]
    ]
    cap, rolling = bounds(t)
    return _run(t, parent, mass_tracks(m, t), permitted, anchors, cs, cap, rolling, sweep=sweep)


if __name__ == "__main__":
    from .run_gait_report import cli

    cli()
