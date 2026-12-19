"""Disjoint evidence about baseline frames and possible gap closures.

Each test is applied at its source sample. A new bridge can never be used
as a prerequisite for another bridge. All results are research decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import ranges
from .gait_dynamics import norm, required
from .gait_local import around, repeated
from .run_flight import gap_runs


class Closures:
    """An independent, vectorized form of whole-gap admission.

    For a proposed [a,b), both original flanks and *all* intervening
    samples must survive. A removed original flank cannot be proposed again.
    """

    def __init__(self, base, cuts):
        self.base = np.array(base, bool)
        self.cuts = np.asarray(cuts, bool)
        edges = [(a, b) for _, a, b, _, cut in gap_runs(base, cuts) if not cut and b > a]
        self.a, self.b = np.array(edges, dtype=int).reshape(-1, 2).T

    def __call__(self, blocked, excluded):
        if blocked.shape != self.base.shape or excluded.shape != self.base.shape:
            raise ValueError("wrong source")
        deny = np.r_[0, np.cumsum(blocked)]
        stop = np.r_[0, np.cumsum(excluded)]
        join = (deny[self.b + 1] == deny[self.a - 1]) & (stop[self.b] == stop[self.a])
        delta = np.zeros(len(self.base), int)
        delta[self.a[join]] = 1
        delta[self.b[join]] = -1
        return (np.cumsum(delta) > 0) | (self.base & ~blocked)


def combined(flags, n, omit=()):
    out = np.zeros(n, bool)
    for key, active in flags.items():
        if key not in omit:
            if active.shape != (n,) or active.dtype != bool:
                raise ValueError("invalid flag " + key)
            out |= active
    return out


@dataclass
class Decisions:
    initial: dict
    fresh: dict
    scores: dict
    masks: dict
    diagnostic: dict


def observe(t):
    """A geometric low flight can straddle inferred contacts.

    Three-point force estimates at i are only read where i-1:i+2 is intact.
    Clearance and load are examined *before* cutting the trace by inferred
    contact. Consecutive samples of one sign cannot cancel across a cycle.
    """
    n = len(t.keep)
    dt = float(t.f["dt"])
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(t.com).all(1)
    q = np.full((n, 3), np.nan)
    flags = {
        k: np.zeros(n, bool)
        for k in (
            "air",
            "high",
            "support",
            "buried",
            "shallow",
            "lifted",
            "tangent",
            "under",
            "flat",
            "oscillating",
            "unknown",
            "coherent",
        )
    }
    dwell = max(2, int(np.ceil(0.04999 / dt)))
    for a, b in ranges(valid, cut_edges=t.cuts):
        if b - a < 3:
            continue
        sl = slice(a + 1, b - 1)
        acc = required(t.com[a:b], dt)
        q[sl] = acc
        h = t.low[sl]
        z = acc[:, 2]
        observed = np.isfinite(h)
        vacant = ~t.contact[sl]
        raised = (h > 0.002) & observed
        for start, end in ranges(raised):
            ix = slice(start, end)
            if end - start < dwell or not vacant[ix].any():
                continue
            u = z[ix]
            alt = np.abs(u - 1.0) <= 0.14
            for key, active in (("flat", alt), ("air", u > 0.18), ("air", -u > 0.18)):
                mask = repeated(active, dwell)
                for p, r in ranges(mask):
                    if not vacant[start + p : start + r].any():
                        continue
                    flags[key][a + 1 + start + p : a + 1 + start + r] = True
            # A secondary test for smooth vertical offsets on either
            # side of a short unobserved contact. Do not infer a load
            # simply because an earlier frame touched the ground.
            for sign in (-1, 1):
                diff = np.abs(np.diff(u))
                same = sign * u > 0.14
                pairs = (diff < 0.08) & same[:-1] & same[1:]
                marker = np.r_[False, pairs] | np.r_[pairs, False]
                if (marker & vacant[ix]).any():
                    flags["coherent"][a + 1 + start : a + 1 + end] |= marker
            if min(h[ix]) > 0.010:
                flags["high"][a + 1 + start : a + 1 + end] = True
        flags["lifted"][sl] = repeated((h > 0.002) & (np.abs(z - 1.0) < 0.14), dwell)
        flags["oscillating"][sl] = repeated(raised & (np.abs(z) < 0.14) & (norm(acc[:, :2]) > 0.14), 2)
        # Large negative distance describes inconsistent geometry, not
        # evidence of ground contact. Also record tighter stress bounds.
        flags["buried"][sl] = repeated(h < -0.020, dwell) | (h < -0.030)
        flags["under"][sl] = h < -0.020
        flags["shallow"][sl] = repeated(h < -0.015, dwell)
        flags["tangent"][sl] = norm(acc[:, :2]) > 0.6 * np.maximum(z, 0) + 0.14
        flags["unknown"][sl] = ~np.isfinite(t.z[sl]).all(1)
        flags["support"][sl] = (h >= -0.020) & (h <= 0.003)
    return q, flags


def transfers(t, s, q):
    """Evidence for contacts within the nominal calibration tolerance.

    These rules only apply to the extra near-surface opportunities without
    an observed high sample. They do not validate a force at a heel.
    """
    good = {
        k: np.zeros(len(t.keep), bool)
        for k in (
            "low",
            "some",
            "range",
            "bounded",
            "spin",
            "strict",
            "close",
            "clean",
            "possible",
            "near",
        )
    }
    eligible = (t.f["quality"] == 0) & t.f["valid"] & ~t.contact
    for a, b in ranges(eligible, cut_edges=t.cuts):
        sl = slice(a, b)
        if not s.flags["unassigned"][sl].any():
            continue
        if not a or b == len(t.keep) or t.cuts[a] or t.cuts[b]:
            continue
        h = t.low[sl]
        u = q[sl]
        v = u[:, 2]
        if not np.isfinite(u).all() or not np.isfinite(t.z[sl]).all():
            continue
        if not np.all((h >= -0.020) & (h <= 0.010)):
            continue
        low = h <= 0.003
        bounded = (v > -0.45) & (v < 0.62)
        small = np.abs(v) <= 0.14
        free = norm(u) <= 0.14
        rolling = s.flags["rolling"][sl]
        good["low"][sl] = low.all()
        good["some"][sl] = small.any()
        good["range"][sl] = (low | bounded).all()
        good["bounded"][sl] = (low | small).all()
        good["spin"][sl] = (low | free).all()
        good["strict"][sl] = (low | rolling).all()
        good["possible"][sl] = (low | bounded).all() and (low | small).any()
        good["near"][sl] = (low | bounded).all() and (rolling | low | free).any()
        good["clean"][sl] = (low | (np.abs(v) < 0.35)).all()
        good["close"][sl] = (h <= 0.005).all()
    return good


def slopes(t):
    """World height change per metre, estimated separately on both feet."""
    from .gait_guard import foot_stops
    from .virtual_foot import foot_ids

    score = np.zeros(len(t.keep))
    dt = float(t.f["dt"])
    stops = foot_stops(t)
    ids = foot_ids(t.f)
    pos = np.array([np.median(t.f["sites"][p.start : p.end, ids[p.side - 1], :2], 0) for p in stops])
    for i in range(len(stops) - 5):
        six = stops[i : i + 6]
        if any(p.side == u.side or not -1 <= u.start - p.end <= 0.5 / dt for p, u in zip(six, six[1:])):
            continue
        a, b = six[0].start, six[-1].end
        if t.f["cut_edges"][a + 1 : b].any() or not t.f["valid"][a:b].all() or t.f["quality"][a:b].any():
            continue
        dh = np.diff(np.array([p.height for p in six]).reshape(3, 2), axis=0)
        if not (np.all(dh > 0.004) or np.all(dh < -0.004)) or np.min(np.abs(dh.sum(0))) <= 0.011:
            continue
        xy = pos[i : i + 6].reshape(3, 2, 2)
        distance = norm(np.diff(xy, axis=0)).sum(0)
        ratio = np.max(abs(dh.sum(0)) / np.maximum(0.01, distance))
        score[a:b] = np.maximum(score[a:b], ratio)
    return score


def excursions(t, q):
    """Examine every clearance interval before inferring a contact side.

    Differentiate several kinds of uncertainty. Peak counting is independent
    of the sign, axis, signed mean and the model that fitted the stride.
    An apparent launch/landing sample alone may straddle a real impulse.
    """
    keys = (
        "uniform",
        "pulses",
        "interior",
        "both",
        "isolated",
        "strong",
        "weak",
        "elevated",
        "low_power",
        "edge",
        "inner",
    )
    out = {k: np.zeros(len(q), bool) for k in keys}
    dt = t.f["dt"]
    dwell = max(2, int(np.ceil(0.04999 / dt)))
    active = (t.low > 0.002) & np.isfinite(q).all(1)
    for a, b in ranges(active, cut_edges=t.cuts):
        if b - a < 2:
            continue
        h = t.low[a:b]
        c = t.contact[a:b]
        f = q[a:b]
        z = f[:, 2]
        amp = norm(f)
        m = slice(a, b)
        clear = (h > 0.010) & ~c
        if b - a >= dwell and (~c).any():
            # Verify liftoff on either side even when the proposed contact
            # schedule retained a flank of this small excursion.
            direction = (z > 0.18).all() or (z < -0.18).all()
            smooth = np.ptp(z) < 0.24 or np.ptp(h) < 0.004
            out["uniform"][m] = direction and smooth
            out["low_power"][m] = direction
        for i, j in ranges(clear):
            peak = amp[i:j]
            sl = slice(a + i, a + j)
            if len(peak) < 2:
                continue
            if (peak > 0.28).sum() >= 2:
                out["both"][sl] = True
                if (peak[1:-1] > 0.28).any():
                    out["interior"][sl] = True
            if (peak > 0.45).sum() >= 2:
                out["strong"][sl] = True
            if len(peak) > 2 and np.max(peak[1:-1]) > 0.5:
                out["isolated"][sl] = True
            if np.min(peak) > 0.18:
                out["weak"][sl] = True
            # One unreliable sampling cell at either edge is kept apart
            # from forces in the interior. A large alternating sequence
            # raises a warning even with a zero integrated impulse.
            supported = (z[i:j] >= 0) & (norm(f[i:j, :2]) <= 0.6 * z[i:j] + 0.14)
            impulse = (peak > 0.28) & ~supported
            if impulse.sum() >= 2:
                out["edge"][sl] = True
            above = t.low_min[a + i : a + j] > 0.002
            if (above & (peak > 0.28)).sum() >= 2:
                out["elevated"][sl] = True
            if len(peak) > 2 and (peak[1:-1] > 0.28).any():
                out["inner"][sl] = True
            if (
                ((peak > 0.28).sum() >= 2 and (peak[1:-1] > 0.28).any())
                or np.min(peak) > 0.18
                or impulse.sum() >= 2
            ):
                out["pulses"][sl] = True
    return out


def shape_checks(t, q):
    """Peak and curvature checks at multiple distances from the plane.

    The adjacent stencil of an endpoint can include unresolved support.
    An internal peak has both neighboring samples above a nominal clearance.
    Check separated impulses even when the intermediate sample is quiet.
    """
    keys = (
        "impulse",
        "burst",
        "clear",
        "multi",
        "deep",
        "quiet",
        "outer",
        "constant",
        "erratic",
        "adverse",
    )
    out = {k: np.zeros(len(q), bool) for k in keys}
    n = int(max(2, np.ceil(0.04999 / t.f["dt"])))
    ready = np.isfinite(q).all(1) & np.isfinite(t.low)
    for a, b in ranges(ready & (t.low > 0.002), cut_edges=t.cuts):
        sl = slice(a, b)
        u = q[sl]
        z = u[:, 2]
        amp = norm(u)
        if t.contact[sl].all():
            continue
        good = t.low[sl] > 0.010
        high = (t.low_min[sl] > 0.002) & good
        center = good & np.r_[False, good[:-1]] & np.r_[good[1:], False]
        # Do not let mixed boundary cells dilute an entirely unsupported
        # middle. Assess signal magnitude as well as vector cancellation.
        free = good & ~t.contact[sl]
        raised = norm(u[:, :2])
        out["impulse"][sl] = bool((center & (amp > 0.50)).any())
        out["clear"][sl] = bool((high & (amp > 0.28)).sum() >= 2)
        out["multi"][sl] = bool((free & (amp > 0.28)).sum() >= 2)
        out["deep"][sl] = bool((high & (amp > 0.28)).any())
        out["outer"][sl] = bool((free & (amp > 0.50)).sum() >= 2)
        if not free.any():
            continue
        # Compare neighboring loads of a low-normal-force pulse in 3-D.
        hot = (amp > 0.18) & free
        contrast = (amp < 0.14) & free
        out["burst"][sl] = bool((hot.sum() >= 2 and contrast.any() and (hot & center).any()))
        out["quiet"][sl] = bool((hot.sum() >= 2 and contrast.any()))
        out["adverse"][sl] = bool((free & (raised > 0.6 * np.maximum(z, 0) + 0.14)).sum() >= 2)
        if free.sum() >= n:
            force = amp[free]
            out["constant"][sl] = bool(force.min() > 0.14 and np.ptp(force) < 0.10)
            out["erratic"][sl] = bool(force.min() > 0.18 and np.max(raised[free]) > 0.14)
    return out


def decide(t, s, w, *, grade=None):
    """Factorize gates for exact leave-one-out and joint costs.

    Initial applies to any kept sample including the CJH comparator.
    Fresh applies only to a previously missing source frame.
    """
    original = s.masks["base"]
    n = len(original)
    bridge = Closures(original, t.cuts)
    q, obs = observe(t)
    near = transfers(t, s, q)
    if grade is None:
        grade = slopes(t)
    f = s.flags
    base_flags = dict(
        terrain=w["level"],
        heel=w["heel"],
        ankle=w["missing"],
        incline=w["rising"],
        blind=w["blind"],
        stationary=w["steady"],
        pair=around(t, w["pair"]),
        bias=around(t, w["bias"]),
        spin=around(t, w["spin"]),
        coherent=around(t, w["coherent"]),
        phase=around(t, w["phase"]),
    )
    late = dict(
        risk=f["risk"],
        single=w["single"],
        weight=w["weight"],
        unassigned=f["unassigned"],
        outside=~f["seen"],
        fit=f["seen"] & ~w["union_fit"],
    )
    masks = {"base": original.copy()}

    def put(name, pre, post):
        masks[name] = bridge(combined(pre, n), combined(post, n))

    put("phase", base_flags, late)
    put("phase_direct", base_flags, {k: late[k] for k in ("outside", "fit", "unassigned")})
    put("phase_near", base_flags, {k: y for k, y in late.items() if k != "unassigned"})

    # Drift of a few millimetres per metre remains an explicit ambiguity.
    # Reproduce the rate-blind check alongside the rate-screened version.
    stance = dict(base_flags, buried=obs["buried"], low_load=obs["air"] | obs["coherent"])
    stance["incline"] = w["rising"] & (grade >= 0.005)
    evidence = dict(late, unassigned=f["unassigned"] & ~near["range"])
    put("resolved", stance, evidence)
    for name, allow in near.items():
        put("near_" + name, stance, dict(late, unassigned=f["unassigned"] & ~allow))
    put("no_near", stance, late)
    put("near_any", stance, dict(late, unassigned=np.zeros(n, bool)))
    put("tight_depth", dict(stance, buried=obs["under"]), evidence)
    put("no_depth", dict(stance, buried=np.zeros(n, bool)), evidence)
    put("near_vertical", dict(stance, low_load=obs["flat"]), evidence)
    put("original_grade", dict(stance, incline=w["rising"]), evidence)
    put(
        "narrow",
        dict(
            stance,
            pair=w["pair"],
            bias=w["bias"],
            spin=w["spin"],
            phase=w["phase"],
            coherent=w["coherent"],
        ),
        evidence,
    )
    put("strict", stance, dict(evidence, raw=f["rejected"] | f["disagree"]))
    put("only_new", {}, dict(evidence, prior=combined(stance, n)))
    post = {k: v for k, v in evidence.items() if k not in ("risk", "single", "weight")}
    put("no_load", stance, post)
    put("no_shear", {k: v for k, v in stance.items() if k not in ("pair", "bias", "spin")}, evidence)
    put(
        "no_support",
        {k: v for k, v in stance.items() if k not in ("phase", "coherent", "low_load")},
        evidence,
    )
    put(
        "no_ground",
        {k: v for k, v in stance.items() if k not in ("terrain", "heel", "ankle", "incline")},
        evidence,
    )
    put("proposal", stance, {"outside": late["outside"]})
    x = excursions(t, q)
    source = dict(stance, low_load=obs["flat"] | x["uniform"])
    put("surface", source, evidence)
    for k in (
        "pulses",
        "interior",
        "both",
        "isolated",
        "strong",
        "weak",
        "elevated",
        "low_power",
        "edge",
        "inner",
    ):
        put("test_" + k, dict(source, forces=x[k]), evidence)
    observed = dict(source, intermittent=x["pulses"])
    put("observed", observed, evidence)
    put("observed_near", observed, dict(evidence, unassigned=f["unassigned"] & ~near["close"]))
    put("observed_noprior", {}, dict(evidence, admission=combined(observed, n)))
    put("observed_upper", observed, {"outside": late["outside"]})
    put("observed_no_near", observed, late)
    put("observed_strict", observed, dict(evidence, models=f["rejected"] | f["disagree"]))
    put("observed_weak", observed, post)
    put("observed_incline", dict(observed, incline=w["rising"]), evidence)
    tests = shape_checks(t, q)
    peak = tests["impulse"] | tests["clear"] | tests["outer"] | tests["burst"] | tests["constant"]
    graded = dict(source, intermittent=peak)
    put("graded", graded, evidence)
    put("strict_pulse", dict(source, intermittent=peak | x["pulses"]), evidence)
    put("deep", dict(source, intermittent=peak | tests["deep"]), evidence)
    put("graded_vertical", dict(graded, low_load=obs["flat"]), evidence)
    put("graded_power", dict(graded, low_load=obs["flat"] | x["low_power"]), evidence)
    put("graded_strict", graded, dict(evidence, unassigned=f["unassigned"] & ~near["low"]))
    put("graded_open", graded, post)
    put(
        "graded_all",
        graded,
        dict(evidence, unassigned=f["unassigned"] & ~((t.low >= -0.020) & (t.low <= 0.010))),
    )
    put("graded_no_near", graded, late)
    put("graded_original", dict(graded, incline=w["rising"]), evidence)
    put("graded_proposal", graded, {"outside": late["outside"]})
    put("graded_single", graded, dict(evidence, fit=f["seen"] & ~w["fit"]))
    put("graded_multi", graded, dict(evidence, fit=f["seen"] & ~w["joint_fit"]))
    for key in ("impulse", "clear", "outer", "burst", "constant", "quiet", "adverse", "erratic"):
        put("alert_" + key, dict(source, intermittent=tests[key]), evidence)
    return Decisions(
        graded,
        evidence,
        dict(q=q, grade=grade, **x, shapes=tests),
        masks,
        dict(
            phase=(base_flags, late),
            resolved=(stance, evidence),
            observed=(observed, evidence),
            graded=(graded, evidence),
        ),
    )
