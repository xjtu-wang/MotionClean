"""Successive gait cycles, foot pitch ambiguity and localized force conflicts.

A new set of controls for the same evidence, separate from the first
factorial. No model is adapted on a clip or an intervened example.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .core import ranges
from .gait_dynamics import MODELS, mass_tracks, norm, reconstruct, required
from .gait_evidence import bounds
from .gait_guard import foot_stops
from .gait_local import around, repeated
from .run_flight import finite
from .run_gait import VOTES, coverage


def hits(t, stops, *, limit=0.016, stable=True):
    """Changes in the *same* heel in world coordinates and with respect to its toe.

    Retain the guard on a pitched foot as a review. A moving heel on a
    fixed toe alone is ambiguous even if its change is repeatable.
    """
    dt = float(t.f["dt"])
    pad = max(1, round(0.055 / dt))
    ok = t.f["valid"] & (t.f["quality"] == 0)
    alt = np.zeros(len(ok), bool)
    mismatch = alt.copy()
    slow = []
    for p in stops:
        a, b = p.start, p.end
        h = t.z[a:b, p.side + 1]
        v = t.speed[a:b, p.side + 1]
        valid = (v <= 0.20) & np.isfinite(h)
        spans = list(ranges(valid, cut_edges=t.cuts[a:b]))
        i, j = max(spans, key=lambda r: r[1] - r[0], default=(0, 0))
        if (j - i) * dt < 0.08 - 1e-8 or j - i < 2:
            continue
        if stable and (np.ptp(h[i:j]) > 0.008 or np.median(v[i:j]) > 0.10):
            continue
        level = np.median(h[i:j] + t.f["plane"][a + i : a + j])
        if np.isfinite(level):
            slow.append((p, float(level - p.height)))
    for i, (p, y) in enumerate(slow):
        neighbors = []
        for d in (-1, 1):
            for j in range(i + d, len(slow) if d == 1 else -1, d):
                u, z = slow[j]
                if abs(u.start - p.start) * dt > 1.45:
                    break
                if u.side != p.side:
                    continue
                a, b = min(u.start, p.start), max(u.end, p.end)
                if t.cuts[a + 1 : b].any() or not ok[a:b].all():
                    break
                neighbors.append(y - z)
                break
        if neighbors and abs(y) > limit and all(abs(v) > limit and v * y > 0 for v in neighbors):
            alt[p.start : p.end] = True
        if neighbors and max(abs(v) for v in neighbors) > limit and abs(y) > limit:
            mismatch[p.start : p.end] = True
    # A platform can span several visits. In its interior there may be
    # no same-side height difference at all. Propagate a side-specific
    # discrepancy only over consecutive, agreeing, stable feet. This also
    # reports a tilted-foot ambiguity when the toe never changed level.
    for (left, h1), (right, h2) in zip(slow, slow[1:]):
        a, b = left.start, right.end
        if (
            left.side == right.side
            or (right.start - left.end) * dt > 0.45
            or left.end > right.start + pad
            or t.cuts[a + 1 : b].any()
            or not ok[a:b].all()
        ):
            continue
        if min(abs(h1), abs(h2)) > limit and h1 * h2 > 0 and abs(h1 - h2) < limit:
            alt[a:b] = True
    # Use a bracket, rather than the length of a fitted contact phase.
    edge = alt.copy()
    for i, p in enumerate(stops):
        if not alt[p.start : p.end].any():
            continue
        for j in (i - 1, i + 1):
            if not 0 <= j < len(stops):
                continue
            other = stops[j]
            a, b = sorted((p, other), key=lambda u: u.start)
            if a.side == b.side or (b.start - a.end) * dt > 0.45 or a.end > b.start + pad:
                continue
            if not t.cuts[a.start + 1 : b.end].any() and ok[a.start : b.end].all():
                edge[max(a.start, a.end - pad) : min(b.end, b.start + pad)] = True
    return edge, mismatch


def ankle_shifts(m, t, stops, *, limit=0.016):
    """Use raw ankle-to-toe heights to flag local changes if a heel is unobserved.

    A tilt and a step can have the same toes. Do not synthesize a contact
    or estimate an absolute floor from a missing heel.
    """
    z = np.zeros(len(t.keep), bool)
    dt = float(t.f["dt"])
    site = []
    for side in ("Left", "Right"):
        key = side + "Foot" if side + "Foot" in m.names else side + "Ankle"
        site.append(m.names.index(key))
    groups = {1: [], 2: []}
    for p in stops:
        a, b = p.start, p.end
        v = m.xyz[a:b, site[p.side - 1], 2] - p.height
        if (b - a) * dt < 0.06 or not np.isfinite(v).all() or np.ptp(v) > 0.015:
            continue
        absent = not np.isfinite(t.z[a:b, p.side + 1]).all()
        groups[p.side].append((p, float(np.median(v)), absent))
    valid = t.f["valid"] & (t.f["quality"] == 0)
    for seq in groups.values():
        for (p, h, missing), (r, u, other) in zip(seq, seq[1:]):
            if not (missing or other) or abs(h - u) <= limit or (r.start - p.start) * dt > 1.45:
                continue
            if t.f["cut_edges"][p.start + 1 : r.end].any() or not valid[p.start : r.end].all():
                continue
            z[p.start : r.end] = True
    return z


def incline(t, stops):
    """Repeated same-direction height gain on each side within a local walk."""
    z = np.zeros(len(t.side), bool)
    for i in range(5, len(stops)):
        visits = stops[i - 5 : i + 1]
        if any(
            a.side == b.side or b.start - a.end > 0.5 / t.f["dt"] or b.start < a.end - 1
            for a, b in zip(visits, visits[1:])
        ):
            continue
        a, b = visits[0].start, visits[-1].end
        if t.f["cut_edges"][a + 1 : b].any() or not t.f["valid"][a:b].all() or t.f["quality"][a:b].any():
            continue
        dz = np.diff(np.array([p.height for p in visits]).reshape(3, 2), axis=0)
        if np.all(dz > 0.004) or np.all(dz < -0.004):
            if np.min(np.abs(dz.sum(0))) > 0.011:
                z[a:b] = True
    return z


def point_flags(t):
    """Test a neighborhood, without requiring a height or contact label to be correct."""
    n = len(t.keep)
    dt = float(t.f["dt"])
    out = {
        k: np.zeros(n, bool)
        for k in (
            "bias",
            "pair",
            "steady",
            "weight",
            "single",
            "buried",
            "normal",
            "spin",
            "quiet",
            "naive",
            "sustained",
            "phase",
            "entire",
            "coherent",
        )
    }
    ok = np.isfinite(t.com).all(1) & t.f["valid"] & (t.f["quality"] == 0)
    for a, b in ranges(ok, cut_edges=t.cuts):
        if b - a < 3:
            continue
        sl = slice(a + 1, b - 1)
        h = t.low[sl]
        q = required(t.com[a:b], dt)
        z = q[:, 2]
        xy = q[:, :2]
        shear = norm(xy)
        # Resolve persistent co-directed shear and delayed opposite shear
        # separately. The mask retains individual samples between peaks.
        free = np.abs(z) < 0.14
        significant = free & (shear > 0.14)
        pulse = out["pair"][sl]
        bias = out["bias"][sl]
        for lag in range(1, min(len(h), 1 + round(0.155 / dt))):
            one, two = slice(None, -lag), slice(lag, None)
            active = significant[one] & significant[two]
            rho = np.sum(xy[one] * xy[two], axis=1) / np.maximum(1e-20, shear[one] * shear[two])
            # Jointly small normal components across a change of sign.
            small = np.lib.stride_tricks.sliding_window_view(free, lag + 1).all(-1)
            pairs = active & small & (rho < -0.60)
            same = (
                active
                & small
                & (rho > 0.85)
                & (norm(xy[one] - xy[two]) < 0.10)
                & (lag <= max(1, round(0.05 / dt)))
            )
            for pos in np.flatnonzero(pairs):
                pulse[pos : pos + lag + 1] = True
            for pos in np.flatnonzero(same):
                bias[pos : pos + lag + 1] = True
        # The same old derivative can be very wrong on a single transfer
        # boundary. Independent flags do not manufacture extra contact.
        cruise = norm(q - [0.0, 0.0, 1.0]) <= 0.14
        dwell = max(2, round(0.05 / dt))
        air = repeated((h > 0.002) & cruise, dwell)
        out["steady"][sl] = air & ~t.contact[sl]
        # When an adjacent frame has no support, a low inferred contact may
        # be part of the same contested interval, including its two flanks.
        for i, j in ranges(air):
            if not t.contact[a + 1 + i : a + 1 + j].all() or np.max(h[i:j]) > 0.01:
                out["steady"][a + 1 + i : a + 1 + j] = True
        out["weight"][sl] = repeated((h > 0.010) & (z > 0.62), dwell)
        # Near-constant, nonzero VERTICAL demand away from support.
        # Test pairs of samples in their original order, not signed averages.
        # Include under- and over-acceleration. Opposed or rotating horizontal
        # pulses are checked without imposing a particular relative angle.
        raised = (h > 0.003) & np.isfinite(h)
        for sign in (-1, 1):
            v = sign * z
            hit = (v > 0.14) & raised
            coherent = hit[1:] & hit[:-1] & (np.abs(np.diff(v)) < 0.08)
            out["naive"][sl] |= np.r_[False, coherent] | np.r_[coherent, False]
            # A steady loaded foot is expected in stance. Require a pair
            # with no observed support (or both feet clearly lifted), and
            # agreement in all three components. Do not rely on q_z alone.
            unsupported = (~t.contact[sl] | (h > 0.010)) & hit
            out["sustained"][sl] |= repeated(
                (v > 0.18) & (h > 0.010) & ~t.contact[sl], max(2, int(np.ceil(0.04999 / dt)))
            )
            stable = unsupported[1:] & unsupported[:-1] & (norm(np.diff(q, axis=0)) < 0.08)
            out["coherent"][sl] |= np.r_[False, stable] | np.r_[stable, False]
            out["normal"][sl] |= np.r_[False, stable] | np.r_[stable, False] | repeated(unsupported, 3)
        # Weak but sustained evidence must survive run length and sign
        # tests in one *observed* flight. Preserve the original 3-point
        # values for the separate peak screen below.
        free_span = (~t.contact[sl]) & np.isfinite(h)
        consecutive = max(2, int(np.ceil(0.04999 / dt)))
        for i, j in ranges(free_span):
            if j - i < consecutive:
                continue
            high = h[i:j] > 0.010
            if not repeated(high, consecutive).any():
                continue
            dz = z[i:j][high]
            for key, share in (("phase", 0.75), ("entire", 1.0)):
                if max(np.sum(dz > 0.18), np.sum(dz < -0.18)) >= share * len(dz):
                    out[key][a + i + 1 : a + j + 1] = True
        for key in ("phase", "entire"):
            out[key][sl] |= repeated(out["naive"][sl] & free_span, max(3, round(0.09 / dt)))
        out["spin"][sl] = repeated(significant & raised, 2)
        out["quiet"][sl] = repeated(cruise & raised, dwell) & ~t.contact[sl]
        out["single"][sl] = (h > 0.010) & (z > 0.80)
        out["buried"][sl] = (h < -0.020) & ~t.contact[sl]
    return out


def support_guard(t, s, flags, m=None):
    stops = foot_stops(t)
    heel, heel_extra = hits(t, stops)
    heel_loose, _ = hits(t, stops, stable=False)
    rising = incline(t, stops)
    if m is not None:
        absent = ankle_shifts(m, t, stops)
    else:
        absent = np.zeros(len(t.keep), bool)
    local = point_flags(t)
    blind = (~np.isfinite(t.z).all(1) | ~np.isfinite(t.low)) & ~t.contact
    terrain = flags["geometry"] | flags["isolated"] | heel | rising | absent
    repeated_force = local["bias"] | local["pair"]
    direct = local["steady"] | local["weight"]
    return dict(
        **local,
        heel=heel,
        heel_extra=heel_extra,
        heel_loose=heel_loose,
        missing=absent,
        blind=blind,
        rising=rising,
        terrain=terrain,
        pulse=around(t, repeated_force),
        drift=around(t, direct),
        local_force=around(t, repeated_force | local["spin"] | local["normal"]),
        level=flags["geometry"] | flags["isolated"],
        all_mass=s.flags["risk"],
    )


def groups(s, n, *, variable=False):
    """Only join matching end and start observations of the same foot."""
    if n < 1 or n > 3:
        raise ValueError("one to three strides")
    cs = {r["start"]: r for r in s.periods}
    for first in s.periods:
        group = [first]
        for _ in range(n - 1):
            u = cs.get(group[-1]["end"])
            if u is None or u["side"] != first["side"]:
                break
            group.append(u)
        if len(group) != n:
            continue
        lengths = [v["end"] - v["start"] for v in group]
        if not variable and max(lengths) > 1.25 * min(lengths):
            continue
        yield group


def combine(t, s, m, *, lengths=(2, 3)):
    """Solve over all contacts together, but require each stride to pass separately.

    Only the end positions of the WHOLE group are pinned. No intervening
    touch-down velocity is specified; each physical sample supplies one
    shared position and one load. Do not let an easy neighboring stride
    hide a bad peak or moment.
    """
    tracks = mass_tracks(m, t)
    cap, _ = bounds(t)
    fit = {n: np.zeros((len(MODELS), len(t.keep)), bool) for n in lengths}
    complete = {n: np.zeros(len(t.keep), bool) for n in lengths}
    rows = []
    for n in lengths:
        by = defaultdict(list)
        for chunk in groups(s, n):
            by[chunk[-1]["end"] - chunk[0]["start"]].append(chunk)
        for size, jobs in by.items():
            ids = np.array([p[0]["start"] for p in jobs])
            ix = ids[:, None] + np.arange(-1, size + 1)
            if np.any(t.cuts[ix[:, 1:]]) or not np.all(np.isfinite(tracks[:, ix])):
                raise ValueError("boundary error")
            q = required(tracks[:, ix], m.dt)
            ans = reconstruct(q, cap[ix[:, 1:-1]], m.dt)
            displacement = np.pad(norm(ans.offset) * 1e3, ((0, 0), (0, 0), (1, 1)))
            error = ans.residual
            for j, chunk in enumerate(jobs):
                a, b = ids[j], ids[j] + size
                ok = ans.optimality[:, j] < 0.001
                for row in chunk:
                    i = row["start"] - a
                    k = row["end"] - a
                    err = error[:, j, i:k]
                    move = displacement[:, j, i:k]
                    signed = ans.force[:, j, i:k] - ans.applied[:, j, i:k]
                    moment = norm(np.mean(signed * np.linspace(-1, 1, k - i)[:, None], 1))
                    ok &= bool(row["rhythm"]) & (err.max(1) <= 0.28) & (np.mean(err**2, 1) <= 0.14**2)
                    ok &= (move.max(1) <= 7.5) & (np.mean(move**2, 1) <= 9.0)
                    ok &= (moment <= 0.07) & (norm(np.mean(signed, 1)) <= 0.07)
                fit[n][:, a:b] |= ok[:, None]
                complete[n][a:b] |= ok.sum() >= VOTES
                rows.append(
                    dict(
                        cycles=n,
                        start=int(a),
                        end=int(b),
                        parts="+".join(str(row["start"]) for row in chunk),
                        votes=int(ok.sum()),
                        support="".join(str(int(value)) for value in ok),
                        reference=int(ok[0]),
                        force=finite(error[0, j].max()),
                        correction_mm=finite(displacement[0, j].max()),
                        all_separate=int(all(r["votes"] >= VOTES for r in chunk)),
                    )
                )
    return fit, complete, rows


def agreement(records, minimum, n):
    """Require the same interval to have the requisite votes before union."""
    out = np.zeros(n, bool)
    for row in records:
        if row["votes"] >= minimum:
            out[row["start"] : row["end"]] = True
    return out


def variants(m, t, s, *, multi=False):
    from .gait_study import acquire

    old, flags, _ = acquire(t, s)
    base = old["base"]
    f = s.flags
    w = support_guard(t, s, flags, m)
    observed = f["seen"]
    fit = agreement(s.periods, VOTES, len(base))
    remain = ~f["unassigned"]
    kinematic = w["level"] | w["rising"] | w["missing"]
    measured = w["local_force"] | w["steady"] | w["blind"]
    danger = kinematic | w["heel"] | measured
    unverified = f["risk"] | w["single"] | w["weight"]
    suspect = danger | unverified
    w.update(danger=danger, unverified=unverified, suspect=suspect, fit=fit)
    votes = {}
    rows = []

    def case(k, allow, block=suspect, remove=danger):
        votes[k] = coverage(base & ~remove, allow & ~block, t.cuts)

    case("original", np.zeros_like(base), remove=np.zeros_like(base))
    case("guard", np.zeros_like(base))
    case("one", fit & remain)
    case("near", fit)
    without_ankle = w["level"] | w["rising"] | w["heel"] | measured
    case("no_ankle", fit & remain, without_ankle | unverified, without_ankle)
    case("direct", fit & remain, danger)
    case("estimate", fit & remain, suspect, suspect)
    case("review", observed, danger)
    by_toe = kinematic | measured
    case("no_heel", fit & remain, by_toe | unverified, by_toe)
    case("heel_loose", fit & remain, by_toe | w["heel_loose"] | unverified, by_toe | w["heel_loose"])
    case(
        "no_normal",
        fit & remain,
        w["terrain"] | w["pulse"] | w["steady"] | w["blind"] | around(t, w["spin"]) | unverified,
        w["terrain"] | w["pulse"] | w["steady"] | w["blind"] | around(t, w["spin"]),
    )
    case(
        "no_grade",
        fit & remain,
        (w["level"] | w["heel"] | w["missing"] | measured | unverified),
        (w["level"] | w["heel"] | w["missing"] | measured),
    )
    no_force = w["terrain"] | w["blind"]
    case("no_tip", fit & remain, no_force | unverified, no_force)
    coarse = danger | around(t, w["naive"])
    case("all_normal", fit & remain, coarse | unverified, coarse)
    case("steady_margin", fit & remain, suspect | w["drift"], danger | w["drift"])
    case("pulse_all", fit & remain, suspect | flags["audit_pulses"], danger | flags["audit_pulses"])
    case("weight", fit & remain, suspect | flags["hover"])
    case("no_low", fit & remain & ~w["buried"])
    case("model", fit & remain & ~(f["disagree"] | f["rejected"]))
    case("one_all", agreement(s.periods, len(MODELS), len(base)) & remain)
    case("one_ref", agreement([r for r in s.periods if r["ref_fit"]], 1, len(base)) & remain)
    if multi:
        models, joint, rows = combine(t, s, m)
        for n in (2, 3):
            case("chain" + str(n), joint[n] & remain)
            case("chain" + str(n) + "_ref", models[n][0] & remain)
            unanimous = agreement([r for r in rows if r["cycles"] == n], len(MODELS), len(base))
            case("chain" + str(n) + "_all", unanimous & remain)
        group_fit = fit | joint[2] | joint[3]
        w["union_fit"] = group_fit
        w["joint_fit"] = joint[2] | joint[3]
        case("union", group_fit & remain)
        extra = around(t, w["sustained"])
        case("signed", group_fit & remain, suspect | extra, danger | extra)
        phase_static = w["terrain"] | w["steady"] | w["blind"] | w["pulse"] | around(t, w["spin"])
        by_phase = phase_static | around(t, w["phase"] | w["coherent"])
        w["by_phase"] = by_phase
        case("phase", group_fit & remain, by_phase | unverified, by_phase)
        case("phase_one", fit & remain, by_phase | unverified, by_phase)
        case("phase_near", group_fit, by_phase | unverified, by_phase)
        case("phase_direct", group_fit & remain, by_phase, by_phase)
        entire = phase_static | around(t, w["entire"])
        case("entire", group_fit & remain, entire | unverified, entire)
        case("signed_add", group_fit & remain, suspect | extra, danger)
        case("signed_no_heel", group_fit & remain, by_toe | unverified | extra, by_toe | extra)
        case(
            "union_ref",
            (
                models[2][0]
                | models[3][0]
                | agreement([r for r in s.periods if r["ref_fit"]], 1, len(base))
            )
            & remain,
        )
        case("union_all", agreement(s.periods + rows, len(MODELS), len(base)) & remain)
        case("union_estimate", group_fit & remain, suspect, suspect)
        case("union_no_heel", group_fit & remain, by_toe | unverified, by_toe)
        case("union_near", group_fit)
        case("union_only", group_fit & remain, suspect, np.zeros_like(base))
        case("union_direct", group_fit & remain, danger)
    if any(np.any(x & ~base & ~observed) for x in votes.values()):
        raise ValueError("unobserved candidate")
    return votes, w, rows
