"""Join-level audit of local force evidence versus one whole qualifying stride.

Use unaltered R1 ledgers. Local checks are defined only for nonempty flights.
Framewise unions of votes across overlapping cycles must not certify a gap.
"""

from __future__ import annotations

import numpy as np

if __package__:
    from . import check_gait as g
    from . import check_speed as sp
else:
    import check_gait as g
    import check_speed as sp

PARENTS = {"cycle6": "incomplete", "cycle6_local": "no_dispute", "cycle6_assigned": "consensus"}


def inventory(cycles, flights, cuts, n):
    """Return indivisible intervals with cycle and local evidence."""
    by_gap = {(int(r["start"]), int(r["end"])): r for r in flights}
    g.need(len(by_gap) == len(flights), "duplicate flight")
    seen = set()
    result = []
    for r in cycles:
        a, b = int(r["start"]), int(r["end"])
        i, j, k = int(r["lift"]), int(r["other"]), int(r["other_lift"])
        g.need(
            0 <= a < i <= j < k <= b <= n and not any(a < c < b for c in cuts),
            "cycle crosses cut or outside take",
        )
        votes = int(r["votes"])
        g.need(0 <= votes <= 6, "cycle vote count")
        spans = [(left, h) for left, h in ((i, j), (k, b)) if left < h]
        g.need(all(s in by_gap for s in spans), "flight omitted")
        seen.update(spans)
        certain = bool(spans) and all(
            int(by_gap[s]["votes"]) == 6 and not int(by_gap[s]["unknown"]) for s in spans
        )
        result.append((a, b, votes, certain))
    g.need(seen == set(by_gap), "unmatched flight")
    return result


def remove_unanchored(mask, contact, cuts):
    result = mask.copy()
    for a, b in sp.intervals(mask, cuts):
        if not contact[a:b].any():
            result[a:b] = False
    return result


def audit(name, ms, base, final, tiers, cuts, cycles, flights, dt, fast):
    """Restrict whole newly retained runs before applying any speed filter."""
    n = len(base)
    ledger = inventory(cycles, flights, cuts, n)
    rows = []
    variants = {}
    fast_long = sp.long(final & fast, cuts, dt)
    long_mask = sp.long(final, cuts, dt)
    parents = dict(tiers, incomplete=final)
    contact = ms["contact"]
    for arm, parent in PARENTS.items():
        source = parents[parent]
        candidate = source & base
        strict = candidate.copy()
        for a, b in sp.intervals(source & ~base, cuts):
            possible = [r for r in ledger if r[0] <= a and b <= r[1]]
            passed = [r for r in possible if r[2] == 6]
            fully = [r for r in passed if r[3]]
            if passed:
                candidate[a:b] = True
            if fully:
                strict[a:b] = True
            if parent != "incomplete":
                continue
            intervals = [r for r in flights if int(r["start"]) < b and int(r["end"]) > a]
            s = slice(a, b)
            rows.append(
                dict(
                    take=name,
                    start=a,
                    end=b,
                    frames=b - a,
                    long=int(long_mask[s].sum()),
                    fast_long=int(fast_long[s].sum()),
                    rejected=int(ms["rejected"][s].sum()),
                    disputed=int(ms["disputed"][s].sum()),
                    unassigned=int((~ms["assigned"][s]).sum()),
                    flight_count=len(intervals),
                    flight_votes="|".join(str(r["votes"]) for r in intervals),
                    covering_cycles=len(possible),
                    max_votes=max((r[2] for r in possible), default=""),
                    full_cycles=len(passed),
                    complete_evidence=len(fully),
                    start_cycle=passed[0][0] if passed else "",
                    end_cycle=passed[0][1] if passed else "",
                    start_complete=fully[0][0] if fully else "",
                    end_complete=fully[0][1] if fully else "",
                    local_clear=int(tiers["no_dispute"][s].sum()),
                    assigned_clear=int(tiers["consensus"][s].sum()),
                    authority="review_only",
                )
            )
        variants[arm] = remove_unanchored(candidate, contact, cuts)
        strict = remove_unanchored(strict, contact, cuts)
        if "cycle_all" in variants:
            g.need(np.array_equal(variants["cycle_all"], strict), "whole witness depends on parent")
        variants["cycle_all"] = strict
        g.need(
            not (strict & ~variants[arm]).any() and not (variants[arm] & ~source).any(),
            "widened eligibility",
        )
    g.need(sum(r["frames"] for r in rows) == (final & ~base).sum(), "missing gains")
    g.need(not (variants["cycle_all"] & ~tiers["consensus"]).any(), "local evidence mismatch")
    return variants, rows


def equal_cost(name, ms, base, final, strict, cuts, dt):
    """Measure the cost of excluding every flag also on pre-existing frames."""
    conflicting = ms["rejected"] | ms["disputed"] | ~ms["assigned"]
    variants = {}
    records = []
    initial = remove_unanchored(base & final, ms["contact"], cuts)
    for key, raw in (("base", base), ("incomplete", final), ("cycle_all", strict), ("no_new", initial)):
        retained = remove_unanchored(raw & ~conflicting, ms["contact"], cuts)
        before = sp.long(raw, cuts, dt)
        after = sp.long(retained, cuts, dt)
        touched = before & conflicting
        variants["symmetric_" + key] = retained
        spans = sp.intervals(before, cuts)
        records.append(
            dict(
                take=name,
                arm=key,
                long_frames=int(before.sum()),
                long_clips=len(spans),
                touched_clips=sum(int(touched[a:b].any()) for a, b in spans),
                flagged=int(touched.sum()),
                old_flagged=int((touched & base).sum()),
                gained_flagged=int((touched & ~base).sum()),
                remaining=int(after.sum()),
                indirect=int((before & ~after & ~conflicting).sum()),
                authority="review_only",
            )
        )
    return variants, records
