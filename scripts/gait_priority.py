"""Review value relative to the strict same-cycle subset.

Re-admitting a gap can restore short pieces on either side. Score every local
combination using intact source intervals and the real sampling interval.
Only components in the existing final long pool can contribute. No reviews
are treated as accepted and no masks are exported by this calculation.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

if __package__:
    from . import check_gait as g
    from . import check_speed as sp
else:
    import check_gait as g
    import check_speed as sp


POLICIES = ("any_review", "cycle_six", "local_support", "without_peak", "local_clear", "assigned_clear")


def allows(row, policy):
    if policy not in POLICIES:
        raise ValueError("unknown review rule")
    if row["complete_evidence"]:
        return False
    if policy == "any_review":
        return True
    if not row["full_cycles"]:
        return False
    if policy == "cycle_six":
        return True
    if policy in ("local_clear", "assigned_clear"):
        return row[policy] == row["frames"]
    if row["rejected"]:
        return False
    return policy == "local_support" or not row["strong"]


def restored(size, missing, chosen, contact, dt):
    """Rebuild complete source spans, then check support in each span."""
    mask = np.ones(size, bool)
    for x, (a, b) in enumerate(missing):
        if x not in chosen:
            mask[a:b] = False
    spans = sp.intervals(mask, set())
    return sum(b - a for a, b in spans if (b - a) * dt >= 2 and contact[a:b].any())


def component(size, missing, allowed, contact, dt):
    choices = {}
    for count in range(len(allowed) + 1):
        for subset in combinations(allowed, count):
            frames = restored(size, missing, subset, contact, dt)
            if count not in choices or frames > choices[count][0]:
                choices[count] = (frames, subset)
    return choices


def maximize(groups):
    """Maximum total length at exact budgets, one subset per source clip."""
    values = {0: (0, ())}
    for choices in groups:
        nxt = {}
        for spent, (score, selection) in sorted(values.items()):
            for cost, (frames, items) in sorted(choices.items()):
                key = spent + cost
                new = (score + frames, selection + items)
                if (
                    key not in nxt
                    or new[0] > nxt[key][0]
                    or (new[0] == nxt[key][0] and new[1] < nxt[key][1])
                ):
                    nxt[key] = new
        values = nxt
    return values


def evidence(take, mask, source, ms, cuts, dt, rows):
    big = sp.long(mask, cuts, dt)
    reference = sp.long(source, cuts, dt)
    for r in rows:
        r["id"] = f"{take}.{r['start']}"
        sl = slice(r["start"], r["end"])
        r["strong"] = int(ms["strong"][sl].sum())
        r["shared45"] = int(ms["shared45"][sl].sum())
    out = []
    for a, b in sp.intervals(big, cuts):
        pool = [r for r in rows if a <= r["start"] and r["end"] <= b and not r["complete_evidence"]]
        missing = [(r["start"] - a, r["end"] - a) for r in pool]
        contact = ms["contact"][a:b]
        actual = int(reference[a:b].sum())
        if restored(b - a, missing, (), contact, dt) != actual:
            raise ValueError("strict coverage mismatch")
        g.need(not any(a < x < b for x in cuts) and contact.any(), "incomplete original component")
        out.append((take, a, b, missing, pool, contact, dt, actual))
    return out


def plans(components, baseline):
    frontier = []
    selected = []
    for policy in POLICIES:
        groups = []
        for index, (_, lft, rgt, missing, pool, contact, dt, _) in enumerate(components):
            eligible = [i for i, r in enumerate(pool) if allows(r, policy)]
            opts = component(rgt - lft, missing, eligible, contact, dt)
            groups.append(
                {
                    cost: (score, tuple((index, i) for i in which))
                    for cost, (score, which) in opts.items()
                }
            )
        best = maximize(groups)
        optimum = max(best[c][0] for c in best)
        target = min(b for b, z in best.items() if z[0] >= min(optimum, baseline + 1))
        previous = -1
        for b, (score, selection) in sorted(best.items()):
            g.need(score >= previous and b == len(selection), "non-monotone frontier")
            previous = score
            current = sorted(set(k for k, _ in selection))
            plan = {i: tuple(k for j, k in selection if j == i) for i in current}
            actual = sum(c[7] for c in components)
            new = 0
            for j in current:
                take, a, end, missing, pool, contact, dt, initial = components[j]
                n = restored(end - a, missing, plan[j], contact, dt)
                actual += n - initial
                for k in plan[j]:
                    row = pool[k]
                    new += row["frames"]
                    if b == target:
                        selected.append(
                            dict(
                                policy=policy,
                                budget=b,
                                component=j + 1,
                                clip_start=a,
                                clip_end=end,
                                previous=initial,
                                potential=n,
                                component_gain=n - initial,
                                **row,
                            )
                        )
            if score != actual:
                raise ValueError("unrecoverable review plan")
            frontier.append(
                dict(
                    policy=policy,
                    budget=b,
                    frames=score,
                    relative_cjh=score - baseline,
                    relative_strict=score - best[0][0],
                    review_frames=new,
                    components=len(current),
                    picked=int(b == target),
                    checks="|".join(components[j][4][k]["id"] for j, k in selection),
                    authority="review_only",
                )
            )
    return dict(frontier=frontier, targets=selected)
