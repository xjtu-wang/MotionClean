"""Recount raw and sustained coverage and export research-only source intervals.

No detector or resampling runs here. Step sequences come from the independent
cycle ledger. Each counted pair must fit, including two samples on its last
foot, within one retained source span under the requested speed criterion.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from collections import Counter

import numpy as np

if __package__:
    from . import check_gait as g
    from . import check_register as reg
    from . import check_speed as sp
    from . import gait_incumbent as incumbent
    from . import gait_priority as priority
    from . import gait_witnesses as witnesses
    from .build_gait_review import CHOICES, restrict
else:
    import check_gait as g
    import check_register as reg
    import check_speed as sp
    import gait_incumbent as incumbent
    import gait_priority as priority
    import gait_witnesses as witnesses
    from build_gait_review import CHOICES, restrict

DEST = g.ROOT / "run-gait-final"
MAIN = "incomplete"


def pairs(ledger, contact, cuts):
    """Yield A-B-A-B-A runs with four nonempty inferred flight intervals."""
    by_first = {(int(r["start"]), r["side"]): r for r in ledger}
    g.need(len(by_first) == len(ledger), "cycle start ambiguity")
    for (a, side), r in by_first.items():
        after = by_first.get((int(r["end"]), side))
        if after is None:
            continue
        b = int(after["end"]) + 2
        g.need(int(after["last_end"]) >= b and not any(a < c < b for c in cuts), "pair boundary")
        flights = []
        for row in (r, after):
            for x, y in (("lift", "other"), ("other_lift", "end")):
                # Require a continuous run, not just a total across breaks.
                no_contact = ~contact[int(row[x]) : int(row[y])]
                flights.append(max((v - u for u, v in sp.intervals(no_contact, set())), default=0))
        if min(flights) > 0:
            yield a, b, min(flights)


def observe(y, source, cuts, dt, band, pairlist):
    y = np.asarray(y, dtype=bool)
    pieces = sp.intervals(y, cuts)
    selected = sp.long(y, cuts, dt)
    old = sp.long(source, cuts, dt)
    main = [(a, b) for a, b in pieces if (b - a) * dt >= 2]
    g.need(pieces == list(g.clips(y, cuts)), "inconsistent clip reconstruction")
    res = g.recount(source.tolist(), y.tolist(), cuts)
    res["two_seconds_before"] = int(old.sum())
    res["long_gain"] = int((selected & ~old).sum())
    res["long_loss"] = int((old & ~selected).sum())
    res["direct_new"] = int((selected & ~source).sum())
    res["brought_in"] = int((selected & source & ~old).sum())
    res["direct_lost"] = int((old & ~y).sum())
    res["shortened"] = int((old & y & ~selected).sum())
    res["long_net"] = int(selected.sum() - old.sum())
    for name, flag in [("fast", band >= 2), ("faster", band >= 3), ("sprint", band >= 4)]:
        res[name + "_inside"] = int((selected & flag).sum())
        res[name + "_continuous"] = int(sp.long(y & flag, cuts, dt).sum())
    g.need(
        res["long_gain"] - res["long_loss"]
        == res["long_net"]
        == res["direct_new"] + res["brought_in"] - res["direct_lost"] - res["shortened"]
        == res["two_seconds"] - res["two_seconds_before"],
        "long accounting",
    )
    covers = []
    prefix = np.r_[0, np.cumsum(~selected)]
    for k in (1, 2):
        coverage = np.zeros(len(y), bool)
        for a, b, m in pairlist:
            if m >= k and prefix[b] == prefix[a]:
                coverage[a:b] = True
        covers.append(coverage)
        matched = [b - a for a, b in main if coverage[a:b].any()]
        res[f"pair{k}_frames"] = int(coverage.sum())
        res[f"pair{k}_clips"] = len(matched)
        res[f"pair{k}_containing"] = sum(matched)
    return res, pieces, covers


def build():
    joint = g.decode()
    meta, ms = reg.source_masks(joint)
    bands = sp.band_map(joint)
    table = {tag: g.decode_panel(g.GAIT + tag, joint) for tag in CHOICES}
    controls = g.table("run-gait/cycles")
    clips = reg.fetch("clips")
    details = []
    selected = []
    cautious = []
    joins = []
    blocks = []
    retired = []
    omissions = []
    symmetric = []
    baseline = 0
    flights = g.table("run-gait/flights")
    for take in g.TAKES:
        before, cuts = joint[take]
        ref = np.frombuffer(before["CJH"], np.uint8) > 0
        dt = float(meta[take,]["dt"])
        band = bands[take, "main"]
        flanks = list(pairs(g.matching(controls, take=take), ms[take]["contact"], cuts))
        plane = np.full(len(ref), np.nan)
        for r in g.matching(clips, take=take, arm="bounded_foot"):
            plane[int(r["start"]) : int(r["end"])] = float(r["shift_z_m"])
        g.need(np.array_equal(np.isfinite(plane), ms[take]["bounded_foot"]), "plane map")
        final = np.frombuffer(table["-end"][take][MAIN], np.uint8) > 0
        tiers = restrict(ms[take], final, cuts)
        more, records = witnesses.audit(
            take,
            ms[take],
            ref,
            final,
            tiers,
            cuts,
            g.matching(controls, take=take),
            g.matching(flights, take=take),
            dt,
            band >= 2,
        )
        same, cost = witnesses.equal_cost(take, ms[take], ref, final, more["cycle_all"], cuts, dt)
        symmetric.extend(cost)
        tiers.update(more)
        tiers.update(same)
        statuses, removed = incumbent.costs(take, ref, tiers, ms[take], band, cuts, dt)
        retired.extend(statuses)
        omissions.extend(removed)
        old = sp.long(ref, cuts, dt)
        blocks.extend(priority.evidence(take, final, more["cycle_all"], ms[take], cuts, dt, records))
        baseline += int(old.sum())
        joins.extend(records)
        for tag, arms in [*CHOICES.items(), (None, tiers)]:
            for arm in arms:
                mask = tiers[arm] if tag is None else np.frombuffer(table[tag][take][arm], np.uint8) > 0
                for scope, within in (("mixed", np.ones(len(ref), bool)), ("sustained", band >= 2)):
                    vals, pieces, covers = observe(mask & within, ref & within, cuts, dt, band, flanks)
                    details.append(
                        dict(take=take, scope=scope, arm=arm, eligible=int(within.sum()), **vals)
                    )
                    if arm not in (MAIN, "cycle_all"):
                        continue
                    g.need((~mask | np.isfinite(plane)).all(), "missing plane")
                    for a, b in pieces:
                        g.need(
                            np.all(plane[a:b] == plane[a]) and not any(a < c < b for c in cuts),
                            "crossed level",
                        )
                        (selected if arm == MAIN else cautious).append(
                            dict(
                                take=take,
                                scope=scope,
                                start=a,
                                end=b,
                                frames=b - a,
                                dt=dt,
                                seconds=round((b - a) * dt, 6),
                                long=int((b - a) * dt >= 2),
                                shift_z_m=plane[a],
                                gained=int((~ref[a:b]).sum()),
                                fast=int((band[a:b] >= 2).sum()),
                                consensus=int(tiers["consensus"][a:b].sum()),
                                no_dispute=int(tiers["no_dispute"][a:b].sum()),
                                pair1=int(covers[0][a:b].sum()),
                                pair2=int(covers[1][a:b].sum()),
                                sha256=meta[take,]["sha256"],
                                arm=arm,
                                authority="review_only",
                            )
                        )
    totals = []
    for arm, scope in dict.fromkeys((r["arm"], r["scope"]) for r in details):
        acc = Counter()
        for r in g.matching(details, arm=arm, scope=scope):
            acc.update({k: v for k, v in r.items() if k not in ("take", "arm", "scope")})
        totals.append(dict(scope=scope, arm=arm, **acc))
    return dict(
        summary=totals,
        by_take=details,
        clips=selected,
        cycle_all=cautious,
        joins=joins,
        symmetric=symmetric,
        original_clips=retired,
        original_omissions=omissions,
        **priority.plans(blocks, baseline),
    )


def export(check):
    out = {}
    for name, rows in build().items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        out[name + ".csv"] = buf.getvalue().encode("utf-8")
    out["SHA256SUMS"] = "".join(
        hashlib.sha256(b).hexdigest() + "  " + k + "\n" for k, b in out.items()
    ).encode()
    if check:
        g.need({p.name for p in DEST.iterdir()} == set(out), "unexpected files")
    else:
        DEST.mkdir(exist_ok=True)
    for k, b in out.items():
        if check:
            g.need((DEST / k).read_bytes() == b, k)
        else:
            (DEST / k).write_bytes(b)
    print(f"Verified {len(out)} tables and manifest entries in {DEST.name}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    export(**vars(cli.parse_args()))
