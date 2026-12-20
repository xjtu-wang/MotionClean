"""Score the fixed source positions after isolated shifts. No policy outputs are read."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from motionclean.run_gait_report import long_mask
from scripts.noise_bridges import PANEL, TIERS, center, pulse, references, targets
from scripts.noise_signals import SOURCE
from scripts.tolerance_inputs import bits, require


def covered(y, edge, i, j):
    """Half-open, including the two original flanks if the caller requested them."""
    if not 0 <= i < j <= len(y):
        raise ValueError("invalid test span")
    return int(y[i:j].all() and not edge[i + 1 : j].any())


def score(site, condition, d, n):
    take, a, b, group, lo, hi = site
    tier = TIERS[int(group != 0)]
    c = bits(d["edge"], n)
    source_edge = bits(d["source_edge"], n)
    good = bits(d["allowed"], n)
    masks = {k: bits(v, n) for k, v in d["keep"].items()}
    require(set(masks) == {*TIERS, "practical", "incomplete"}, "unexpected decision")
    for left, right in zip(("incomplete", *TIERS), (*TIERS, "practical"), strict=True):
        require(not (masks[left] & ~masks[right]).any(), "decisions not nested")
    require(not (masks["practical"] & ~good).any(), "quality override")
    y = masks[tier]
    long = long_mask(y, c, 0.033333)
    bridge = {k: covered(v, c, a - 1, b + 1) for k, v in masks.items()}
    ok = bridge[tier]
    in_long = covered(long, c, a - 1, b + 1)
    intact = covered(y, c, lo, hi)
    require(intact <= in_long <= ok, "inconsistent flank check")
    # A first failure only. A change outside the tested span can affect all downstream checks.
    if ok:
        reason = "joined"
    elif not covered(good, source_edge, a - 1, b + 1):
        reason = "quality"
    elif not bridge["practical"]:
        reason = "local_or_scene"
    elif not bridge["practical_solved5"]:
        reason = "solution"
    else:
        reason = "pressure"
    return dict(
        tier=tier,
        group=group,
        take=take,
        start=a,
        end=b,
        anchor=center(a, b),
        clip_start=lo,
        clip_end=hi,
        condition=condition,
        connected=ok,
        in_long=in_long,
        intact=intact,
        first=reason,
        **bridge,
        original_long_left=int((~long[lo:hi]).sum()),
        within=int(y[a:b].sum()),
    )


def bridges(records):
    ref = references()
    sites = targets()
    by_site = {(s[0], s[1], s[2], k) for s in sites for k in PANEL}
    indexed = {(r["take"], r["start"], r["end"], r["condition"]): r for r in records}
    require(len(indexed) == len(records) and indexed.keys() == by_site, "incomplete single-site trials")
    table, summary = [], []
    stable = defaultdict(list)
    for site in sites:
        take, a, b, group, *_ = site
        baseline = ref[take]
        n = baseline["n"]
        before = score(site, "clean", baseline["variants"]["base"], n)
        require(
            before["intact"] and not before["incomplete"] and before["pressure0"] == int(not group),
            "changed baseline",
        )
        for key in PANEL:
            item = indexed[take, a, b, key]
            require(item["source"] == SOURCE[take] and item["n"] == n, "mismatched recording")
            row = score(site, key, item["decisions"], n)
            table.append(row)
            stable[take, a, b].append(row)
    for tier in TIERS:
        here = [z for z in stable.values() if z[0]["tier"] == tier]
        for key in (*PANEL, "all"):
            trials = [[r for r in z if key == "all" or r["condition"] == key] for z in here]

            def count(name):
                return sum(all(r[name] for r in z) for z in trials)

            summary.append(
                dict(
                    tier=tier,
                    condition=key,
                    sites=len(trials),
                    connected=count("connected"),
                    in_long=count("in_long"),
                    intact=count("intact"),
                    pressure0=count("pressure0"),
                    practical_solved5=count("practical_solved5"),
                    incomplete=count("incomplete"),
                    groups=len({z[0]["group"] for z in trials}) if tier == TIERS[1] else "",
                    intact_groups=sum(
                        all(r["intact"] for z in trials if z[0]["group"] == g for r in z)
                        for g in {z[0]["group"] for z in trials}
                    )
                    if tier == TIERS[1]
                    else "",
                    rms_g=round(
                        float(np.mean((np.diff(pulse(key), n=2) / 0.033333**2 / 9.81) ** 2) ** 0.5), 6
                    )
                    if key != "all"
                    else "",
                )
            )
    return dict(bridge_trials=table, bridge_summary=summary)


def joint_evidence(checks, trials):
    """Require the same original take and interval when cross-referencing two tests.

    Support limits refer to the unedited clip. A simultaneous multi-gap edit
    was never run, so the perturbation counts refer to separate replays.
    """
    by_group = defaultdict(list)
    for r in trials:
        if r["group"]:
            by_group[r["group"]].append(r)
    result = []
    for c in checks:
        inside = by_group[c["group"]]
        require(
            len(inside) == c["gaps"] * len(PANEL)
            and all(
                (r["take"], r["clip_start"], r["clip_end"]) == (c["take"], c["start"], c["end"])
                for r in inside
            ),
            "wrong interval for perturbations",
        )
        result.append(
            dict(
                **c,
                replicas=len(inside),
                connected=sum(x["connected"] for x in inside),
                in_long=sum(x["in_long"] for x in inside),
                intact=sum(x["intact"] for x in inside),
            )
        )
    return result
