"""Validate the held clocks and sample masks before counting a recovered takeoff."""

from collections import Counter, defaultdict

from motionclean.run_gait_report import long_mask
from scripts.noise_loads import CONDITIONS
from scripts.noise_peaks import ARMS, NOISE
from scripts.noise_signals import SOURCE
from scripts.noise_tables import structural
from scripts.tolerance_inputs import bits, require


def replay(item, expected, edge, n):
    """The initial mask and cut schedule must be identical to the other experiments."""
    require(item["edge"] == edge, "different cut schedule")
    require(item["masks"]["base"] == expected, "different starting mask")
    require(set(item["masks"]) == set(item["before"]) == set(ARMS), "missing arm")
    old = bits(item["current"], n)
    masks = {k: bits(item["masks"][k], n) for k in ARMS}
    raw = {k: bits(item["before"][k], n) for k in ARMS}
    veto = bits(item["pressure"], n)
    require(not (old & ~masks["base"]).any(), "removed an old frame")
    # Additional constraints on a merged span can produce non-monotone
    # decisions. Only the proposals must be nested.
    for left, right in (("adjacent", "offset"), ("offset", "removed")):
        require(not (raw[left] & ~raw[right]).any(), "peak proposals not nested")
    for k, y in masks.items():
        require(not ((y & ~raw[k]) | (y & ~old & veto)).any(), "unsupported proposal")
        require(not (masks["base"] & ~y).any(), "changed original decision")
    return masks


def sources(data, subset):
    lookup = {(r["take"], r["condition"]): r for r in subset}
    require(len(lookup) == len(subset) == len(NOISE) * len(SOURCE), "peak source count")
    rows = []
    for case in data:
        name, condition = case["take"], case["condition"]
        if condition not in NOISE:
            continue
        r = lookup[name, condition]
        require(r["sha"] == case["source"], "peak source mismatch")
        n = case["n"]
        x = case["methods"]["base"]
        cut = bits(x["edge"], n)
        fast = bits(x["fast"], n)
        item = r["record"]
        masks = replay(item, x["keep"]["pressure0"], x["edge"], n)
        for k, y in masks.items():
            score = structural((y, cut, fast), (masks["base"], cut, fast), case["dt"], case["starts"])
            require(not (y & ~bits(x["allowed"], n)).any(), "quality crossed")
            require(not score["lost"] and not score["left_long"], "peak only adds")
            rows.append(
                dict(
                    take=name, condition=condition, arm=k, echo=int(bits(item["echo"], n).sum()), **score
                )
            )
    require(len(rows) == len(ARMS) * len(lookup), "missing Run condition")
    return rows


def controls(batch, data, subset):
    records = data["loads"] if batch == "load" else [x["record"] for x in data["heldout"]]
    limits = data["repair"] if batch == "load" else [x["bounds"] for x in data["heldout"]]
    lower = {(x["group"], x["kind"]): x["nm"]["clean"][0] for x in limits}
    lookup = {(x["group"], x["kind"]): x["record"] for x in subset}
    require(len(lookup) == len(subset) == len(records) == len(lower), "missing peak case")
    counts = defaultdict(Counter)
    for case in records:
        key = case["group"], case["kind"]
        kinds = ["zero"] if case["kind"] == "zero" else ["nonzero"]
        if lower[key] > 5000000:
            kinds.append("beyond5")
        n, hz = case["n"], case["hz"]
        a, b = case["start"], case["end"]
        deep = bits(case["above3"], b - a)
        require(set(lookup[key]) == set(CONDITIONS), "missing measurement")
        for condition in CONDITIONS:
            ref = case["results"][condition]
            cut = bits(ref["edge"], n)
            item = lookup[key][condition]
            masks = replay(item, ref["pressure0"], ref["edge"], n)
            base = masks["base"][a:b]
            allowed = bits(ref["quality"], n)

            def joined(y):
                return int(y.all() and not cut[a + 1 : b].any())

            for k, full in masks.items():
                require(not (full & ~allowed).any(), "bad source")
                y = full[a:b]
                long = long_mask(full, cut, 1 / hz)[a:b]
                delta = y & ~base
                values = dict(
                    cases=1,
                    frames=b - a,
                    whole=joined(y),
                    kept=int(y.sum()),
                    whole_long=joined(long),
                    in_long=int(long.sum()),
                    added=int(delta.sum()),
                    added_above3=int((delta & deep).sum()),
                    added_whole=joined(y) - joined(base),
                    echo=int(bits(item["echo"], n)[a:b].any()),
                    echo_failed=int(bits(item["echo"], n)[a:b].any() and not joined(base)),
                    unrestricted=joined(bits(item["unrestricted"], n)[a:b]),
                )
                for kind in kinds:
                    counts[condition, kind, k].update(values)
    return [
        dict(panel=batch, condition=c, category=category, arm=k, **counts[c, category, k])
        for c in CONDITIONS
        for category in ("zero", "nonzero", "beyond5")
        for k in ARMS
    ]


def summarize(data):
    grouped = defaultdict(list)
    for x in data["peaks"]:
        grouped[x["batch"]].append(x)
    require(set(grouped) == {"source", "load", "followup"}, "mislabelled peak panel")
    checks = [r for panel in ("load", "followup") for r in controls(panel, data, grouped[panel])]
    return dict(peak_controls=checks, peak_source=sources(data["source"], grouped["source"]))
