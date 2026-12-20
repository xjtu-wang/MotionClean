"""Summarize measurement × injected-load pairs without treating samples as independent."""

from __future__ import annotations

import numpy as np

from motionclean.run_gait_report import long_mask
from motionclean.tolerance_controls import cases
from scripts.noise_boundary import KEYS
from scripts.noise_heldout import jobs
from scripts.noise_loads import CONDITIONS, METHODS
from scripts.noise_tables import decisions, structural
from scripts.tolerance_inputs import bits, require


def confirmations(alerts, n, q, edge):
    require(set(alerts) == set(KEYS), "unexpected alert methods")
    masks = {key: bits(alerts[key], n) for key in KEYS}
    for mask in masks.values():
        require(not (mask & ~q).any(), "alert crosses a quality break")
    for a, b in zip(KEYS[1:-1], KEYS[2:], strict=True):
        require(not (masks[b] & ~masks[a]).any(), "inconsistent pair flags")
    # Cut on i separates i-1 from i. Every flagged centre or interior sample
    # must have both valid links in the same continuous span.
    invalid = ~q[1:] | ~q[:-1] | edge[1:]
    largest = masks["single10"] | masks["pair05"]
    require(
        not (largest[0] or largest[-1] or ((largest[:-1] | largest[1:]) & invalid).any()),
        "alert spans an invalid edge",
    )
    return masks


def loads(records, solutions, checks, *, followup=False):
    want = {
        (spec[-1], spec[1]): spec for spec in (jobs() if followup else cases()) if spec[0] == "forces"
    }
    inputs = {(r["group"], r["kind"]): r for r in records}
    require(len(inputs) == len(records) and inputs.keys() == want.keys(), "load panel incomplete")
    alerts = {(r["group"], r["kind"]): r["alerts"] for r in checks}
    require(len(alerts) == len(checks) and alerts.keys() == want.keys(), "missing alerts")
    margins = {(r["group"], r["kind"]): r for r in solutions}
    require(len(margins) == len(solutions) and margins.keys() == want.keys(), "missing load bounds")
    detail = []
    for (group, kind), p in want.items():
        row = inputs[group, kind]
        n, hz, a, b = [row[k] for k in ("n", "hz", "start", "end")]
        require(
            (hz, row["phase"], row["gap_mm"], row["airtime"]) == (p[2], p[3], round(p[4] * 1000), p[5]),
            "load case changed",
        )
        require(
            n == 6 * hz and 0 < a < b < n and set(row["results"]) == set(CONDITIONS),
            "missing shifted load",
        )
        require((row["delta_mm"] == 0) == (kind == "zero"), "inconsistent force ground truth")
        bounds = margins[group, kind]
        require(
            all(bounds[name] == row[name] for name in ("phase", "hz", "start", "end", "delta_mm"))
            and bounds["margin"] == round(hz / 10)
            and set(bounds["nm"]) == set(CONDITIONS),
            "different force reconstruction",
        )
        ideal_lo, ideal_hi = bounds["nm"]["clean"]
        deep = bits(row["above3"], b - a)
        z = inputs[group, "zero"]
        for k in ("hz", "n", "start", "end", "above3", "phase", "gap_mm", "airtime"):
            require(row[k] == z[k], "different paired timing or original feet")
        clean = {}
        for condition in CONDITIONS:
            lo, hi = bounds["nm"][condition]
            require(
                0 <= lo <= hi and hi <= ideal_hi + 3000002 and ideal_lo <= lo + 3000002,
                "invalid noise or bounds",
            )
            if kind == "zero":
                require(ideal_hi <= 2 and hi <= 3000002, "missing ballistic witness")
            record = row["results"][condition]
            edges = bits(record["edge"], n)
            q = bits(record["quality"], n)
            require(set(record) == {"quality", "edge", *METHODS}, "load keys")
            flags = confirmations(alerts[group, kind][condition], n, q, edges)
            base = bits(record["incomplete"], n)[a:b]
            no_cut = not edges[a + 1 : b].any()
            base_whole = int(base.all() and no_cut)
            prior = np.zeros(n, bool)
            for method in METHODS:
                y = bits(record[method], n)
                require(not (prior & ~y).any() and not (y & ~q).any(), "non-nested load decisions")
                prior = y
                kept = y[a:b]
                long = long_mask(y, edges, 1 / hz)[a:b]
                whole = int(kept.all() and no_cut)
                good = int(whole and long.all())
                if condition == "clean":
                    clean[method] = kept, whole, long
                old, old_whole, was_long = clean[method]
                detail.append(
                    dict(
                        group=group,
                        kind=kind,
                        hz=hz,
                        airtime=p[5],
                        phase=round(p[3], 8),
                        gap_mm=row["gap_mm"],
                        peak_mm=row["delta_mm"],
                        condition=condition,
                        tier=method,
                        true_lower_mm=ideal_lo / 1e6,
                        true_upper_mm=ideal_hi / 1e6,
                        measured_lower_mm=lo / 1e6,
                        measured_upper_mm=hi / 1e6,
                        cases=1,
                        frames=b - a,
                        clean_source=int(q[a:b].all()),
                        kept=int(kept.sum()),
                        whole=whole,
                        long_frames=int(long.sum()),
                        whole_long=good,
                        partial=int(not whole and kept.any()),
                        became_whole=whole * (1 - old_whole),
                        lost_whole=(1 - whole) * old_whole,
                        entered=int((kept & ~old).sum()),
                        lost=int((old & ~kept).sum()),
                        entered_long=int((long & ~was_long).sum()),
                        lost_long=int((was_long & ~long).sum()),
                        above3=int(deep.sum()),
                        above3_kept=int((deep & kept).sum()),
                        above3_long=int((deep & long).sum()),
                        extra_whole=whole * (1 - base_whole),
                        extra=int((kept & ~base).sum()),
                        extra_above3=int((deep & kept & ~base).sum()),
                        **{key + "_alert": int(mask[a:b].any()) for key, mask in flags.items()},
                        **{key + "_whole": whole * int(mask[a:b].any()) for key, mask in flags.items()},
                        **{
                            key + "_whole_long": good * int(mask[a:b].any())
                            for key, mask in flags.items()
                        },
                        **{
                            key + "_overlap": int((mask[a:b] & kept).sum())
                            for key, mask in flags.items()
                        },
                        **{
                            key + "_overlap_long": int((mask[a:b] & long).sum())
                            for key, mask in flags.items()
                        },
                    )
                )
    summary = []
    columns = list(detail[0])[list(detail[0]).index("cases") :]
    for method in METHODS:
        for key in CONDITIONS:
            arm = [r for r in detail if (r["condition"], r["tier"]) == (key, method)]
            for label in (
                "zero",
                "nonzero",
                "over10",
                "beyond3",
                "beyond5",
                *(dict.fromkeys(k for _, k in want if k != "zero")),
            ):
                if label == "nonzero":
                    take = [r for r in arm if r["kind"] != "zero"]
                elif label == "over10":
                    take = [r for r in arm if r["peak_mm"] > 10]
                elif label in ("beyond3", "beyond5"):
                    take = [r for r in arm if r["true_lower_mm"] > int(label[-1])]
                else:
                    take = [r for r in arm if r["kind"] == label]
                require(len(take) > 0, "empty group")
                total = {k: sum(x[k] for x in take) for k in columns}
                require(total["whole"] + total["partial"] <= total["cases"], "load denominator")
                summary.append(dict(tier=method, condition=key, category=label, **total))
    label = "followup" if followup else "load"
    return {label + "_summary": summary, label + "_trials": detail}


def sensitivity(raw, checks):
    lookup = {(r["take"], r["condition"]): r for r in checks}
    require(len(lookup) == len(checks) == len(raw), "real alert count")
    result = []
    for item in raw:
        ref = lookup[item["take"], item["condition"]]
        require(item["source"] == ref["source"], "different recording")
        choices = {name: (y, c, f) for name, y, c, f in decisions(item)}
        q = choices["base"][0]
        c = choices["incomplete"][1]
        flags = confirmations(ref["alerts"], item["n"], q, c)
        for method in METHODS:
            keep, edges, fast = choices[method]
            require(np.array_equal(c, edges), "clock mismatch")
            for key, mask in flags.items():
                m = structural((keep & ~mask, c, fast), choices[method], item["dt"], item["starts"])
                require(m["entered_long"] == 0 and m["gained"] == 0, "review can only remove")
                result.append(
                    dict(
                        take=item["take"],
                        condition=item["condition"],
                        tier=method,
                        alert=key,
                        triggered=int(mask.sum()),
                        **m,
                    )
                )
    return result
