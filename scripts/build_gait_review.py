"""Publish the four-take review using only de-identified evidence and frame indices."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import check_gait as g
    from . import check_register as register
    from . import check_speed as speed
    from . import gait_priority as priority
    from . import gait_witnesses as witnesses
else:
    import check_gait as g
    import check_register as register
    import check_speed as speed
    import gait_priority as priority
    import gait_witnesses as witnesses

PATH = g.ROOT / "gait-review.html"
CHOICES = {
    "": (*g.PRIMARY, "net"),
    "-series": ("one", "chain2", "chain3", "union", "phase", "phase_near"),
    "-bounds": ("bounded",),
    "-air": ("air",),
    "-change": ("settled",),
    "-anchor": ("bracketed_low", "stationary"),
    "-end": ("truncated", "incomplete"),
}
TIERS = ("no_new", "consensus", "no_dispute")


def restrict(ms, mask, cuts):
    out = {}
    last = np.zeros(len(mask), bool)
    for tier in TIERS:
        x = ms[tier] & mask
        for a, b in speed.intervals(x, cuts):
            if not ms["contact"][a:b].any():
                x[a:b] = False
        g.need(not (last & ~x).any(), "nested consensus masks")
        last = x
        out[tier] = x
    return out


FLAGS = (
    "contact",
    "fast",
    "center",
    "nominal",
    "high",
    "strong",
    "shared14",
    "shared45",
    "disputed",
    "rejected",
    "assigned",
    "no_new",
    "no_dispute",
    "consensus",
)


def pack(x):
    # The only per-sample values released here are categorical decisions.
    return base64.b64encode(np.packbits(np.asarray(x, dtype=bool), bitorder="little")).decode("ascii")


def controlled_examples():
    """Use independently regenerated controls in addition to original take timelines."""
    data = json.loads((g.ROOT / "run-gait-control-summary.json").read_text("utf-8"))
    checks = {}
    for key, n, count in (("flight", 12, 137), ("low", 60, 685), ("perturbed", 1032, 7173)):
        for name, row in data["controls"][key].items():
            g.need(row["cases"] == n and row["frames"] == count, "control count")
            g.need(0 <= row["complete_long"] <= row["complete"] <= row["exposed"] <= n, "whole controls")
            g.need(
                row["exposed_long"] <= row["exposed"] and row["gained"] <= row["raw"],
                "both denominators",
            )
            g.need(0 <= row["long"] <= row["raw"] <= count, "control coverage")
            g.need(
                row["new_long"] <= row["long"] and row["complete_long"] <= row["exposed_long"] <= n,
                "exposure",
            )
            checks.setdefault(name, {})[key] = row
    g.need(len(checks) == 6 and all(len(r) == 3 for r in checks.values()), "missing comparisons")
    # Compare the new full-source replay with the sealed original control tables.
    if __package__:
        from .check_gait_ambiguity import jobs
    else:
        from check_gait_ambiguity import jobs
    raw = list(jobs())
    for label in ("flight", "low", "perturbed"):
        rows = [row for row, _, k in raw if k == label]
        for arm in ("original", "incomplete"):
            measured = checks[arm][label]
            for field, key in (
                ("raw", "kept"),
                ("complete", "full"),
                ("long", "long"),
                ("new_long", "exposed"),
            ):
                actual = sum(int(row[arm + "_" + key]) for row in rows)
                g.need(measured[field] == actual, f"inconsistent control {arm} {label} {field}")
            for field, suffix in (("exposed", "kept"), ("exposed_long", "long")):
                g.need(
                    measured[field] == sum(int(row[arm + "_" + suffix]) > 0 for row in rows),
                    "partial controls",
                )
            g.need(
                measured["complete_long"] == sum(row[arm + "_long"] == row["frames"] for row in rows),
                "whole controls",
            )
    return checks


def obstacles():
    data = json.loads((g.ROOT / "run-gait-obstacles.json").read_text("utf-8"))
    g.need(data["takes"] == 17 and data["authority"] == "review_only", "obstacle scope")
    rows = g.matching(g.table("run-gait-end/exposure"), family="obstacles", arm="incomplete")
    known = data["totals"]["incomplete"]
    g.need(len(known) == len(rows), "obstacle references")
    for row in rows:
        for k, v in known[row["reference"]].items():
            g.need(int(row[k]) == v, "obstacle reference mismatch")
    for arm, refs in data["totals"].items():
        for ref, row in refs.items():
            hits = [r for r in data["windows"] if r["arm"] == arm and r["reference"] == ref]
            g.need(sum(r["gained"] for r in hits) == row["gain"], "unexplained gain")
            g.need(sum(r["new_long"] for r in hits) == row["new_long"], "unexplained long coverage")
    return data["totals"]


def prepare():
    joint = g.decode()
    views = {tag: g.decode_panel(g.GAIT + tag, joint) for tag in CHOICES}
    for sub in ("register", "speed", "clock", "moments", "sensitivity"):
        g.provenance(g.GAIT + "-" + sub)
    bands = speed.band_map(joint)
    meta, sources = register.source_masks(joint)
    index = register.fetch("clips")
    records = register.fetch("requests")
    queue = g.matching(register.fetch("queue"), scope="sustained", policy="check_load", budget="25")
    moments = g.matching(g.table("run-gait-moments/segments"), scope="component")
    fixed = g.matching(g.table("run-gait-sensitivity/priors"), scope="component")
    components = []
    baseline = 0
    cycles = g.table("run-gait/cycles")
    flights = g.table("run-gait/flights")
    table = {}
    for name in g.TAKES:
        ms = sources[name]
        source, cuts = joint[name]
        dt = float(meta[name,]["dt"])
        n = len(source["CJH"])
        freq = bands[name, "main"]
        parent = np.frombuffer(views["-change"][name]["settled"], np.uint8) > 0
        g.need(np.array_equal(parent, ms["bounded_foot"]), "review ledger must be regenerated")
        g.need(np.array_equal(freq >= 2, ms["fast"]), "mismatched fast frame")
        by_arm = {a: pack(views[tag][name][a]) for tag, keys in CHOICES.items() for a in keys}
        final = np.frombuffer(views["-end"][name]["incomplete"], np.uint8) > 0
        tiers = restrict(ms, final, cuts)
        base = np.frombuffer(source["CJH"], np.uint8) > 0
        more, evidence = witnesses.audit(
            name,
            ms,
            base,
            final,
            tiers,
            cuts,
            g.matching(cycles, take=name),
            g.matching(flights, take=name),
            dt,
            freq >= 2,
        )
        components.extend(priority.evidence(name, final, more["cycle_all"], ms, cuts, dt, evidence))
        baseline += int(speed.long(base, cuts, dt).sum())
        same, _ = witnesses.equal_cost(name, ms, base, final, more["cycle_all"], cuts, dt)
        by_arm.update({k: pack(x) for k, x in {**tiers, **more, **same}.items()})
        gaps = [
            [
                int(row["scope"] == "sustained"),
                int(row["start"]),
                int(row["end"]),
                row["route"],
                row["tags"],
            ]
            for row in g.matching(records, take=name)
        ]
        spans = [
            [int(r["start"]), int(r["end"]), float(r["shift_z_m"])]
            for r in g.matching(index, take=name, arm="bounded_foot")
        ]
        g.need([(a, b) for a, b, _ in spans] == speed.intervals(parent, cuts), "wrong span index")
        table[name] = dict(
            n=n,
            cuts=sorted(i for i in cuts if i),
            dt=dt,
            sha256=meta[name,]["sha256"],
            arms=by_arm,
            joins=[
                [
                    r[k]
                    for k in (
                        "start",
                        "end",
                        "max_votes",
                        "start_cycle",
                        "end_cycle",
                        "complete_evidence",
                        "flight_votes",
                        "unassigned",
                    )
                ]
                for r in evidence
            ],
            flags={k: pack(ms[k]) for k in FLAGS},
            bands="".join(str(x + 1) for x in freq),
            gaps=gaps,
            clips=spans,
        )
    g.need(sum(v["n"] for v in table.values()) == 28960, "unexpected source length")
    proposals = []
    for r in queue:
        if int(r["component_gain"]) == 0:
            continue
        k = r["component"]
        values = {
            a["arm"]: [int(a[c]) / 1e6 for c in ("lower_nm", "upper_nm")]
            for a in g.matching(moments, component=k)
        }
        g.need(len(values) == 5, "missing load calendar")
        for case in g.matching(fixed, component=k):
            if case["arm"].startswith("close") and case["model"] == "reference":
                values[case["arm"]] = [int(case[c]) / 1e6 for c in ("mixed_lower_nm", "upper_nm")]
            values[case["arm"] + "/" + case["model"]] = [
                int(case[c]) / 1e6 for c in ("lower_nm", "upper_nm")
            ]
        g.need(len(values) == 44 and all(values.values()), "missing model schedules")
        proposals.append(
            dict(
                take=r["take"],
                id=int(k),
                left=int(r["clip_start"]),
                right=int(r["clip_end"]),
                target=int(r["component_gain"]),
                bounds=values,
                checks=[[int(z["start"]), int(z["end"])] for z in g.matching(queue, component=k)],
            )
        )
    g.need(len(proposals) == 11 and sum(v["target"] for v in proposals) == 711, "review denominator")
    by_policy = {}
    for r in priority.plans(components, baseline)["frontier"]:
        key = r["policy"]
        choice = by_policy.setdefault(key, dict(pick=None, plans=[]))
        if r["picked"]:
            choice["pick"] = r["budget"]
        checks = [
            [sorted(table).index(v.split(".")[0]), int(v.split(".")[1])]
            for v in r["checks"].split("|")
            if v
        ]
        g.need(len(checks) == r["budget"], "check count")
        choice["plans"].append([r["frames"], r["review_frames"], r["components"], checks])
    return dict(
        takes=table,
        proposals=proposals,
        priorities=by_policy,
        cjh=baseline,
        controls=controlled_examples(),
        obstacles=obstacles(),
    )


def generate(check=False):
    template = Path(__file__).with_name("gait_review.html").read_text("utf-8")
    g.need(template.count("__PAYLOAD__") == 1, "template placeholder")
    payload = json.dumps(
        prepare(), sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    html = template.replace("__PAYLOAD__", payload.replace("<", "\\u003c"))
    if check:
        g.need(PATH.read_text("utf-8") == html, "rebuild review with scripts/build_gait_review.py")
    else:
        PATH.write_text(html, encoding="utf-8")
    print(PATH.relative_to(g.ROOT.parents[1]), len(html.encode()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    generate(**vars(parser.parse_args()))
