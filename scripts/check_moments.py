"""Independently reconstruct the phase and force schedules from published indices.

This verifier consumes small CSV ledgers and never treats a feasible lower
bound or a reviewed component as an accepted clip.
"""

from __future__ import annotations

import json
from collections import defaultdict
from statistics import median

import numpy as np

if __package__:
    from . import check_gait as g
    from . import check_speed as sp
else:
    import check_gait as g
    import check_speed as sp

CLOCK = "run-gait-clock"
MOMENT = "run-gait-moments"
REG = "run-gait-register"
ARMS = ("half", "point_neighbor", "material", "near", "anywhere")
SCHEDULES = ("point", "half", "possible", "near", "unrestricted")
K = ("take", "start", "end")


def counts(row, **kw):
    for name, result in kw.items():
        g.need(int(row[name]) == result, f"{name} got {row[name]}, expected {result}")


def timing():
    name = CLOCK + "-check"
    g.provenance(name)
    trials = g.table(name + "/cases")
    columns = ("hz", "phase30", "delay30", "shape")
    group = g.distinct(trials, columns + ("arm",))
    g.need(len(group) == 384, "wrong number of clocks")
    for key in {k[:4] for k in group}:
        baseline = group[key + ("observed",)]
        test = group[key + ("continuous",)]
        g.need(
            all(baseline[k] == test[k] for k in baseline if k not in ("arm", "consistent")),
            "timing probes not paired",
        )
        n, lo, hi, rec, f = [
            int(test[k])
            for k in ("samples", "necessary_nm", "witness_nm", "reconstruction_pm", "peak_witness_mg")
        ]
        g.need(
            0 <= lo <= hi + 1 and 0 <= rec < 2000 and 0 <= f <= 4000, "impossible normal load witness"
        )
        g.need(
            0 <= int(test["shifted_long"]) <= int(test["miss"]) <= int(test["air"]) <= n,
            "wrong timing event size",
        )
        counts(test, cases=1, samples=6 * int(key[0]), consistent=int(test["possible"]))
        if not float(key[2]):
            counts(test, miss=0, possible=1)
        if test["exact_witness"] == "1":
            g.need(hi <= 1, "rounded false exactness")
    g.check_sums(trials, g.table(name + "/summary"), ("hz", "shape", "delay30", "arm"))
    return len(group) // 2


def cycles(joint, arms, bands):
    g.provenance(CLOCK)
    data = g.table(CLOCK + "/cycles")
    clock = g.distinct(data, K + ("arm",))
    source = g.distinct(g.table("run-gait/cycles"), K)
    g.need(len(clock) == len(source) * 5 == 7775, "cycle count")
    current = {}
    for name in g.TAKES:
        old, cuts = joint[name]
        state = np.frombuffer(arms[name]["settled"], np.uint8) > 0
        current[name] = (old["CJH"], state, sp.long(state, cuts), bands[name, "main"] >= 2)
    for t, a, b in source:
        y, z, long, fast = current[t]
        phases = []
        for schedule in SCHEDULES:
            row = clock[t, a, b, schedule]
            sel = slice(int(a), int(b))
            six = tuple(int(row[f"mu{i}"]) for i in range(6))
            counts(
                row,
                maximum=max(six),
                minimum=min(six),
                reference=six[0],
                accepted=int(z[sel].all()),
                source=int(all(y[sel])),
                long=int(long[sel].all()),
                fast=int(fast[sel].all()),
            )
            phases.append(six)
        g.need((np.diff(phases[1:], axis=0) <= 1).all(), "normal schedule inclusion violated")
    book = g.distinct(g.table(CLOCK + "/summary"), ("arm", "scope", "tolerance_um"))
    g.need(len(book) == 140, "timing sweep changed")
    for (arm, scope, val), row in book.items():
        conditions = {"all": {}, "fast": {"fast": "1"}, "long": {"long": "1"}, "short": {"long": "0"}}
        group = g.matching(data, arm=arm, **conditions[scope])
        limit = int(val)
        counts(
            row,
            cycles=len(group),
            reference=sum(int(r["reference"]) <= limit for r in group),
            some=sum(int(r["minimum"]) <= limit for r in group),
            all_six=sum(int(r["maximum"]) <= limit for r in group),
            none=sum(int(r["minimum"]) > limit for r in group),
        )
    return source, clock, current


def sections(current, joint):
    book = {}
    for name, (_, states, long, fast) in current.items():
        for scope, mask in (("mixed", long), ("sustained", fast & states)):
            for a, b in sp.intervals(mask, joint[name][1]):
                if b - a >= 61:
                    book[scope, name, a, b] = (0, b - a)
    seen = set()
    queue = g.matching(g.table(REG + "/queue"), scope="sustained", policy="check_load", budget="25")
    for row in queue:
        t = row["take"]
        k, a, b, left, right, credit = [
            int(row[c])
            for c in ("component", "start", "end", "clip_start", "clip_end", "component_gain")
        ]
        _, state, _, fast = current[t]
        cuts = joint[t][1]
        g.need(
            0 <= left <= a < b <= right <= len(state)
            and fast[left:right].all()
            and not state[a:b].any()
            and not any(left < c < right for c in cuts),
            "gap not comparable",
        )
        book["gap", t, a - 2, b + 2] = (k, credit)
        if k not in seen:
            g.need(credit > 0 and right - left >= 61, "gain assigned to empty component")
            book["component", t, left, right] = (k, credit)
            seen.add(k)
        else:
            g.need(credit == 0 and book["component", t, left, right][0] == k, "duplicated credit")
    g.need(len(book) == 119 and len(seen) == 11 and len(queue) == 21, "missing speed section")
    return book


def check_bounds(row, fixed):
    lo, hi, reference, npeak, error = [
        int(row[c]) for c in ("lower_nm", "upper_nm", "fixed_nm", "peak_mg", "residual_1e12")
    ]
    g.need(
        0 <= lo <= hi and 0 <= npeak <= 4000 and 0 <= error <= 100000,
        "invalid force or displacement interval",
    )
    if fixed:
        g.need(lo <= reference + 5 and 0 <= reference <= hi, "fixed trajectory outside bounds")
    else:
        g.need(reference == -1, "unexpected check on cycle")
    counts(row, samples=int(row["end"]) - int(row["start"]))
    g.need(0 <= int(row["checked"]) <= int(row["samples"]), "bad observation count")
    return [lo, hi]


def ledger(source, clock, current, joint):
    g.provenance(MOMENT)
    part = g.table(MOMENT + "/segments")
    cycles = g.table(MOMENT + "/cycles")
    segments = g.distinct(part, ("scope",) + K + ("arm",))
    periods = g.distinct(cycles, K + ("arm",))
    book = sections(current, joint)
    cost = g.distinct(g.table(MOMENT + "/incremental"), ("component", "arm", "stage"))
    g.need(len(cost) == 165, "incremental section count")
    g.need(
        len(segments) == len(ARMS) * len(book) and len(periods) == len(source) * len(ARMS),
        "missing comparisons",
    )
    for (scope, t, a, b), (k, gain) in book.items():
        box = []
        for key in ARMS:
            rec = segments[scope, t, str(a), str(b), key]
            counts(rec, component=k, gain=gain)
            box.append(check_bounds(rec, True))
            if scope == "component":
                ok = current[t][1][a:b]
                lengths = {
                    "intact": sum(ok[i - 1 : i + 2].all() for i in range(1, len(ok) - 1)),
                    "rim": int(ok[1:-1].sum()),
                    "all": b - a - 2,
                }
                last = [0, 0]
                for stage, rows in lengths.items():
                    step = cost[str(k), key, stage]
                    counts(step, equations=rows, gain=gain, start=a, end=b)
                    g.need(step["take"] == t, "incremental take")
                    now = check_bounds(step, True)
                    g.need(
                        (np.array(now) >= np.array(last) - 15).all(), "monotonicity across equation sets"
                    )
                    if stage == "all":
                        g.need(
                            all(
                                step[field] == value for field, value in rec.items() if field != "scope"
                            ),
                            "all equations must match full component",
                        )
                    last = now
        g.need((np.diff(box, axis=0) <= 12).all(), "nested force schedules decreased feasibility")
    for t, a, b in source:
        box = []
        for key in ARMS:
            rec = periods[t, str(int(a) - 1), str(int(b) + 1), key]
            ref = clock[t, a, b, "point"]
            counts(rec, **{field: int(ref[field]) for field in ("fast", "accepted", "long")})
            box.append(check_bounds(rec, False))
        g.need((np.diff(box, axis=0) <= 12).all(), "cycle schedules inconsistent")
    return part, cycles


def summary(parts, periods):
    sheet = g.distinct(g.table(MOMENT + "/summary"), ("scope", "arm", "mm"))
    g.need(len(sheet) == 180, "missing tolerance sweep")
    for (scope, key, mm), row in sheet.items():
        if scope in ("cycles", "fast_cycles"):
            group = [r for r in periods if r["arm"] == key and (scope == "cycles" or r["fast"] == "1")]
        else:
            group = g.matching(parts, arm=key, scope=scope)
        e = int(mm) * 1000000
        n = len(group)
        sets = defaultdict(list)
        for i, r in enumerate(group):
            sets[r["component"] if scope == "gap" else i].append(r)
        bad = ok = 0
        for values in sets.values():
            frames = sum(int(r.get("gain", 0)) for r in values)
            if any(int(r["lower_nm"]) > e for r in values):
                bad += frames
            if all(int(r["upper_nm"]) <= e for r in values):
                ok += frames
        lower = [int(r["lower_nm"]) for r in group]
        upper = [int(r["upper_nm"]) for r in group]
        out = sum(v > e for v in lower)
        yes = sum(v <= e for v in upper)
        counts(
            row,
            sections=n,
            frames=sum(int(r.get("gain", 0)) for r in group),
            ruled_out=out,
            feasible=yes,
            uncertain=n - out - yes,
            median_lower_nm=int(median(lower)),
            median_upper_nm=int(median(upper)),
            fixed_ruled_out=(
                -1 if scope.endswith("cycles") else sum(int(r["fixed_nm"]) > e for r in group)
            ),
            ruled_out_frames=bad,
            feasible_frames=ok,
        )
    return len(sheet)


def sensitivity(parts):
    """Hold each model fixed across all components, including the old fast clips."""
    name = "run-gait-sensitivity"
    g.provenance(name)
    models = ("reference", "mass_a", "mass_b", "centers", "extended", "combined")
    nested = ("point_neighbor", "close3", "close6", "close10", "material", "near")
    key = ("scope",) + K
    parent = g.distinct(parts, key + ("arm",))
    rows = g.table(name + "/priors")
    lookup = g.distinct(rows, key + ("arm", "model"))
    scope_keys = {k[:-1] for k in parent if k[0] in {"component", "sustained"}}
    g.need(len(scope_keys) == 17 and len(lookup) == len(scope_keys) * 6 * 6, "missing fixed models")
    for k in scope_keys:
        for model in models:
            sequence = []
            for arm in nested:
                row = lookup[(*k, arm, model)]
                lo, hi = check_bounds(dict(row, fixed_nm="-1"), False)
                ref = lookup[(*k, arm, "reference")]
                counts(
                    row,
                    component=int(ref["component"]),
                    samples=int(ref["samples"]),
                    gain=int(ref["gain"]),
                    checked=int(ref["checked"]),
                    mixed_lower_nm=int(ref["mixed_lower_nm"]),
                )
                g.need(0 <= int(row["mixed_lower_nm"]) <= lo + 10, "fixed model below family bound")
                sequence.append([lo, hi, int(row["mixed_lower_nm"])])
                if arm in ARMS and model == "reference":
                    original = parent[(*k, arm)]
                    for field, old in (
                        ("lower_nm", "fixed_nm"),
                        ("upper_nm", "upper_nm"),
                        ("mixed_lower_nm", "lower_nm"),
                        ("checked", "checked"),
                        ("component", "component"),
                        ("gain", "gain"),
                    ):
                        g.need(
                            abs(int(ref[field]) - int(original[old]))
                            <= (2 if field.endswith("_nm") else 0),
                            "reference changed in sensitivity",
                        )
            g.need((np.diff(sequence, axis=0) <= 20).all(), "schedule extension changed bounds")
    totals = g.distinct(g.table(name + "/summary"), ("arm", "scope", "mm", "model"))
    for arm in nested:
        for scope in ("component", "sustained"):
            for model in models:
                cells = [lookup[(*k, arm, model)] for k in scope_keys if k[0] == scope]
                for mm in (1, 2, 3, 5, 10):
                    cut = mm * 1000000
                    yes = [r for r in cells if int(r["upper_nm"]) <= cut]
                    no = sum(int(r["lower_nm"]) > cut for r in cells)
                    counts(
                        totals[arm, scope, str(mm), model],
                        sections=len(cells),
                        feasible=len(yes),
                        ruled_out=no,
                        uncertain=len(cells) - no - len(yes),
                        gain=sum(int(r["gain"]) for r in yes),
                        frames=sum(int(r["samples"]) for r in yes),
                        mixed_excluded=sum(int(r["mixed_lower_nm"]) > cut for r in cells),
                    )
    g.need(len(totals) == 360, "sensitivity count")
    exits = g.distinct(g.table(name + "/withdraw"), key + ("frame",))
    critical = 0
    for full, row in exits.items():
        k = full[:-1]
        rec = parent[(*k, "material")]
        lo, hi = check_bounds(row, False)
        g.need(
            int(row["start"]) <= int(row["frame"]) < int(row["end"]), "withdrawn contact outside source"
        )
        g.need(
            lo + 10 >= int(rec["lower_nm"]) and hi + 10 >= int(rec["upper_nm"]),
            "removing support improved feasibility",
        )
        g.need(int(row["low_um"]) <= int(row["min_um"]) <= int(row["max_um"]), "support envelope")
        a, b = int(row["min_us"]), int(row["max_us"])
        if a != -1 or b != -1:
            g.need(
                0 <= a <= b <= 33334 and int(rec["upper_nm"]) <= 3000000 < lo,
                "bad contact timing bounds",
            )
            critical += 1
    return len(lookup), len(exits), critical


def paired_endpoints():
    """Recount all crop and shoe panels before comparing their classifications."""
    import sys

    sys.path.insert(0, str(g.ROOT.parents[1]))
    from motionclean import gait_incline, gait_truncation, gait_visibility

    checked = 0
    for mod, suffix in (
        (gait_incline, "anchor"),
        (gait_truncation, "end"),
        (gait_visibility, "visibility"),
    ):
        panel = "run-gait-" + suffix + "-check"
        g.provenance(panel)
        fields = mod.FIELDS
        rows = g.table(panel + "/cases")
        spec = list(mod.trials())
        g.need(len(rows) == len(spec) * len(mod.ARMS), "panel length")
        for i, r in enumerate(rows):
            j, m = divmod(i, len(mod.ARMS))
            g.need(
                mod.ARMS[m] == r["arm"]
                and all(
                    (float(r[k]) == v if isinstance(v, (float, int)) else r[k] == v)
                    for k, v in zip(fields, spec[j], strict=True)
                ),
                "case ledger order",
            )
            hit, target, longhit = int(r["hit"]), int(r["target"]), int(r["long_hit"])
            g.need(0 <= longhit <= hit <= target <= int(r["frames"]), "bad exposure")
            counts(
                r,
                cases=1,
                entire=int((longhit if suffix == "anchor" else hit) == target),
                exposure=int(longhit > 0),
            )
            if suffix != "anchor":
                counts(r, frames=int(r["end"]) - int(r["first"]))
        for table_name, keys in (
            (
                "by_height",
                ("kind", "mm", "arm") if suffix == "anchor" else ("kind", "side", "mm", "arm"),
            ),
            ("summary", ("kind", "hz", "arm")),
        ) + ((("by_pitch", ("pitch_mm", "mm", "arm")),) if suffix == "visibility" else ()):
            bins = g.distinct(g.table(panel + "/" + table_name), keys)
            sums = defaultdict(lambda: defaultdict(int))
            for r in rows:
                k = tuple(r[f] for f in keys)
                for f in bins[k]:
                    if f not in keys:
                        sums[k][f] += int(r[f])
            g.need(set(sums) == set(bins), "unexpected stratum")
            for k, sub in sums.items():
                counts(bins[k], **sub)
        checked += len(spec)
    return checked


def trend_check():
    """Compare the study of gradual drift to the unmodified end-of-take masks."""
    raw = "run-gait-grade2"
    simulated = raw + "-check"
    g.provenance(raw)
    meta = g.provenance(simulated)
    from motionclean.gait_grade import FIELDS, trials

    expected = g.distinct(g.matching(g.table("run-gait-end/by_take"), arm="incomplete"), ("take",))
    for prefix, table, fields in (
        (raw, "by_take", ("family", "arm")),
        (simulated, "cases", ("kind", "grade_per_mille_or_toe_mm", "noise_um", "arm")),
    ):
        totals = g.distinct(g.table(prefix + "/summary"), fields)
        values = defaultdict(lambda: defaultdict(int))
        observations = g.table(prefix + "/" + table)
        first = prefix.replace("grade2", "grade")
        g.provenance(first)
        g.need(
            [r for r in observations if r["arm"] != "both14"] == g.table(first + "/" + table),
            "independent grade arms changed",
        )
        if prefix == raw:
            g.need(
                len(g.distinct(observations, ("take", "arm"))) == 21 * len(meta["arms"]),
                "missing slope arm",
            )
        else:
            expected_order = list(trials())
            g.need(len(observations) == len(expected_order) * len(meta["arms"]), "incomplete slope grid")
        for i, r in enumerate(observations):
            if prefix == raw:
                row = expected[r["take"],]
                counts(
                    r,
                    long_frames=int(row["two_seconds"]),
                    kept=int(row["kept"]),
                    frames=int(row["frames"]),
                )
            else:
                k, j = divmod(i, len(meta["arms"]))
                g.need(
                    r["arm"] == meta["arms"][j]
                    and all(
                        (float(r[key]) == v if isinstance(v, (float, int)) else r[key] == v)
                        for key, v in zip(FIELDS, expected_order[k], strict=True)
                    ),
                    "grade grid order",
                )
            g.need(
                0 <= int(r["long_hits"]) <= int(r["overlaps"]) <= int(r["marked"]) <= int(r["frames"]),
                "invalid trend overlap",
            )
            counts(
                r,
                cases=1,
                any_hit=int(int(r["overlaps"]) > 0),
                long_case=int(int(r["long_frames"]) > 0),
                long_alert=int(int(r["long_hits"]) > 0),
            )
            key = tuple(r[k] for k in fields)
            for field in totals[key]:
                if field not in fields:
                    values[key][field] += int(r[field])
        g.need(set(values) == set(totals), "trend groups")
        for k, v in values.items():
            counts(totals[k], **v)
    return len(expected_order)


def proof():
    joint = g.decode()
    masks = g.decode_panel("run-gait-change", joint)
    bands = sp.band_map(joint)
    trial_count = timing()
    source, clock, current = cycles(joint, masks, bands)
    p, c = ledger(source, clock, current, joint)
    fixed, withdrawn, time = sensitivity(p)
    return dict(
        paired_timings=trial_count,
        fixed_model_schedules=fixed,
        withdrawals=withdrawn,
        intervals=time,
        paired_endpoints=paired_endpoints(),
        trend_controls=trend_check(),
        phase_evaluations=len(clock),
        gait_schedules=len(c),
        section_schedules=len(p),
        incremental_schedules=165,
        sweeps=summary(p, c),
    )


if __name__ == "__main__":
    print(json.dumps(proof(), indent=2))
