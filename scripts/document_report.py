"""Pure reductions for the A and scene comparisons. All joins use original IDs."""

from __future__ import annotations

import csv
import itertools
from collections import Counter, defaultdict

import numpy as np

from motionclean.core import ranges
from motionclean.lafan_report import KINDS, ROOT, read_refs
from motionclean.run_gait_report import long_mask
from motionclean.wrench_report import split
from scripts.tolerance_inputs import bits, require

SOFT = ("floor", "slip", "penetration", "hover")
CELLS = ("both", "doc_only", "current_only", "neither")


def unpack(r):
    return {k: bits(v, r["n"]) for k, v in r["flags"].items()}


def gated(y, cut, dt, seconds=1):
    """Rebuild without rounding 30.0003 frames down. A cut is before the sample."""
    a, b = split(y, cut)
    ok = (b - a) * dt >= seconds - 1e-9
    d = np.zeros(len(y) + 1, int)
    np.add.at(d, a[ok], 1)
    np.add.at(d, b[ok], -1)
    return d.cumsum()[:-1] > 0


def cells(old, now, domain=None):
    if domain is None:
        domain = np.ones_like(old)
    if not (
        old.dtype == now.dtype == domain.dtype == bool
        and old.shape == now.shape == domain.shape
        and old.ndim == 1
    ):
        raise ValueError("unaligned source masks")
    c = np.bincount((2 * old + now)[domain], minlength=4)
    return dict(zip(CELLS, map(int, c[::-1]), strict=True))


def structural(y, edge, dt):
    a, b = split(y, edge)
    n = b - a
    short = n * dt < 1 - 1e-9
    long = n * dt >= 2 - 1e-9
    return dict(
        kept=int(y.sum()),
        clips=len(n),
        short=int(short.sum()),
        short_frames=int(n[short].sum()),
        singles=int((n == 1).sum()),
        long_clips=int(long.sum()),
        long_frames=int(n[long].sum()),
    )


def modes(d, dt):
    """Do not let a surface change affect the quality-only counts."""
    doc, now = d["doc_cut"], d["now_cut"]
    plane = now | d["floor_change"]
    for k in ("doc", "now"):
        expected = gated(d[k], d[k + "_cut"], dt)
        np.testing.assert_array_equal(expected, d[k + "1"])
    matched = {}
    for label, c in (("doc", doc), ("now", now)):
        for ending in ("v4", "flat"):
            key = label + "1_" + ending
            gate = c if ending == "v4" else c | d[label + "1_plane"]
            matched[key] = (gated(d[key], gate, dt), gate)
    np.testing.assert_array_equal(matched["doc1_v4"][0], d["doc_native"])
    variants = {
        "doc": (d["doc"], doc),
        "now": (d["now"], now),
        "doc1": (d["doc1"], doc),
        "now1": (d["now1"], now),
        "doc_nogate": (d["doc_nogate"], doc),
        "doc_before_final": (d["doc_before_final"], doc),
        "doc_native": (d["doc_native"], doc),
        "now_flat": (d["now_flat"], plane),
        "now_flat1": (gated(d["now_flat"], plane, dt), plane),
        "now_no_d": (d["current_no_d"], plane),
        **matched,
    }
    for prefix, c in (("both", doc | now), ("free", np.zeros_like(doc))):
        variants[prefix + "_doc"] = (d[prefix + "_doc"], c)
        variants[prefix + "_now"] = (d[prefix + "_now"], c | d[prefix + "_plane"])
    return variants


def to_rows(d, columns):
    return [{**dict(zip(columns, k, strict=True)), **v} for k, v in sorted(d.items())]


def by_group(rows, keys, ignore=("take", "family")):
    tally = defaultdict(Counter)
    for r in rows:
        tally[tuple(r[k] for k in keys)].update(
            {k: v for k, v in r.items() if k not in ignore and k not in keys}
        )
    return to_rows(tally, keys)


def masks_from_events(r):
    events = {}
    for coding, spans in r["events"].items():
        side, act, kind, reason = coding.split("/")
        if act in ("cut", "hint", "missing"):
            continue
        require(act in ("review", "invalidate"), "unexpected action")
        flag = np.zeros(r["n"], bool)
        for a, b in spans:
            require(0 <= a < b <= len(flag), "event outside source")
            flag[a:b] = True
        events[side, kind, reason] = events.get((side, kind, reason), False) | flag
    return events


def reads(masks, index):
    return " + ".join(sorted(k for k, v in masks.items() if v[index].any())) or "-"


def reasons(r, d, events):
    old = {reason: z for (side, _, reason), z in events.items() if side == "doc"}
    new = {reason: z for (side, _, reason), z in events.items() if side == "now"}
    for k, raw in (("doc", old), ("now", new)):
        rejected = np.zeros(r["n"], bool)
        for q in raw.values():
            rejected |= q
        np.testing.assert_array_equal(rejected, ~d[k])
    return old, new


def foot_witnesses(r, f, s, flat, edge):
    """Require the full 6-pose warning within one output interval."""
    require(r["source"] == f["sha256"] and f["take"] == r["take"], "bad foot join")
    lo = long_mask(flat, edge, r["dt"])
    w = f["width"]
    windows = Counter()
    inside, opp10, opp20, dual = [np.zeros_like(s) for _ in range(4)]
    allrows = []
    observed = np.zeros((2, len(s)), bool)
    for i, leg, _, _, _ in f["windows"]:
        observed[leg, i : i + w] = True
    np.testing.assert_array_equal(observed.any(0), s)
    for i, leg, travel, d, rel in f["windows"]:
        j = i + w
        whole = lo[i:j].all() and not edge[i + 1 : j].any()
        small = min((x for x, h in zip(d, rel, strict=True) if h <= 35), default=np.inf)
        if whole:
            inside[i:j] = True
            opp10[i:j] |= small <= 10
            opp20[i:j] |= small <= 20
            dual[i:j] |= observed[1 - leg, i:j]
        allrows.append(
            dict(
                take=r["take"],
                start=i,
                end=j,
                side="LR"[leg],
                ankle_mm=travel[0],
                toe_mm=travel[1],
                opposite_ankle_range=d[0],
                opposite_toe_range=d[1],
                relative_ankle_z=rel[0],
                relative_toe_z=rel[1],
                stable20=int(small <= 20),
                whole_R2_long=int(whole),
            )
        )
    windows.update(
        flagged=int(s.sum()),
        flat=int((s & flat).sum()),
        long=int((s & lo).sum()),
        contained=int(inside.sum()),
        stationary10=int(opp10.sum()),
        stationary20=int(opp20.sum()),
        bilateral=int(dual.sum()),
    )
    return allrows, windows


def ref_masks(r, refs, d):
    def z():
        return np.zeros(r["n"], bool)

    timeline = defaultdict(z)
    for e in refs:
        if e["cohort"] == "revised":
            continue
        a, b = e["start"], e["end"]
        if e["kind"] in KINDS:
            for tag in ("transfers", "transfers_" + e["cohort"], e["kind"]):
                timeline[tag][a:b] = True
        elif e["kind"] in ("kneel", "high_interior"):
            timeline[e["kind"]][a:b] = True
    if r["family"] == "obstacles":
        for k in ("three_up", "three_down", "split_raw_35_10"):
            timeline[k] = d[k]
    return timeline


def document_rows(raw, feet, current):
    data = {r["take"]: r for r in raw}
    with (ROOT / "results" / "by_take.csv").open(newline="") as f:
        reference = {x["take"]: x for x in csv.DictReader(f)}
    require(set(data) == set(reference) and len(raw) == len(data) == 77, "incomplete archive")
    refs = read_refs(ROOT, {k: dict(frames=r["n"]) for k, r in data.items()})
    foot = {r["take"]: r for r in feet}
    require(set(foot) == set(data) and len(feet) == len(data), "incomplete foot observations")
    pairs, measures, events, risk, rank, examples = [], [], [], [], [], []
    geometry = []
    observed = []
    tracks = {}
    attr = defaultdict(Counter)
    for t, r in data.items():
        d = unpack(r)
        dt, n = r["dt"], r["n"]
        ident = dict(take=t, family=r["family"])
        for k, x in (
            ("frames", n),
            ("quality", d["now"].sum()),
            ("invalid", d["now_invalid"].sum()),
            ("review", d["now_review"].sum()),
            ("raw_pass", d["doc"].sum()),
            ("raw_a", d["doc1"].sum()),
            ("local_kept", d["now_flat"].sum()),
            ("local_b", d["free_now"].sum()),
            ("cuts", d["now_cut"].sum()),
            ("document", d["doc_native"].sum()),
            ("legacy_kinematic", d["doc_kin"].sum()),
        ):
            require(x == int(reference[t][k]), f"{t} mismatch with archived count {k}")
        all_frames = np.ones(n, bool)
        eligible = d["doc"] & d["now"]
        known = eligible & d["both_v4_kinematic_available"]
        for k in ("now", "doc"):
            np.testing.assert_array_equal(~d[k], d[k + "_invalid"] | d[k + "_review"])
            require(not (d[k + "_invalid"] & d[k + "_review"]).any(), "mixed state")
        arms = modes(d, dt)
        if t in current:
            new, cut = current[t]
            for key in ("original", "cycle_all", "incomplete", "practical_solved5"):
                require(not (new[key] & ~d["now"]).any(), "quality bypass")
                arms[key] = (new[key], cut)
        tracks[t] = arms
        for k, (y, c) in arms.items():
            measures.append(dict(**ident, method=k, n=n, **structural(y, c, dt)))
        test = [
            ("A", "doc", "now", all_frames),
            ("A_1s", "doc1", "now1", all_frames),
            ("native", "doc_native", "now_flat", all_frames),
            ("ungated", "doc_nogate", "now_flat", all_frames),
            ("matched", "doc1_v4", "now1_flat", all_frames),
            ("post_1s", "doc_native", "now_flat1", all_frames),
            ("same_A", "both_doc", "both_now", eligible),
            ("same_observable", "both_doc", "both_now", known),
            ("no_A", "free_doc", "free_now", all_frames),
            ("same_doc_A", "doc1_v4", "doc1_flat", d["doc1"]),
            ("same_now_A", "now1_v4", "now1_flat", d["now1"]),
        ]
        if t in current:
            test.extend(
                [
                    ("vs_R2_" + k, "now_flat", k, all_frames)
                    for k in ("original", "cycle_all", "incomplete", "practical_solved5")
                ]
            )
            test.extend(
                [
                    ("trial_" + k, "doc_native", k, all_frames)
                    for k in ("original", "cycle_all", "incomplete", "practical_solved5")
                ]
            )
        for what, a, b, den in test:
            x, y = arms[a][0], arms[b][0]
            cells4 = cells(x, y, den)
            pairs.append(dict(**ident, view=what, n=int(den.sum()), **cells4))
        pairs.append(dict(**ident, view="cut", n=n - 1, **cells(d["doc_cut"][1:], d["now_cut"][1:])))
        for a, b in itertools.product(("pass", "review", "invalid"), repeat=2):
            x = d["doc" if a == "pass" else "doc_" + a]
            y = d["now" if b == "pass" else "now_" + b]
            attr["state", a, b, r["family"]].update(frames=int((x & y).sum()))
        labels = masks_from_events(r)
        reasons_doc, reasons_now = reasons(r, d, labels)
        y, edge = arms["now_flat"]
        lo = long_mask(y, edge, dt)
        affected = np.zeros(n, bool)
        for (a, kind, name), flag in labels.items():
            other = "now" if a == "doc" else "doc"
            extra = flag & d[other]
            if kind in SOFT:
                affected |= extra
            events.append(
                dict(
                    **ident,
                    side=a,
                    group=kind,
                    cause=name,
                    all=int(flag.sum()),
                    exclusive=int(extra.sum()),
                    current_flat=int((extra & y).sum()),
                    current_long=int((extra & lo).sum()),
                    old_export=int((extra & d["doc_native"]).sum()),
                )
            )
        recovered = ~d["doc"] & d["now"]
        rank.append(
            dict(
                **ident,
                quality_extra=int(recovered.sum()),
                foot=int((affected & recovered).sum()),
                also_flat=int((y & recovered).sum()),
                also_long=int((lo & recovered).sum()),
            )
        )
        slip = reasons_doc.get("two_end_slide", np.zeros(n, bool))
        detail, tot = foot_witnesses(r, foot[t], slip, y, edge)
        geometry.extend(detail)
        observed.append(dict(**ident, **tot))
        # First blocking term is an ordered accounting, never an ablation.
        why = [
            ("quality", ~d["now"]),
            ("surface", d["current_terrain"]),
            ("guard", d["current_edge"]),
            ("interaction", d["current_asset"]),
            ("policy", d["current_policy"]),
            ("slide", d["current_slide"]),
            ("force", d["current_conflict"]),
            ("no_support", d["current_unavailable"]),
        ]
        lost = d["doc_native"] & ~y
        for reason, cause in why:
            hit = lost & cause
            attr["scene", "doc_only", reason, r["family"]].update(frames=int(hit.sum()))
            lost = lost & ~cause
        require(not lost.any(), "unexplained flat losses")
        gain = ~d["doc_native"] & y
        for reason, cause in (
            ("quality", ~d["doc"]),
            ("length_A", ~d["doc1"]),
            ("v4", ~d["doc_before_final"]),
            ("length_B", ~d["doc_native"]),
        ):
            hit = gain & cause
            attr["scene", "current_only", reason, r["family"]].update(frames=int(hit.sum()))
            gain = gain & ~cause
        for key, z in ref_masks(r, refs.get(t, ()), d).items():
            for view, x, w in (
                ("A", d["doc"], d["now"]),
                ("flat", d["doc_native"], y),
                ("no_A", d["free_doc"], d["free_now"]),
            ):
                risk.append(dict(**ident, zone=key, view=view, n=int(z.sum()), **cells(x, w, z)))
        for j, mode in enumerate((recovered, d["doc"] & ~d["now"], ~d["doc"] & ~d["now"])):
            for a, b in ranges(mode, cut_edges=d["doc_cut"] | d["now_cut"]):
                sl = slice(a, b)
                examples.append(
                    dict(
                        take=t,
                        start=a,
                        end=b,
                        cell=("current_only", "doc_only", "neither")[j],
                        doc=reads(reasons_doc, sl),
                        now=reads(reasons_now, sl),
                        document=int(d["doc_native"][sl].sum()),
                        flat=int(y[sl].sum()),
                        long=int(lo[sl].sum()),
                    )
                )
    return tracks, dict(
        doc_by_take=pairs,
        doc_cross=by_group(pairs, ["view"]),
        doc_families=by_group(pairs, ["view", "family"]),
        doc_lengths=by_group(measures, ["method"]),
        doc_spans_by_take=measures,
        doc_reasons=by_group(events, ["side", "group", "cause"]),
        doc_effect=rank,
        doc_stage=to_rows(attr, ("level", "old", "result", "family")),
        doc_references=by_group(risk, ["zone", "view"]),
        doc_examples=examples,
        doc_foot=observed,
        doc_windows=geometry,
    )


def site_range(mode, center, panel):
    """Half-open changed range, or the two retained endpoints of a seam."""
    if mode in ("explicit", "missing", "step_80"):
        return center - 1, center + 1
    if mode == "repeat":
        return center, center + 3
    radius = 0
    if mode.startswith("jitter_"):
        radius = 44 if panel == "aligned" else 4
    elif mode.startswith("shelf_") or mode.startswith("drift_"):
        radius = 29
    elif mode.startswith("pulse_"):
        radius = 3
    return center - radius, center + radius + 1


def challenge_stats(observations, baselines):
    rows = []
    bank = {}
    for r in observations:
        name = r["take"]
        panel = r["panel"]
        mode = r["mode"]
        baseline = baselines[name]
        before = unpack(baseline)
        flags = unpack(r)
        skipped = mode in ("explicit", "missing")
        change = np.array(r["sites"])
        src = change + np.arange(len(change)) if skipped else change
        if mode == "clean":
            for k, arr in flags.items():
                np.testing.assert_array_equal(arr, before[k])
            bank[name] = src
        else:
            np.testing.assert_array_equal(src, bank[name])
        require((np.diff(src) > 80).all() and baseline["n"] == r["n"] + skipped * len(change), "overlap")
        kept = np.ones(baseline["n"], bool)
        if skipped:
            kept[src] = False
        for view, (doc, now) in [("A", ("doc", "now")), ("native", ("doc_native", "now_flat"))]:
            if doc not in flags:
                continue
            results = {}
            margin = {}
            for side, label in (("doc", doc), ("now", now)):
                old, new = before[label], flags[label]
                edge = flags[side + "_cut"].copy()
                pre = before[side + "_cut"].copy()
                if label == "now_flat":
                    edge |= flags["floor_change"]
                    pre |= before["floor_change"]
                metrics = Counter()
                records = []
                touched = np.zeros(len(new), bool)
                for i, j in zip(src, change, strict=True):
                    a, b = site_range(mode, j, panel)
                    left, right = site_range(mode, i, panel)
                    right += skipped
                    available = old[left:right].all() and not pre[left + 1 : right].any()
                    touched[a:b] = True
                    edgehit = edge[a + 1 : b].any()
                    stale = (~new[a:b]).any()
                    block = bool(stale or edgehit)
                    records.append((available, block, edgehit, stale))
                    metrics.update(
                        block=int(block),
                        edge=int(edgehit),
                        veto=int(stale),
                        center=int(not new[j]),
                        all_veto=int(not new[a:b].any()),
                        outside=int(not available),
                        new_block=int(available and block),
                    )
                metrics.update(
                    added=int((new & ~old[kept]).sum()),
                    lost=int((~new & old[kept]).sum()),
                    indirect=int((~new & old[kept] & ~touched).sum()),
                    cut_count=int(edge.sum()),
                )
                results[side] = np.asarray(records, dtype=bool)
                margin.update({side + "_" + k: v for k, v in metrics.items()})
            old_ok, old_bad = results["doc"][:, :2].T
            now_ok, now_bad = results["now"][:, :2].T
            ok = old_ok & now_ok
            rows.append(
                dict(
                    panel=panel,
                    take=name,
                    view=view,
                    mode=mode,
                    sites=len(change),
                    eligible=int(ok.sum()),
                    **cells(old_bad, now_bad, ok),
                    **margin,
                )
            )
    summary = by_group(rows, ["panel", "view", "mode"])
    for r in summary:
        require(sum(r[k] for k in CELLS) == r["eligible"], "lost matched cases")
    return rows, summary


def bootstrap_effects(rows):
    """Percentile resampling of complete paired recordings, never of frames."""
    rng = np.random.default_rng(131774)
    result = []
    data = defaultdict(list)
    for r in rows:
        if r["view"] == "A" and r["panel"] == "originals" and r["mode"] != "clean":
            data[r["mode"]].append([r["current_only"] - r["doc_only"], r["eligible"]])
    for mode, m in sorted(data.items()):
        values = np.array(m)
        draws = values[rng.integers(0, len(m), (2000, len(m)))].sum(1)
        lo, hi = np.percentile(100 * draws[:, 0] / draws[:, 1], [2.5, 97.5])
        result.append(
            dict(
                mode=mode,
                recordings=len(m),
                delta_pp=round(100 * values[:, 0].sum() / values[:, 1].sum(), 3),
                p025=round(lo, 3),
                p975=round(hi, 3),
            )
        )
    return result


def compare_controls(doc, standard, extra):
    from motionclean.tolerance_controls import cases

    extra = [x for x in extra if x["panel"] != "raw"]
    results = []
    for case, r, p, v in zip(cases(), doc, standard, extra, strict=True):
        panel, kind, fps, *args = case
        require(
            tuple(r["spec"]) == case
            and all((panel, kind, fps) == (x["panel"], x["kind"], x["hz"]) for x in (p, v)),
            "control identities",
        )
        zone = bits(r["target"], r["n"])
        require(
            p["frames"] == v["frames"] == zone.sum() and p["n"] == v["n"] == len(zone), "unpaired target"
        )
        d = unpack(r)
        require((~d["now"]).sum() == p["quality"], "quality mismatch")
        variants = {
            k: (
                int((z & zone).sum()),
                int((d[k + "_long"] & zone).sum())
                if k + "_long" in d
                else int((long_mask(z, d[k + "_cut"], 1 / fps) & zone).sum()),
            )
            for k, z in d.items()
            if k in ("doc", "now", "doc_nogate", "doc_native", "now_flat")
        }
        for k in ("incomplete", "practical_solved5", "pressure3", "pressure0"):
            w = v["score"][k]
            variants[k] = (w[2], w[5])
        groups = {panel + "/" + kind}
        if panel == "height":
            groups.add("cross_all")
            groups.add(f"cross_{int(p['mm']):+d}")
        if panel == "forces":
            groups.add("force_positive" if kind == "zero" else "force_negative")
        if panel in ("hold", "pitch", "drift"):
            groups.add(panel + "/" + kind + f"/{p['mm']}")
        for group, k in itertools.product(sorted(groups), variants):
            n = zone.sum()
            a, b = variants[k]
            results.append(
                dict(
                    group=group,
                    method=k,
                    cases=1,
                    n=int(n),
                    kept=a,
                    whole=int(a == n),
                    hit=int(a > 0),
                    long_frames=b,
                    long_whole=int(b == n),
                    long_hit=int(b > 0),
                )
            )
    return by_group(results, ["group", "method"])


def extra_reviews(tests, hold):
    slip = []
    still = []
    for r in tests:
        for key, values in r["score"].items():
            a, b, c = values
            nt = r["target"]
            slip.append(
                dict(
                    kind=r["kind"],
                    mm=r["mm"],
                    speed=r["speed"],
                    method=key,
                    cases=1,
                    alerts=int(r["raw_slip"] > 0),
                    n=nt,
                    kept=a,
                    complete=int(a == nt),
                    long_frames=b,
                    long_whole=int(b == nt),
                    total_long=c,
                )
            )
    for r in hold:
        w = r["alerts"]
        for k, (a, b, c) in r["score"].items():
            still.append(
                dict(
                    kind=r["kind"],
                    mm=r["mm"],
                    fps=r["hz"],
                    method=k,
                    n=r["frames"],
                    kept=a,
                    long_frames=b,
                    total=c,
                    repeat=sum(v for q, v in w.items() if q.startswith("doc/") and "/repeat/" in q),
                    hover=sum(v for q, v in w.items() if q.startswith("doc/review/hover/")),
                )
            )
    return by_group(slip, ["kind", "mm", "speed", "method"]), still


def assemble(data, bank, current):
    tracks, table = document_rows(data["raw"], data["feet"], current)
    baseline = {r["take"]: r for r in data["raw"]}
    ordered = sorted(data["originals"] + data["aligned"], key=lambda r: r["mode"] != "clean")
    source = {k: [r for r in ordered if r["panel"] == k] for k in ("originals", "aligned")}
    rows = []
    summary = []
    for group in source.values():
        records, total = challenge_stats(group, baseline)
        rows.extend(records)
        summary.extend(total)
    inj = {(r["take"], r["key"]): r for r in bank["inject"]}
    for r in source["aligned"]:
        parent = inj[r["take"], r["mode"]]
        require(parent["sites"] == r["sites"] and parent["n"] == r["n"], "source schedule")
        np.testing.assert_array_equal(
            bits(parent["flags"]["bad"], r["n"]), ~bits(r["flags"]["now"], r["n"])
        )
        np.testing.assert_array_equal(
            bits(parent["flags"]["source_cuts"], r["n"]), bits(r["flags"]["now_cut"], r["n"])
        )
    table["doc_inject"] = summary
    table["doc_paired"] = rows
    table["doc_bootstrap"] = bootstrap_effects(rows)
    table["doc_controls"] = compare_controls(data["controls"], bank["controls"], bank["verify"])
    table["doc_slide"], table["doc_hold"] = extra_reviews(data["slide"], data["hold"])
    table.update(individual(data, baseline, tracks))
    table.update(isolated(data, baseline))
    table["doc_collateral"] = collateral(data, baseline)
    table.update(clock_hint(data, baseline, table["doc_single"]))
    table.update(threshold_trials(data, baseline))
    table.update(run_chains(data, baseline, current, bank))
    return tracks, table


def individual(data, baseline, tracks):
    """Compare exact seam detection and veto of at least one endpoint, with denominators."""
    positions = {(r["take"], i) for r in data["originals"] if r["mode"] == "clean" for i in r["sites"]}
    edges = {(r["take"], r["at"]): r for r in data["edges"]}
    require(
        positions == set(edges) and len(positions) == len(data["single"]) == len(data["edges"]),
        "incomplete single-deletion schedule",
    )
    counts = defaultdict(Counter)
    records = []
    long = {
        name: {key: long_mask(*arms[key], baseline[name]["dt"]) for key in ("doc_native", "now_flat")}
        for name, arms in tracks.items()
    }

    def count(view, metric, eligible, doc, now, mm):
        for group in [
            "all",
            "below3" if mm < 3 else "3to10" if mm < 10 else "10to30" if mm < 30 else "30plus",
        ]:
            c = counts[view, metric, group]
            c.update(total=1, eligible=int(eligible))
            for col in CELLS:
                c[col] += int(eligible and col == CELLS[3 - 2 * int(doc) - int(now)])

    for r in data["single"]:
        name, i = r["take"], r["at"]
        j = (name, i)
        require(j in positions and r["source"] == baseline[name]["source"], "changed source")
        positions.remove(j)
        rec = {k: r[k] for k in ("take", "at", "root_mm", "maximum_mm", "joint", "maximum_deg")}
        seam = edges[j]
        mm = r["maximum_mm"]
        for view, methods in [("A", ("doc", "now")), ("native", ("doc_native", "now_flat"))]:
            available = []
            blocked = []
            for key in methods:
                y, edge = tracks[name][key]
                available.append(y[i - 1 : i + 2].all() and not edge[i : i + 2].any())
                duration = r[key]
                if duration is not None:
                    a, b = duration
                    require(0 <= a < i < b < len(y), "seam outside remapped clock")
                rec[key + "_before"] = int(available[-1])
                rec[key + "_start"], rec[key + "_end"] = duration or ("", "")
                blocked.append(duration is None)
                if view == "A":
                    cut, veto = seam[key]
                    require(blocked[-1] == bool(cut or veto), "missing endpoint blocks")
                    rec[key + "_cut"] = cut
                    rec[key + "_veto"] = veto
            count(view, "blocked", all(available), *blocked, mm)
            if view == "native":
                both_long = all(available) and all(
                    long[name][key][i - 1 : i + 2].all() for key in methods
                )
                refused = [
                    r[k] is None or (r[k][1] - r[k][0]) * baseline[name]["dt"] < 2 - 1e-9
                    for k in methods
                ]
                rec["both_were_long"] = int(both_long)
                count("long", "blocked", both_long, *refused, mm)
            if view == "A":
                for m, label in enumerate(("cut", "veto")):
                    count(view, label, all(available), seam["doc"][m], seam["now"][m], mm)
        records.append(rec)
    context = []
    groups = defaultdict(set)
    for r in data["context"]:
        key = r["take"], r["at"]
        groups[key].add((r["remove_target"], r["remove_other"]))
        require((key[0], r["distant"]) in edges and key in edges, "unpaired test")
        context.append(
            dict(
                **{k: v for k, v in r.items() if k != "causes"},
                separation_s=round(abs(key[1] - r["distant"]) * baseline[key[0]]["dt"], 6),
                causes="|".join(f"{k}@{a}..{b}" for k, a, b in r["causes"]),
            )
        )
    require(
        not positions and len(groups) == 2 and all(len(x) == 4 for x in groups.values()),
        "incomplete context comparison",
    )
    return dict(
        doc_single=records,
        doc_single_totals=to_rows(counts, ("view", "measure", "error_mm")),
        doc_context=context,
    )


def isolated(data, baseline):
    rows = []
    grouped = defaultdict(Counter)
    wanted = {
        (r["take"], i, k)
        for r in data["originals"]
        if r["mode"] == "clean"
        for i in r["sites"]
        for k in ("tap_3", "jitter_3", "rot_45", "repeat")
    }
    for r in data["isolated"] + data["repeat"]:
        name, i, mode = r["take"], r["at"], r["mode"]
        require(r["source"] == baseline[name]["source"], "isolated source mismatch")
        wanted.remove((name, i, mode))
        tally = grouped[mode,]
        record = {k: r[k] for k in ("take", "at", "mode", "max_mm", "start", "end")}
        record.update(
            pose_mm=r.get("pose_mm", ""),
            doc_seam=r["doc"].get("seam", ""),
            now_seam=r["now"].get("seam", ""),
            doc_hint=r["doc"].get("hint", ""),
            now_hint=r["now"].get("hint", ""),
        )
        for key in ("doc_native", "now_flat"):
            record[key + "_kept"], record[key + "_long"], record[key + "_edge"] = r.get(
                key, ("", "", "")
            )
        ok = r["doc"]["eligible"] and r["now"]["eligible"]
        tally.update(total=1, eligible=ok)
        for col in CELLS:
            tally[col] += int(ok and col == CELLS[3 - 2 * r["doc"]["blocked"] - r["now"]["blocked"]])
        for k in ("doc", "now"):
            report = r[k]
            require(
                report["delta_out"] == sum(b - a for a, b in report["intervals"]),
                "incorrect local exclusions",
            )
            for role, amount in report.items():
                if role == "intervals":
                    record[k + "_intervals"] = "|".join(f"{a}..{b}" for a, b in amount)
                elif role in ("reason", "outside_reason"):
                    record[k + "_" + role] = "|".join(amount)
                elif role not in ("hint", "seam"):
                    record[k + "_" + role] = amount
                    tally[k + "_" + role] += amount
        rows.append(record)
    require(not wanted, "local control incomplete")
    return dict(doc_locality=rows, doc_locality_totals=to_rows(grouped, ("mode",)))


def clock_hint(data, original, single):
    """Diagnostic at held-out seams. Keep dense no-skip denominators separate."""
    rows = []
    counts = []
    examples = []
    cases = {(r["take"], r["at"]): r for r in single}
    for r in data["tempo"]:
        if r["take"] == "smooth":
            examples.append(r)
            continue
        take = r["take"]
        require(
            r["source"] == original[take]["source"] and r["edges"] == original[take]["n"] - 3,
            "unexpected unperturbed timing",
        )
        counts.append({k: r[k] for k in ("take", "edges", "original", "suggested")})
        for record in r["cases"]:
            if record["at"] + 2 >= original[take]["n"]:
                raise ValueError("insufficient neighbors")
            src = cases.pop((take, record["at"]))
            rows.append(
                dict(
                    take=take,
                    at=record["at"],
                    maximum_mm=src["maximum_mm"],
                    available=src["doc_before"] * src["now_before"],
                    available_native=src["doc_native_before"] * src["now_flat_before"],
                    missed=int(src["doc_start"] != "" and src["now_start"] != ""),
                    missed_native=int(src["doc_native_start"] != "" and src["now_flat_start"] != ""),
                    left_mm=record["mm"][0],
                    seam_mm=record["mm"][1],
                    right_mm=record["mm"][2],
                    **{k: record[k] for k in ("votes", "cosine", "ratio", "simple", "signal")},
                )
            )
    require(
        len(examples) == 2
        and {e["profile"] for e in examples} == {"erf", "tanh"}
        and not cases
        and len(counts) == 77,
        "timing suite incomplete",
    )
    return dict(doc_tempo=rows, doc_tempo_control=examples, doc_tempo_original=counts)


def collateral(data, baseline):
    """Overlap of remote exclusions. Deduplicate by source index, across single-copy trials."""
    rows = defaultdict(list)
    for item in data["isolated"] + data["repeat"]:
        rows[(item["take"], item["mode"])].append(item)
    out = []
    for (t, k), batch in sorted(rows.items()):
        observed = unpack(baseline[t])
        for label in ("doc", "now"):
            affected = np.zeros(baseline[t]["n"], bool)
            examples = 0
            total = 0
            for r in batch:
                info = r[label]
                v = np.zeros_like(affected)
                for a, b in info["intervals"]:
                    v[a:b] = True
                require(not (v & ~observed[label]).any(), "counted a previous omission")
                v[r["start"] : r["end"]] = False
                require(v.sum() == info["collateral"], "wrong off-target count")
                examples += int(v.any())
                total += int(v.sum())
                affected |= v
            out.append(
                dict(
                    take=t,
                    mode=k,
                    method=label,
                    examples=examples,
                    total=total,
                    unique=int(affected.sum()),
                    was_document=int((affected & observed["doc_native"]).sum()),
                    was_R2=int((affected & observed["now_flat"]).sum()),
                    was_terrain=int((affected & observed["current_terrain"]).sum()),
                )
            )
    return out


def threshold_trials(data, baseline):
    """Paired replays of the reversal controls. The scene pass is re-fitted per setting."""
    from scripts.document_thresholds import ALIGNED, FRESH, FRESH_METHODS, SETTINGS, TRIALS, new_sites
    from scripts.run_tolerance_tracker import SOURCE

    lookup = {(r["panel"], r["take"], r["mode"]): r for k in ("originals", "aligned") for r in data[k]}
    requests = {("originals", take, mode) for take in baseline for mode in TRIALS}
    requests.update(("aligned", take, mode) for take in SOURCE for mode in ALIGNED)
    requests.update(("fresh", take, mode) for take in baseline for mode in FRESH)
    first = {r["take"]: r for r in data["thresholds"] if r["mode"] == "clean"}
    sites = {take: new_sites(take, r["n"], i).tolist() for i, (take, r) in enumerate(baseline.items())}
    result = []
    changed = []
    for test in data["thresholds"] + data["fresh"]:
        panel, take, mode = (test[k] for k in ("panel", "take", "mode"))
        key = panel, take, mode
        require(key in requests, f"unexpected sensitivity replay {key}")
        requests.remove(key)
        orig = baseline[take]
        inputs = unpack(orig)
        n, dt = orig["n"], orig["dt"]
        expected_sites = sites[take] if panel == "fresh" else lookup[panel, take, "clean"]["sites"]
        require(
            test["source"] == orig["source"] and test["sites"] == expected_sites,
            "unpaired threshold replay",
        )
        edges = bits(test["edge"], n)
        parent = {name: bits(value, n) for name, value in test["masks"]["base"].items()}
        expected = set(FRESH_METHODS) if panel == "fresh" else set(SETTINGS) | {"no_jitter"}
        require(set(test["masks"]) == expected, "missing threshold arm")
        if mode == "clean" and panel == "fresh":
            for k in expected - {"angular125"}:
                require(test["masks"][k] == first[take]["masks"][k], "different clean input")
        if key in lookup or mode == "clean":
            replay = inputs if mode == "clean" else unpack(lookup[key])
            np.testing.assert_array_equal(edges, replay["now_cut"])
            np.testing.assert_array_equal(parent["quality"], replay["now"])
            if "now_flat" in replay:
                np.testing.assert_array_equal(parent["flat"], replay["now_flat"])
                np.testing.assert_array_equal(parent["edge"], edges | replay["floor_change"])
        spans = [
            (i - 44, i + 45)
            if panel == "fresh" and mode.startswith("jitter_")
            else (i - 4, i + 5)
            if mode in ("clean", "foot1", "foot3", "mixed")
            else site_range(mode, i, panel)
            for i in test["sites"]
        ]

        def clear(y, edge):
            return np.array([y[a:b].all() and not edge[a + 1 : b].any() for a, b in spans], bool)

        eligible = {
            "A": clear(inputs["doc"], inputs["doc_cut"]) & clear(inputs["now"], inputs["now_cut"]),
            "R2": clear(inputs["now_flat"], inputs["now_cut"] | inputs["floor_change"]),
        }
        for method, record in test["masks"].items():
            masks = {name: bits(value, n) for name, value in record.items()}
            require(not (masks["flat"] & ~masks["quality"]).any(), "R2 escaped A")
            require(not (parent["quality"] & ~masks["quality"]).any(), "stricter reversal rule")
            require(not (edges & ~masks["edge"]).any(), "lost source cut")
            for view, label in (("A", "quality"), ("R2", "flat")):
                before, after = parent[label], masks[label]
                old_edge, new_edge = (edges, edges) if view == "A" else (parent["edge"], masks["edge"])
                valid = eligible[view]
                blocked = ~clear(after, new_edge)
                previously = ~clear(before, old_edge)
                old_long = gated(before, old_edge, dt, 2)
                now_long = gated(after, new_edge, dt, 2)
                if panel == "fresh" and method == "angular125" and view == "A":
                    post = bits(record["flat"], n)
                    post_cut = bits(record["edge"], n)
                    post_long = gated(post, post_cut, dt, 2)
                    pre = bits(test["masks"]["base"]["flat"], n)
                    pre_long = gated(pre, bits(test["masks"]["base"]["edge"], n), dt, 2)
                    for hit in np.flatnonzero(valid & previously & ~blocked):
                        a, b = spans[hit]
                        changed.append(
                            dict(
                                take=take,
                                mode=mode,
                                at=test["sites"][hit],
                                start=a,
                                end=b,
                                center9_max_mm=test["peak_mm"][hit],
                                R2_pre=int(pre[a:b].sum()),
                                R2_post=int(post[a:b].sum()),
                                R2_pre_long=int(pre_long[a:b].sum()),
                                R2_post_long=int(post_long[a:b].sum()),
                                post_whole=int(bool(post[a:b].all() and not post_cut[a + 1 : b].any())),
                            )
                        )
                result.append(
                    dict(
                        panel=panel,
                        take=take,
                        mode=mode,
                        method=method,
                        view=view,
                        sites=len(spans),
                        eligible=int(valid.sum()),
                        blocked=int((blocked & valid).sum()),
                        released=int((valid & previously & ~blocked).sum()),
                        newly_blocked=int((valid & ~previously & blocked).sum()),
                        **structural(after, new_edge, dt),
                        gained=int((after & ~before).sum()),
                        lost=int((before & ~after).sum()),
                        new_long=int((now_long & ~old_long).sum()),
                        lost_long=int((old_long & ~now_long).sum()),
                    )
                )
    require(not requests, "incomplete threshold replay")
    return dict(
        doc_thresholds=result,
        doc_released=changed,
        doc_threshold_totals=by_group(result, ("panel", "mode", "method", "view")),
        doc_new_locations=local_effect(data["fresh"], baseline),
        doc_uncertainty=paired_threshold(result),
    )


def local_effect(records, baseline):
    """At fixed translations isolate the incremental effect of the foot edit."""
    r = {(x["take"], x["mode"]): x for x in records}
    groups = defaultdict(Counter)
    for name, take in baseline.items():
        old = unpack(take)
        for trial in ("foot1", "mixed"):
            before = "clean" if trial == "foot1" else "jitter_3"
            a, b = r[name, before], r[name, trial]
            for method in b["masks"]:
                for view in ("quality", "flat"):

                    def available(y, c):
                        return np.array(
                            [y[i - 4 : i + 5].all() and not c[i - 3 : i + 5].any() for i in b["sites"]]
                        )

                    def ok(test, method):
                        obs = test["masks"][method]
                        return available(
                            bits(obs[view], take["n"]),
                            bits(test["edge"] if view == "quality" else obs["edge"], take["n"]),
                        )

                    valid = available(old["now"], old["now_cut"]) & available(old["doc"], old["doc_cut"])
                    if view == "flat":
                        valid = available(old["now_flat"], old["now_cut"] | old["floor_change"])
                    parent_ok = ok(a, method)
                    foot_ok = ok(b, method)
                    targeted = valid & ok(a, "base") & parent_ok
                    pairs = cells(~parent_ok, ~foot_ok, valid)
                    groups[view, before, method].update(
                        positions=int(valid.sum()),
                        both=pairs["both"],
                        noise_only=pairs["doc_only"],
                        foot_only=pairs["current_only"],
                        neither=pairs["neither"],
                        unblocked=int(targeted.sum()),
                        new_hits=int((targeted & ~foot_ok).sum()),
                    )
    return to_rows(groups, ["view", "background", "method"])


def paired_threshold(rows):
    """Resample by recording to preserve within-take correlation in the new sites."""
    result = []
    rng = np.random.default_rng(432195)
    by_key = {
        (r["mode"], r["method"], r["take"]): r
        for r in rows
        if r["panel"] == "fresh" and r["view"] == "A"
    }
    for mode, method in sorted({(m, k) for m, k, t in by_key if k != "base" and m != "clean"}):
        paired = []
        for t in sorted({t for m, k, t in by_key}):
            a, b = by_key[mode, "base", t], by_key[mode, method, t]
            paired.append((b["blocked"] - a["blocked"], a["eligible"]))
        sample = np.asarray(paired)
        trials = sample[rng.integers(len(paired), size=(2000, len(paired)))].sum(1)
        delta = trials[:, 0] * 100 / trials[:, 1]
        lo, hi = np.percentile(delta, [2.5, 97.5])
        result.append(
            dict(
                mode=mode,
                method=method,
                takes=len(paired),
                eligible=sample[:, 1].sum(),
                changes=sample[:, 0].sum(),
                delta_pp=round(100 * sample[:, 0].sum() / sample[:, 1].sum(), 3),
                p025=round(lo, 3),
                p975=round(hi, 3),
            )
        )
    return result


def run_chains(data, baseline, current, bank):
    """Score decisions on their native clocks. Refit speed on the same spans as each rule."""
    from motionclean.tolerance_segments import mask
    from scripts.document_chain import JOBS, METHODS
    from scripts.run_tolerance_tracker import SOURCE

    rows = []
    raw = {r["take"]: r for r in bank["raw"]}
    paired = {(r["panel"], r["take"], r["mode"]): r for r in data["fresh"] + data["thresholds"]}
    old = {(r["take"], r["mode"]): r for r in data["aligned"]}
    expected = {(panel, take, k) for panel, k in JOBS for take in SOURCE}
    before = {}
    for r in data["chain"]:
        panel, take, mode = (r[k] for k in ("panel", "take", "mode"))
        key = panel, take, mode
        require(key in expected and r["sha256"] == SOURCE[take], "unexpected chain")
        expected.remove(key)
        dt = baseline[take]["dt"]
        n = r["n"]
        require(n == baseline[take]["n"] and set(r["variants"]) == set(METHODS), "mismatched shape")
        if mode != "clean":
            require(r["sites"] == paired[key]["sites"], "misaligned test")
        for method, dec in r["variants"].items():
            if method == "doc" and panel != "fresh":
                doc = baseline[take] if mode == "clean" else old[take, mode]
                require(
                    dec["allowed"] == doc["flags"]["doc"]
                    and dec["source_edge"] == doc["flags"]["doc_cut"],
                    "unexpected doc decision",
                )
            if method in paired[key]["masks"]:
                require(
                    dec["allowed"] == paired[key]["masks"][method]["quality"]
                    and dec["source_edge"] == paired[key]["edge"],
                    "changed A decision",
                )
            edge = bits(dec["edge"], n)
            ok = bits(dec["allowed"], n)
            require(not (bits(dec["source_edge"], n) & ~edge).any(), "quality cut was crossed")
            fast = bits(dec["fast"], n)
            require(
                set(dec["keep"]) == {"incomplete", "practical", "practical_solved5", "pressure0"},
                "missing arm",
            )
            parent = bits(dec["keep"]["incomplete"], n)
            for layer, values in dec["keep"].items():
                y = bits(values, n)
                require(
                    not (y & ~ok).any() and not (parent & ~y).any(), "quality or parent was overwritten"
                )
                z = gated(y, edge, dt, 2)
                sustained = gated(y & fast, edge, dt, 2)
                if method == "base" and mode == "clean":
                    np.testing.assert_array_equal(edge, current[take][1])
                    np.testing.assert_array_equal(y, current[take][0][layer])
                    np.testing.assert_array_equal(fast, mask(raw[take], "fast"))
                parent_rule = r["variants"]["base"]
                a = bits(parent_rule["keep"][layer], n)
                prior_long = gated(a, bits(parent_rule["edge"], n), dt, 2)
                if mode == "clean":
                    before[take, method, layer] = (y, z)
                source, source_long = before[take, method, layer]
                rows.append(
                    dict(
                        panel=panel,
                        take=take,
                        mode=mode,
                        quality=method,
                        decision=layer,
                        **structural(y, edge, dt),
                        sustained=int(sustained.sum()),
                        longer=int((z & ~prior_long).sum()),
                        shortened=int((prior_long & ~z).sum()),
                        gained=int((y & ~a).sum()),
                        lost=int((a & ~y).sum()),
                        edit_gain=int((y & ~source).sum()),
                        edit_loss=int((source & ~y).sum()),
                        edit_gain_long=int((z & ~source_long).sum()),
                        edit_loss_long=int((source_long & ~z).sum()),
                    )
                )
    require(not expected, "missing chain")
    return dict(
        doc_chain=rows, doc_chain_totals=by_group(rows, ("panel", "mode", "quality", "decision"))
    )


def source_tables(raw, observations):
    """Produce the document × current audit without gait or policy evidence."""
    _, tables = document_rows(raw, observations, {})
    for row in tables["doc_cross"]:
        require(sum(row[c] for c in CELLS) == row["n"], "incomplete frame contingency table")
    return tables


def main():
    import argparse
    import io
    import sys
    from pathlib import Path

    from motionclean.document_cross import run
    from motionclean.lafan import load as motion
    from motionclean.lafan import members
    from scripts.document_observe import observe
    from scripts.tolerance_inputs import DEST, load

    parser = argparse.ArgumentParser(description="Compare the original A and scene decisions only.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path, help="run both detectors on the original LAFAN1 zip")
    source.add_argument("--folder", type=Path, help="use only doc-raw and doc-feet measurements")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    parser.add_argument("--out", type=Path, help="optional new directory for the twelve CSV tables")
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("use a new output directory")
    if args.archive:
        records = list(run(args.archive, args.workers))
        feet = [observe(motion(args.archive, name)[0]) for name in members(args.archive).values()]
    else:
        records, feet = (load(args.folder or DEST, "doc-" + name) for name in ("raw", "feet"))
    tables = source_tables(records, feet)
    if args.out:
        args.out.mkdir(parents=True)
    for name, rows in tables.items():
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        if name == "doc_cross":
            sys.stdout.write(buffer.getvalue())
        if args.out:
            (args.out / f"{name}.csv").write_bytes(buffer.getvalue().encode("utf-8"))


if __name__ == "__main__":
    main()
