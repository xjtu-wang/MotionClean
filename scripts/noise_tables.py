"""Audit source masks, native windows, the conditional contact queue and paired controller trials."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from motionclean.run_gait_report import long_mask
from motionclean.wrench_report import split
from scripts.document_report import unpack
from scripts.noise_contacts import CONDITIONS, SHIFTS, prior
from scripts.noise_signals import (
    CROSS_CASES,
    REPLAY_CASES,
    SOURCE_CASES,
    WINDOW,
    experiment,
    magnitude,
    waveform,
)
from scripts.run_noise_policy import FRAMES, METRICS, PROBES, SCRIPTS
from scripts.run_tolerance_tracker import CHECKPOINT, EVALUATOR, SEED, SOURCE
from scripts.tolerance_inputs import DEST, bits, load, require

ARMS = ("incomplete", "practical", "pressure0", "practical_solved5")
TRIALS = ("incomplete", "guard", "pressure0", "pressure3", "practical_solved5")
CHANGES = ("slow", "rapid", "permuted", "raised", "lowered")
METHODS = ("doc", "base", "angular125", "R2", *ARMS, *("angular125_" + x for x in ARMS))


def decisions(r):
    n = r["n"]
    doc = unpack(r)
    yield "doc", doc["doc"], doc["doc_edge"], None
    yield "R2", doc["r2"], doc["r2_edge"], None
    for variant, panel in r["methods"].items():
        allow = bits(panel["allowed"], n)
        yield variant, allow, bits(panel["source_edge"], n), None
        c = bits(panel["edge"], n)
        fast = bits(panel["fast"], n)
        original = bits(panel["keep"]["incomplete"], n)
        strict = bits(panel["keep"]["pressure0"], n)
        require(not (original & ~strict).any(), "removed old samples")
        for gate in ARMS:
            y = bits(panel["keep"][gate], n)
            require(not (y & ~allow).any(), "A review ignored")
            if gate == "practical_solved5":
                require(not (strict & ~y).any(), "pressure tiers no longer nested")
            name = gate if variant == "base" else variant + "_" + gate
            yield name, y, c, fast


def structural(cur, ref, dt, starts):
    """Compare independently recomputed clocks. Do not apply new cuts to the original."""
    y, c, f = cur
    x, b, g = ref
    old = long_mask(x, b, dt)
    long = long_mask(y, c, dt)
    a, e = split(y, c)
    window = np.zeros_like(y)
    zone = np.zeros_like(y)
    for i in starts:
        window[i : i + WINDOW] = True
        zone[i + 16 : i + 105] = True
    lost_long = old & ~long
    shorter = lost_long & y
    fast = f is not None
    lost = x & ~y
    out = dict(
        kept=y.sum(),
        clips=len(a),
        short=((e - a) * dt < 1 - 1e-9).sum(),
        long_clips=((e - a) * dt >= 2 - 1e-9).sum(),
        long_frames=long.sum(),
        gained=(y & ~x).sum(),
        lost=lost.sum(),
        lost_outside=(lost & ~window).sum(),
        entered_long=(long & ~old).sum(),
        left_long=lost_long.sum(),
        direct=(lost_long & ~y).sum(),
        fragmented=shorter.sum(),
        left_outside=(lost_long & ~window).sum(),
        within_noise=(lost_long & zone).sum(),
        new_cut=(c & ~b).sum(),
        lost_cut=(~c & b).sum(),
    )
    if fast:
        after = long_mask(y & f, c, dt)
        before = long_mask(x & g, b, dt)
        out.update(
            sustained=after.sum(),
            entered_fast=(after & ~before).sum(),
            left_fast=(before & ~after).sum(),
        )
    require(out["direct"] + out["fragmented"] == out["left_long"], "loss accounting")
    require(out["long_frames"] == old.sum() + out["entered_long"] - out["left_long"], "long accounting")
    return {k: int(v) for k, v in out.items()}


def signals():
    out = []
    for k in SOURCE_CASES:
        metrics = [magnitude(waveform(k, i)) for i in range(48)]
        force = np.concatenate([np.diff(waveform(k, i), n=2)[14:105] for i in range(48)]) * 900 / 9.81
        stats = {
            s: round(float(np.mean([r[s] for r in metrics])), 6)
            for s in ("peak_mm", "mean_mm", "rms_mm")
        }
        for item in metrics:
            for field, mean in stats.items():
                require(abs(item[field] - mean) < 1e-6, "unmatched signal values")
        out.append(
            dict(
                condition=k,
                **stats,
                rms_g=round(float(np.sqrt(np.mean(force**2))), 6),
                median_peak_g=round(float(np.median([v["max_g"] for v in metrics])), 6),
            )
        )
    return out


def source_tables(raw):
    keyed = {(r["take"], r["condition"]): r for r in raw}
    expected = {(t, k) for t in SOURCE for k in SOURCE_CASES}
    require(len(keyed) == len(raw) and keyed.keys() == expected, "missing source intervention")
    clean = {r["take"]: r for r in load(DEST, "doc-chain") if r["mode"] == "clean"}
    flags = {r["take"]: unpack(r) for r in load(DEST, "doc-raw") if r["take"] in SOURCE}
    table = []
    windows = []
    totals = defaultdict(list)
    for take, digest in SOURCE.items():
        row = keyed[take, "clean"]
        for name in ("base", "angular125"):
            require(row["methods"][name] == clean[take]["variants"][name], "original masks differ")
        old = {k: (m, c, f) for k, m, c, f in decisions(row)}
        require(set(old) == set(METHODS), "unknown mask")
        original = flags[take]
        np.testing.assert_array_equal(old["doc"][0], original["doc"])
        np.testing.assert_array_equal(old["doc"][1], original["doc_cut"])
        np.testing.assert_array_equal(old["R2"][0], original["now_flat"])
        np.testing.assert_array_equal(old["R2"][1], original["now_cut"] | original["floor_change"])
        starts = experiment(take, len(original["doc"]), "clean")[0]
        for cond in SOURCE_CASES:
            r = keyed[take, cond]
            require(
                r["starts"] == starts
                and r["source"] == digest
                and r["n"] == row["n"]
                and r["dt"] == row["dt"] == 0.033333,
                "source clock mismatch",
            )
            for name, y, c, f in decisions(r):
                x, b, _ = old[name]
                stats = structural((y, c, f), old[name], r["dt"], starts)
                table.append(dict(take=take, condition=cond, gate=name, **stats))
                totals[cond, name].append(stats)
                if name not in (
                    "base",
                    "pressure0",
                    "practical_solved5",
                    "angular125_practical_solved5",
                ):
                    continue
                if cond not in REPLAY_CASES:
                    continue
                for i in starts:
                    sl = slice(i, i + WINDOW)
                    oldlong = long_mask(x[sl], b[sl], r["dt"])
                    newlong = long_mask(y[sl], c[sl], r["dt"])
                    windows.append(
                        dict(
                            take=take,
                            start=i,
                            end=i + WINDOW,
                            condition=cond,
                            gate=name,
                            entered=int((y[sl] & ~x[sl]).sum()),
                            lost=int((~y[sl] & x[sl]).sum()),
                            new_cut=int((c & ~b)[i + 1 : i + WINDOW].sum()),
                            before=int(oldlong.sum()),
                            after=int(newlong.sum()),
                            entered_long=int((newlong & ~oldlong).sum()),
                            left_long=int((oldlong & ~newlong).sum()),
                        )
                    )
    summary = []
    for key in SOURCE_CASES:
        for name in METHODS:
            group = totals[key, name]
            require(len(group) == 4, "recording coverage")
            out = {s: sum(item[s] for item in group) for s in group[0]}
            summary.append(
                dict(
                    condition=key,
                    gate=name,
                    **out,
                    long_seconds=round(out["long_frames"] * 0.033333, 4),
                    sustained_seconds=round(out["sustained"] * 0.033333, 4)
                    if "sustained" in out
                    else "",
                )
            )
    for r in table + summary:
        for column in ("sustained", "entered_fast", "left_fast"):
            r.setdefault(column, "")
    return dict(signals=signals(), by_take=table, source=summary, windows=windows)


def grouped_bounds(row, variant):
    """All original whole-window and context tests must pass, with independent witnesses."""
    cases = [row, *row["gaps"]]
    values = [r["bounds"][variant] for r in cases]
    for lo, hi in values:
        require(0 <= lo <= hi, "inverted LP bracket")
    return max(v[0] for v in values), max(v[1] for v in values)


def contacts(rows):
    raw = [r for r in rows if r["panel"] == "clip"]
    source = {r["group"]: r for r in raw}
    groups = prior("review_groups")
    require(len(groups) == len(raw) == len(source) == 24, "review set changed")
    clips = []
    gaps = []
    total = []
    for ref in groups:
        g = int(ref["group"])
        r = source[g]
        cond = dict(group=g, take=r["take"], start=r["start"], end=r["end"])
        require(
            r["take"] == ref["take"] and all(r[k] == int(ref[k]) for k in ("start", "end")),
            "recording mismatch",
        )
        intervals = re.findall(r"\[(\d+),(\d+)\)", ref["intervals"])
        require(
            [(int(a), int(b)) for a, b in intervals] == [(z["start"], z["end"]) for z in r["gaps"]],
            "wrong pressure-sensitive interval",
        )
        require(
            r["bounds"]["material"][1] == round(float(ref["merged_upper_mm"]) * 1.0e6),
            "whole interval bounds mismatch",
        )
        for gap in r["gaps"]:
            require(0 < gap["flagged"] <= gap["end"] - gap["start"], "missing pressure evidence")
            gaps.append(
                dict(
                    group=g,
                    take=r["take"],
                    **{k: v for k, v in gap.items() if k not in ("bounds", "context")},
                    **{
                        k + "_" + tag: gap["bounds"][k][j] / 1.0e6
                        for k in CONDITIONS
                        for j, tag in enumerate(("lower_mm", "upper_mm"))
                    },
                )
            )
        for arm in CONDITIONS:
            lo, hi = grouped_bounds(r, arm)
            clips.append(
                dict(
                    **cond,
                    calendar=arm,
                    gaps=len(r["gaps"]),
                    gain_long=int(ref["gain_long"]),
                    gain_sustained=int(ref["gain_sustained"]),
                    lower_mm=lo / 1.0e6,
                    upper_mm=hi / 1.0e6,
                    whole_lower_mm=r["bounds"][arm][0] / 1.0e6,
                    whole_upper_mm=r["bounds"][arm][1] / 1.0e6,
                )
            )
    require(len(gaps) == 38, "review interval count")
    for arm in CONDITIONS:
        group = [r for r in clips if r["calendar"] == arm]
        for threshold in (3, 4, 5):
            passed = [r for r in group if r["upper_mm"] <= threshold]
            failed = [r for r in group if r["lower_mm"] > threshold]
            total.append(
                dict(
                    calendar=arm,
                    budget=threshold,
                    witness=len(passed),
                    exceeded=len(failed),
                    unresolved=len(group) - len(passed) - len(failed),
                    fast_groups=sum(r["gain_sustained"] > 0 for r in passed),
                    long_frames=sum(r["gain_long"] for r in passed),
                    fast_frames=sum(r["gain_sustained"] for r in passed),
                )
            )
    return dict(gaps=gaps, group_checks=clips, contact_summary=total)


def counterexamples(rows, *, continuous=False):
    panel = "additive" if continuous else "challenge"
    baseline = {
        (r["kind"], int(r["group"])): r
        for r in prior("force_trials")
        if r["variant"] == "practical_solved5" and r["new_whole"] == "1"
    }
    intended = {(k, g, s, f) for (k, g) in baseline for s in SHIFTS for f in (k, "zero")}
    out = []
    seen = set()
    for row in rows:
        if row["panel"] == "clip":
            continue
        k, g, s, f = [row[key] for key in ("kind", "group", "shift", "signal")]
        require(row["panel"] == panel and (k, g, s, f) not in seen, "unknown or duplicated challenge")
        seen.add((k, g, s, f))
        prev = baseline[k, g]
        require(abs((row["phase"] - s - float(prev["phase"]) + 0.5) % 1 - 0.5) <= 1.0e-6, "wrong phase")
        require(row["hz"] == int(prev["hz"]) and set(row["results"]) == set(TRIALS), "invalid control")
        lo, hi = row["bounds"]
        require(0 <= lo <= hi, "invalid exact bound")
        if continuous and f == "zero":
            require(hi <= 2 and row["peak_mm"] == 0, "analytic control changed")
        if not continuous and s == 0 and f != "zero":
            require(
                abs(hi / 1.0e6 - float(prev["upper_mm"])) < 1.1e-6
                and row["results"]["practical_solved5"][2] == int(prev["extra"]),
                "selected case mismatch",
            )
        n = row["n"]
        for tier in TRIALS:
            y, long, extra, full, long_full = row["results"][tier]
            require(
                0 <= long <= y <= n
                and 0 <= extra == y - row["results"]["incomplete"][0]
                and full == int(y == n)
                and long_full == int(long == n),
                "invalid control counts",
            )
            out.append(
                dict(
                    group=g,
                    kind=k,
                    signal=f,
                    delta_frames=s,
                    hz=row["hz"],
                    phase=round(row["phase"], 8),
                    frames=n,
                    true_lower_mm=lo / 1e6,
                    true_upper_mm=hi / 1e6,
                    peak_delta_mm=round(row["peak_mm"], 6),
                    tier=tier,
                    kept=y,
                    long=long,
                    new_frames=extra,
                    complete=full,
                    whole_long=long_full,
                )
            )
    require(seen == intended and len(seen) == 70, "missing phase control")
    return {"additive" if continuous else "phase": out}


def pair_stats(a, b, select):
    """All attempts stay in the four success cells. Error deltas use common finishes only."""
    trials = a["trials"]
    require(
        a["xi"] == b["xi"] and trials == b["trials"] and a["condition"] == b["condition"],
        "unpaired trials",
    )

    def extract(row):
        success = np.asarray(row["failed"]).reshape(-1, trials)[select] < 0
        error = np.asarray(row["errors"]).reshape(-1, trials, len(METRICS))[select]
        return success, error

    x, u = extract(a)
    y, v = extract(b)
    ok = x & y
    summary = dict(
        trials=x.size,
        left_ok=int(x.sum()),
        right_ok=int(y.sum()),
        shared=int(ok.sum()),
        lost=int((x & ~y).sum()),
        gained=int((y & ~x).sum()),
        neither=int((~x & ~y).sum()),
    )
    count = ok.sum(axis=1)
    good = count > 0
    summary["windows"] = int(good.sum())
    for j, name in enumerate(METRICS):
        z = (v - u)[:, :, j]
        changes = (z * ok).sum(axis=1)[good] / count[good]
        summary[name + "_left"] = round(float(u[:, :, j][ok].mean()), 6) if ok.any() else ""
        summary[name + "_right"] = round(float(v[:, :, j][ok].mean()), 6) if ok.any() else ""
        summary[name + "_delta"] = round(float(z[ok].mean()), 6) if ok.any() else ""
        summary[name + "_worse"] = int((changes > 0).sum())
    return summary


def tracking_inputs(log, starts):
    require(len(log["meta"]) == 1, "incomplete metadata")
    meta = log["meta"][0]
    require(
        meta["source"] == SOURCE
        and meta["modules"] == SCRIPTS
        and meta["controller"] == CHECKPOINT
        and meta["evaluator"] == EVALUATOR
        and meta["seed"] == SEED,
        "policy or feature extraction changed",
    )
    require(
        meta["starts"] == starts and len(starts) == len(set(map(tuple, starts))) == 48,
        "schedule does not match source tests",
    )
    require(
        tuple(meta["probe_fields"]) == PROBES
        and tuple(meta["metrics"]) == METRICS
        and (
            meta["history"],
            meta["n_joints"],
            meta["obs_dim"],
            meta["goal_dim"],
            meta["sensor_stateful"],
        )
        == (10, 29, 99, 730, False),
        "unverified policy interface",
    )
    require(
        meta["setup"]["iterations"] == 40
        and meta["setup"]["linesearch"] == 80
        and len(meta["parity"]) == 4
        and max(meta["parity"]) < 2.0e-5,
        "history or physics settings differ",
    )
    arms = [
        ("baseline", "clean"),
        ("baseline", "duplicate"),
        ("direct", "constant_3"),
        *((c, k) for k in REPLAY_CASES[2:] for c in ("source", "direct")),
    ]
    windows = {}
    for r in log["probe"]:
        k = r["channel"], r["key"]
        array = np.asarray(r["values"])
        require(
            k not in windows and array.shape == (48, len(PROBES)) and np.isfinite(array).all(),
            "bad probe",
        )
        require(not np.any(array[:, 7:9]), "estimated root Z changed the policy inputs")
        if k[0] == "baseline":
            require(not array.any(), "nonzero baseline change")
        if k[0] == "direct":
            require(not np.any(array[:, 1]), "direct translation changed joint angles")
        windows[k] = array
    require(windows.keys() == set(arms), "missing probes")
    trials = {}
    for row in log["track"]:
        key = row["channel"], row["key"], row["condition"]
        n = row["trials"] * 48
        require(
            row["trials"] == (1 if key[-1] == "nominal" else 10) and key not in trials,
            "unexpected trial",
        )
        failed = np.asarray(row["failed"])
        why = np.asarray(row["reasons"])
        err = np.asarray(row["errors"])
        require(
            failed.shape == why.shape == (n,)
            and err.shape == (n, len(METRICS))
            and np.isfinite(err).all()
            and (err >= 0).all(),
            "missing controller metrics",
        )
        require(
            ((failed == -1) == (why == 0)).all()
            and ((failed == -1) | ((failed >= 1) & (failed < FRAMES))).all(),
            "invalid termination",
        )
        if key[0] == "baseline":
            np.testing.assert_allclose(err[:, [0, 2, 3]], err[:, [4, 5, 6]], rtol=0, atol=0.00011)
        trials[key] = row
    require(set(trials) == {(*a, c) for a in arms for c in ("nominal", "dr")}, "incomplete replays")
    return arms, windows, trials


def tracking(log, windows):
    starts = [
        [r["take"], r["start"]] for r in windows if r["gate"] == "base" and r["condition"] == "clean"
    ]
    arms, probes, tracks = tracking_inputs(log, starts)
    maxima = {"estimate_obs_max", "estimate_goal_max", "command_peak_mrad"}
    summary = []
    signals = []
    within = []
    vs_clean = []
    by_gate = []
    for channel, key in arms:
        v = probes[channel, key]
        for j, (t, a) in enumerate(starts):
            within.append(
                dict(
                    channel=channel,
                    condition=key,
                    take=t,
                    start=a,
                    **{x: round(float(v[j, i]), 10) for i, x in enumerate(PROBES)},
                )
            )
        signals.append(
            dict(
                channel=channel,
                condition=key,
                **{
                    x: round(float(v[:, i].max() if x in maxima else v[:, i].mean()), 10)
                    for i, x in enumerate(PROBES)
                },
            )
        )
    clean = ("baseline", "clean")
    pairs = [(clean, arm) for arm in arms if arm != clean]
    for mm in (3, 10):
        for c in ("direct", "source"):
            for key in ("rapid", "permuted", "raised", "lowered"):
                pairs.append(((c, f"slow_{mm}"), (c, f"{key}_{mm}")))
            pairs.append(((c, f"lowered_{mm}"), (c, f"raised_{mm}")))
        for key in CHANGES:
            pairs.append((("direct", f"{key}_{mm}"), ("source", f"{key}_{mm}")))
    for setting in ("nominal", "dr"):
        for left, right in pairs:
            a, b = tracks[(*left, setting)], tracks[(*right, setting)]
            core = dict(
                setting=setting,
                base_stage=left[0],
                base_condition=left[1],
                stage=right[0],
                condition=right[1],
            )
            for take in ("all", *SOURCE):
                indices = [i for i, (k, _) in enumerate(starts) if take in (k, "all")]
                summary.append(dict(**core, take=take, **pair_stats(a, b, indices)))
            if left == clean and setting == "dr":
                for j, (take, start) in enumerate(starts):
                    vs_clean.append(dict(**core, take=take, start=start, **pair_stats(a, b, [j])))
                if right[0] == "source":
                    for name in (
                        "base",
                        "pressure0",
                        "practical_solved5",
                        "angular125_practical_solved5",
                    ):
                        losses = [r for r in windows if r["gate"] == name and r["condition"] == right[1]]
                        require(
                            [[r["take"], r["start"]] for r in losses] == starts,
                            "pairing schedule mismatch",
                        )
                        for level in ("dropped", "unchanged", "improved"):
                            subset = [
                                j
                                for j, r in enumerate(losses)
                                if (
                                    "dropped"
                                    if r["before"] > r["after"]
                                    else "improved"
                                    if r["before"] < r["after"]
                                    else "unchanged"
                                )
                                == level
                            ]
                            if subset:
                                by_gate.append(
                                    dict(
                                        **core,
                                        gate=name,
                                        change=level,
                                        selected=len(subset),
                                        **pair_stats(a, b, subset),
                                    )
                                )
    return dict(
        features=signals,
        feature_windows=within,
        paired=summary,
        trial_windows=vs_clean,
        by_gate=by_gate,
        common=common(tracks, arms, starts),
    )


def crossed(raw, comparisons):
    """Compare cross-over arms on the native clock. No production masks consume the output."""
    originals = {(r["take"], r["condition"]): r for r in raw}
    keyed = {(r["take"], r["condition"]): r for r in comparisons}
    require(
        len(keyed) == len(comparisons) == len(SOURCE) * len(CROSS_CASES), "unpaired A × pose controls"
    )
    details = []
    metrics = ("kept", "clips", "short", "long_frames", "sustained")
    for k in CROSS_CASES:
        for t in SOURCE:
            check = keyed[t, k]
            require(check["source"] == SOURCE[t], "wrong input for paired A × pose controls")
            clean = originals[t, "clean"]
            dirty = originals[t, k]
            panels = {
                "clean": clean["methods"]["base"],
                "labels": check["labels"],
                "poses": check["poses"],
                "both": dirty["methods"]["base"],
            }
            for p, q in (("clean", "poses"), ("both", "labels")):
                require(
                    all(panels[p][j] == panels[q][j] for j in ("source_edge", "allowed")),
                    "A labels do not match",
                )
            if all(panels["clean"][j] == panels["both"][j] for j in ("source_edge", "allowed")):
                require(
                    panels["labels"] == panels["clean"] and panels["poses"] == panels["both"],
                    "changed outcomes with identical masks",
                )
            n = clean["n"]
            for gate in ARMS:
                states = {
                    p: (bits(v["keep"][gate], n), bits(v["edge"], n), bits(v["fast"], n))
                    for p, v in panels.items()
                }
                for v in panels.values():
                    require(
                        not (bits(v["keep"][gate], n) & ~bits(v["allowed"], n)).any(),
                        "crossed A violated",
                    )
                counts = {
                    p: structural(z, states["clean"], clean["dt"], clean["starts"])
                    for p, z in states.items()
                }
                for metric in metrics:
                    details.append(
                        dict(
                            condition=k,
                            gate=gate,
                            take=t,
                            metric=metric,
                            **effects({p: stats[metric] for p, stats in counts.items()}),
                        )
                    )
    totals = []
    for k in CROSS_CASES:
        for gate in ARMS:
            for metric in metrics:
                group = [
                    r for r in details if (r["condition"], r["gate"], r["metric"]) == (k, gate, metric)
                ]
                require(len(group) == len(SOURCE), "missing crossing")
                total = effects(
                    {p: sum(r[p] for r in group) for p in ("clean", "labels", "poses", "both")}
                )
                totals.append(dict(condition=k, gate=gate, metric=metric, **total))
    return dict(crossed=totals, crossed_take=details)


def effects(data):
    """Signed changes under both update orders, including their interaction."""
    a = data["labels"] - data["clean"]
    b = data["poses"] - data["clean"]
    joint = data["both"] - data["clean"]
    x = joint - a - b
    return dict(
        **data,
        labels_first=a,
        poses_first=b,
        labels_last=joint - b,
        poses_last=joint - a,
        interaction=x,
        net=joint,
        labels_average=a + x / 2,
        poses_average=b + x / 2,
    )


def common(tracks, arms, starts):
    """Hold the trial population fixed across ALL methods as a survivor sensitivity check."""
    rows = []
    for setting in ("nominal", "dr"):
        records = [tracks[(*arm, setting)] for arm in arms]
        trials = records[0]["trials"]
        ok = np.all(np.array([r["failed"] for r in records]) < 0, axis=0)
        clean = np.asarray(records[0]["errors"])
        for take in ("all", *SOURCE):
            subset = np.repeat([take in ("all", k) for k, _ in starts], trials)
            good = ok & subset
            require(good.any(), "no common trials")
            for r in records:
                values = np.asarray(r["errors"])[good]
                delta = values - clean[good]
                rows.append(
                    dict(
                        setting=setting,
                        take=take,
                        stage=r["channel"],
                        condition=r["key"],
                        trials=int(subset.sum()),
                        shared=int(good.sum()),
                        completed=int(((np.array(r["failed"]) < 0) & subset).sum()),
                        **{k: round(float(values[:, i].mean()), 6) for i, k in enumerate(METRICS)},
                        **{
                            k + "_delta": round(float(delta[:, i].mean()), 6)
                            for i, k in enumerate(METRICS)
                        },
                    )
                )
    return rows


def phase_summary(tables):
    out = []
    for name in ("phase", "additive"):
        for tier in TRIALS:
            for series in ("base", "shift"):
                for perturb in ("zero", "load"):
                    sampled = [
                        r
                        for r in tables[name]
                        if r["tier"] == tier
                        and (r["signal"] == "zero") == (perturb == "zero")
                        and (r["delta_frames"] == 0) == (series == "base")
                    ]
                    require(len(sampled) == (5 if series == "base" else 30), "invalid panel")
                    out.append(
                        dict(
                            panel=name,
                            condition=series,
                            signal=perturb,
                            tier=tier,
                            cases=len(sampled),
                            complete=sum(r["complete"] for r in sampled),
                            partial=sum(0 < r["kept"] < r["frames"] for r in sampled),
                            complete_long=sum(r["whole_long"] for r in sampled),
                            gained=sum(r["new_frames"] > 0 for r in sampled),
                            frames=sum(r["frames"] for r in sampled),
                            kept=sum(r["kept"] for r in sampled),
                            added_frames=sum(r["new_frames"] for r in sampled),
                            long_frames=sum(r["long"] for r in sampled),
                            largest_upper_mm=max(r["true_upper_mm"] for r in sampled),
                        )
                    )
    return out


def superposed(data):
    """Score against the original geometric intervals even when the measurement moves."""
    from scripts.noise_controls import NOISE, TIERS, tests

    spec = list(tests())
    keyed = {(r["index"], r["condition"]): r for r in data}
    expected = {(j, k) for j in range(len(spec)) for k in NOISE}
    require(keyed.keys() == expected and len(keyed) == len(data), "missing paired scenes")
    tiers = ("doc", "base", "angular125", *TIERS, *("angular125_" + k for k in TIERS))
    sums = {}
    details = []
    for i, case in enumerate(spec):
        original = keyed[i, "clean"]
        n = original["n"]
        zone = bits(original["zone"], n)
        require(
            zone.any() and zone.sum() == original["target_frames"] == original["overlap"],
            "uncovered target",
        )
        for k in NOISE:
            r = keyed[i, k]
            require(
                {field: val for field, val in r.items() if field not in ("score", "condition")}
                == {
                    field: val for field, val in original.items() if field not in ("score", "condition")
                },
                "changed ground truth",
            )
            require(
                r["panel"] == case[0] and r["kind"] == case[1] and set(r["score"]) == set(tiers),
                "wrong panel",
            )

            def masks(item):
                result = {}
                for tier, (y, cuts) in item["score"].items():
                    b = bits(y, n)
                    result[tier] = b[zone], long_mask(b, bits(cuts, n), 1 / 30)[zone]
                for a, prefix in (("base", ""), ("angular125", "angular125_")):
                    previous = bits(item["score"][a][0], n)
                    for g in reversed(TIERS):
                        current = bits(item["score"][prefix + g][0], n)
                        require(not (current & ~previous).any(), "unreviewed acceptance")
                        previous = current
                return result

            measured = masks(r)
            reference = masks(original)
            if r["panel"] == "height":
                category = f"height_{abs(int(r['mm']))}"
            elif r["panel"] == "hold":
                category = f"hold_{int(r['mm'])}"
            else:
                category = r["kind"]
            for name in tiers:
                y, long = measured[name]
                b, z = reference[name]
                family = name.removeprefix("angular125_")
                base = measured[family if family != "angular125" else "base"]
                v = dict(
                    cases=1,
                    frames=len(y),
                    kept=int(y.sum()),
                    long_frames=int(long.sum()),
                    all_kept=int(y.all()),
                    all_long=int(long.all()),
                    some_long=int(long.any()),
                    entered=int((y & ~b).sum()),
                    lost=int((b & ~y).sum()),
                    entered_long=int((long & ~z).sum()),
                    left_long=int((z & ~long).sum()),
                    angular_added=int((y & ~base[0]).sum()),
                    angular_lost=int((base[0] & ~y).sum()),
                    angular_long_added=int((long & ~base[1]).sum()),
                    angular_long_lost=int((base[1] & ~long).sum()),
                )
                details.append(
                    dict(
                        index=i,
                        panel=r["panel"],
                        kind=r["kind"],
                        category=category,
                        level_mm=r.get("mm", ""),
                        duration=r.get("duration", ""),
                        v=r.get("v", ""),
                        phase=r.get("phase", ""),
                        condition=k,
                        gate=name,
                        **v,
                    )
                )
                group = sums.setdefault((category, k, name), defaultdict(int))
                for key, value in v.items():
                    group[key] += value
    return dict(
        stress=[dict(category=c, condition=k, gate=g, **v) for (c, k, g), v in sums.items()],
        stress_cases=details,
    )


def drift_review(records, source, superposed_rows):
    """Audit remedies against the original per-frame masks and unedited truth intervals."""
    from scripts.noise_controls import NOISE
    from scripts.noise_drift import jobs

    original = {(r["take"], r["condition"]): r for r in source}
    scenes = {(r["index"], r["condition"]): r for r in superposed_rows}
    key = {(r["case"], r["index"], r["condition"]): r for r in records}
    require(len(key) == len(records) and set(key) == {j[:3] for j in jobs(None)}, "missing drift panel")
    stats = []
    totals = {}
    for (case, i, k), r in key.items():
        n = r["n"]
        dt = r["dt"]
        c = bits(r["cuts"], n)
        y = bits(r["old"], n)
        wide = bits(r["wide"], n)
        offer = bits(r["applied"], n)
        flag = bits(r["shift"], n)
        require(
            not (y & ~wide).any() and not (wide & ~y & ~offer).any(), "inconsistent additional evidence"
        )
        require(not (wide & ~bits(r["a"], n)).any(), "quality override")
        require(not (bits(r["guard"], n) & wide & ~y).any(), "force override")
        if case == "source":
            take = list(SOURCE)[i]
            ref = original[take, k]["methods"]["base"]
            require(r["source"] == SOURCE[take] and r["take"] == take, "incorrect source hash")
            require(
                r["cuts"] == ref["edge"]
                and r["old"] == ref["keep"]["pressure0"]
                and r["before"] == ref["keep"]["practical_solved5"],
                "source evidence mismatch",
            )
            z = np.ones(n, bool)
            cat = "run"
            col = k
        elif case == "scene":
            take = ""
            row = scenes[i, k]
            require(
                [r["old"], r["cuts"]] == row["score"]["pressure0"]
                and row["zone"] == r["zone"]
                and r["before"] == row["score"]["practical_solved5"][0]
                and k in NOISE,
                "scene changed",
            )
            z = bits(r["zone"], n)
            col = k
            cat = (
                (row["panel"] + "_" + str(abs(row["mm"])))
                if row["panel"] in ("height", "hold")
                else row["kind"]
            )
        else:
            require(abs(dt * i - 1) < 1.0e-9 and i in (30, 60, 120), "invalid measurement clock")
            take = ""
            z = bits(r["zone"], n)
            col = str(k)
            cat = "same_observation"
        old_long = long_mask(y, c, dt)
        measures = dict(
            cases=1,
            frames=int(z.sum()),
            support_distance=int((bits(r["distance"], n) & z).sum()),
            warnings=int((flag & z).sum()),
            proposal=int((bits(r["tentative"], n) & ~y & z).sum()),
            guarded=int((offer & ~y & z).sum()),
        )
        for name, mask in (
            ("old", y),
            ("relative", wide),
            ("screened", y & ~flag),
            ("joint", wide & ~flag),
        ):
            long = long_mask(mask, c, dt)
            measures.update(
                {
                    name + "_kept": int((mask & z).sum()),
                    name + "_long": int((long & z).sum()),
                    name + "_all_long": int(long[z].all()),
                    name + "_entered": int((z & long & ~old_long).sum()),
                    name + "_exited": int((z & ~long & old_long).sum()),
                }
            )
        stats.append(dict(panel=case, category=cat, index=i, take=take, condition=col, **measures))
        count = totals.setdefault((cat, col), defaultdict(int))
        for field, v in measures.items():
            count[field] += v
    return dict(
        drift_cases=stats, drift=[dict(category=c, condition=k, **m) for (c, k), m in totals.items()]
    )
