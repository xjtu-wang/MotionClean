"""Post-hoc cross checks of a frozen simulator. No imported measurement can select a pose."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from motionclean.core import ranges
from motionclean.run_gait_report import long_mask
from motionclean.tolerance_segments import bridge_windows, complete_clips
from scripts.run_tolerance_tracker import ONSET, reference_offsets, select_windows, starts
from scripts.tolerance_inputs import BENCH, load, require, schedules, strict_rows, validate_report

MEASURES = (
    "g_mpbpe_mm",
    "mpbpe_mm",
    "mpjpe_mrad",
    "joint_mae_mrad",
    "root_position_mm",
    "root_z_mm",
    "ankle_z_mm",
)
FIXED = ("extended", "eight", "long")
COMPLETE = ("accepted", "aligned", "robot")


def rounded(data):
    return round(float(np.mean(data)), 5) if np.size(data) else ""


def errors(r, ids):
    require(tuple(r["metrics"]) == MEASURES, "changed readout")
    q = [r["targets"][i] for i in ids]
    return (np.asarray([x[4] for x in q]), np.asarray([x[5] for x in q]), np.array([x[6] for x in q]))


def evaluate(r, ids):
    f, code, e = errors(r, ids)
    ok = f == -1
    require(np.isin(code, [0, 1, 2, 3]).all(), "unmapped termination")
    data = dict(
        windows=len(ids),
        trials=f.size,
        success=int(ok.sum()),
        full=int(ok.all(1).sum()),
        failed_height=int((code == 1).sum()),
        failed_pose=int((code == 2).sum()),
        failed_both=int((code == 3).sum()),
        median_failure_s=round(float(np.median(f[~ok])) / 50, 4) if (~ok).any() else "",
    )
    data.update({k: rounded(e[ok, j]) for j, k in enumerate(MEASURES)})
    root = e[ok, MEASURES.index("root_position_mm")]
    data.update(
        world_over500=int((root > 500).sum()),
        worst_root_mm=round(float(root.max()), 5) if root.size else "",
    )
    return data


def identity(r):
    return [tuple(v[:3]) for v in r["targets"]]


def paired(a, b, ids):
    require(
        a["condition"] == b["condition"]
        and a["seed"] == b["seed"]
        and a["xi"] == b["xi"]
        and identity(a) == identity(b),
        "not a paired experiment",
    )
    f, _, x = errors(a, ids)
    g, _, y = errors(b, ids)
    hit = (f < 0) & (g < 0)
    out = dict(
        trials=g.size,
        shared=int(hit.sum()),
        lost=int(((f < 0) & (g >= 0)).sum()),
        gained=int(((g < 0) & (f >= 0)).sum()),
        neither=int(((f >= 0) & (g >= 0)).sum()),
    )
    for k in ("mpbpe_mm", "root_z_mm", "ankle_z_mm"):
        pos = MEASURES.index(k)
        delta = y[:, :, pos] - x[:, :, pos]
        by_window = [np.mean(v[q]) for q, v in zip(hit, delta, strict=True) if q.any()]
        out.update(
            {
                k + "_before": rounded(x[hit, pos]),
                k + "_after": rounded(y[hit, pos]),
                k + "_change": rounded(delta[hit]),
                k + "_windows": len(by_window),
                k + "_worse": int(np.sum(np.asarray(by_window) > 0)),
            }
        )
    return out


def calendar(raw, bank):
    plan = schedules(raw, bank["lp"], bank["merged"])
    complete = complete_clips(raw, strict_rows(), bank["lp"], bank["merged"])
    require(len(complete) == 275, "mixed and fast intervals must be deduplicated")
    expected = {k: sorted(complete) for k in COMPLETE}
    expected["init"] = sorted((t, i, i + 61) for t, i in bridge_windows(raw))
    expected["onset"] = {
        label: [(t, i, j) for t, q in starts(plan["onset"], label).items() for i, j in q]
        for label in ONSET
    }
    for k, seconds in (("extended", 4), ("eight", 8), ("long", 30), ("human", 4), ("after", 4)):
        expected[k] = []
        for r in raw:
            if r["family"] != "run":
                continue
            name, n = r["take"], r["n"]
            positions = select_windows(n, "clean" if k in FIXED else "human", False, seconds)
            expected[k].extend((name, i, i + 30 * seconds + 1) for i in positions)
    return expected, complete


def condition_rows(panels, expected, complete):
    scores = []
    comparisons = []
    starts_table = []
    for k, p in panels.items():
        for (condition, method), r in p.items():
            schedule = expected[k] if k != "onset" else expected[k][method.split("_")[0]]
            require(schedule == identity(r), f"changed or misordered trials {k} {method}")
            selected = defaultdict(list)
            prefix = method.split("_")[0] + "_" if k == "onset" else ""
            comparator = prefix + ("pelvis5" if k in ("aligned", "robot") else "clean")
            old = p[condition, comparator]
            for i, x in enumerate(schedule):
                selected["all", "all"].append(i)
                if k in COMPLETE:
                    for tag in complete[x]:
                        selected[tag].append(i)
                if k == "onset":
                    starts_table.append(
                        dict(
                            take=x[0],
                            start=x[1],
                            end=x[2],
                            phase=prefix[:-1],
                            method=method[len(prefix) :],
                            condition=condition,
                            **evaluate(r, [i]),
                        )
                    )
            for (scope, layer), ids in selected.items():
                key = dict(
                    panel=k,
                    condition=condition,
                    method=method,
                    scope=scope,
                    variant=layer,
                    seed=r["seed"],
                )
                scores.append(dict(**key, **evaluate(r, ids)))
                if condition == "dr" and method != comparator:
                    comparisons.append(dict(**key, baseline=comparator, **paired(old, r, ids)))
    return dict(tracking=scores, paired=comparisons, starts=starts_table)


def groups_complete(panels, complete):
    rows = []
    for name in COMPLETE:
        panel = panels[name]
        for (cond, method), r in panel.items():
            if cond != "dr":
                continue
            for i, (t, a, b) in enumerate(identity(r)):
                tags = complete[t, a, b]
                rows.append(
                    dict(
                        panel=name,
                        method=method,
                        take=t,
                        start=a,
                        end=b,
                        frames_50=r["frames"][i],
                        mixed=" ".join(k for scope, k in tags if scope == "mixed"),
                        sustained=" ".join(k for scope, k in tags if scope == "sustained"),
                        **evaluate(r, [i]),
                    )
                )
    return rows


def has_support(y, cut, dt, i, j):
    # A two-second subinterval must be present *within* the selected window.
    return bool(y[i:j].all() and not cut[i + 1 : j].any()), bool(long_mask(y[i:j], cut[i:j], dt).any())


def window_check(panels, tracks, raw, physical):
    totals = []
    cross = []
    details = []
    by_name = {r["take"]: r for r in raw if r["family"] == "run"}
    lp = {
        (q["take"], q["start"], q["end"]): q
        for q in physical
        if q["model"] in ("material", "excluded") and q["panel"] == "benchmark"
    }
    require(set(lp) == set(identity(panels["extended"]["dr", "clean"])), "incomplete LP schedule")
    for key in FIXED:
        tr = panels[key]["dr", "clean"]
        nom = panels[key]["nominal", "clean"]
        blocks = defaultdict(list)
        cells = defaultdict(list)
        for i, (t, a, b) in enumerate(identity(tr)):
            arms = tracks[t]
            dt = by_name[t]["dt"]
            test = {method: has_support(y, edge, dt, a, b) for method, (y, edge) in arms.items()}
            accepted = {k for k, v in test.items() if v[0]}
            long = {k for k, v in test.items() if v[1]}
            for view in ("complete", "within"):
                got = accepted if view == "complete" else long
                for k in arms:
                    blocks[view, k, "kept" if k in got else "rejected"].append(i)
                    if k in got and "incomplete" not in got:
                        blocks[view, k, "gained"].append(i)
                    if k not in got and "incomplete" in got:
                        blocks[view, k, "lost"].append(i)
                for method, left, right in (
                    ("quality", "doc", "now"),
                    ("scene", "doc_native", "now_flat"),
                    ("trial", "doc_native", "practical_solved5"),
                    ("trial_vs_r2", "now_flat", "practical_solved5"),
                    ("trial_vs_anchor", "incomplete", "practical_solved5"),
                ):
                    label = (
                        ("both" if right in got else "doc_only")
                        if left in got
                        else ("current_only" if right in got else "neither")
                    )
                    cells[view, method, label].append(i)
            lp_row = lp.get((t, a, b), {})
            details.append(
                dict(
                    panel=key,
                    take=t,
                    start=a,
                    end=b,
                    nominal=evaluate(nom, [i])["success"],
                    accepted=" ".join(sorted(accepted)),
                    within=" ".join(sorted(long)),
                    material_lower=lp_row.get("ref_mm", ""),
                    material_upper=lp_row.get("upper_mm", ""),
                    **evaluate(tr, [i]),
                )
            )
        for (field, method, mode), ids in blocks.items():
            totals.append(
                dict(
                    panel=key,
                    view=field,
                    method=method,
                    group=mode,
                    nominal=evaluate(nom, ids)["success"],
                    **evaluate(tr, ids),
                )
            )
        for (field, method, mode), ids in cells.items():
            cross.append(dict(panel=key, view=field, method=method, cell=mode, **evaluate(tr, ids)))
    return dict(tracking_windows=totals, tracking_cells=cross, fixed_windows=details)


def startup(panels, initial):
    index = {(r["take"], r["start"], r["end"]): r for r in initial}
    output = []
    for (c, method), r in panels["onset"].items():
        if c != "dr":
            continue
        phase, start = method.split("_")
        for i, key in enumerate(identity(r)):
            obs = index[key][start].copy()
            left, right = obs.pop("floor_mm")
            output.append(
                dict(
                    take=key[0],
                    start=key[1],
                    end=key[2],
                    phase=phase,
                    method=start,
                    left_mm=left,
                    right_mm=right,
                    **obs,
                    **evaluate(r, [i]),
                )
            )
    require(len(index) == 42 and len(output) == 84, "missing starting state")
    return output


def geometry(feet, floor, complete, tracks):
    """Minima refer to robot collision shapes, not the measured ankle or the actual rollout."""
    rows = []
    clips = []
    buckets = defaultdict(list)
    require(len(feet) == len(floor) == len(complete), "partial geometry table")
    for r, z in zip(feet, floor, strict=True):
        key = (r["take"], r["start"], r["end"])
        require(
            key in complete and key == (z["take"], z["start"], z["end"]) and r["model"] == z["model"],
            "geometry schedule",
        )
        t, a, b = key
        old, cuts0 = tracks[t]["incomplete"]
        source = long_mask(old, cuts0, 0.033333)
        n = 1 + 50 * (b - a - 1) // 30
        # Fractional frames use both bracketing source samples.
        lo = a + np.arange(n) * 3 // 5
        hi = a + (np.arange(n) * 3 + 4) // 5
        origin = np.where(~(old[lo] & old[hi]), 2, np.where(source[lo] & source[hi], 0, 1))
        samples = {k: np.array(r[k]).min(axis=1) * 0.01 for k in ("clean", "pelvis5", "shifted")}
        bounds = reference_offsets(samples["pelvis5"] * 0.001)
        for k in ("quantile", "extreme"):
            shift, values = z[k]
            require(abs(shift - bounds[k]) < 0.000006, "offset policy drifted")
            samples[k] = np.array(values) * 0.01
            np.testing.assert_allclose(samples[k] - samples["pelvis5"], shift * 1000, atol=0.011, rtol=0)
        for k, u in samples.items():
            require(len(u) == n and np.isfinite(u).all(), "geometry length")
            repeat = max((j - i for i, j in ranges(u < -10)), default=0)
            datum = dict(
                samples=n,
                below3=int((u < -3).sum()),
                below10=int((u < -10).sum()),
                below20=int((u < -20).sum()),
                below30=int((u < -30).sum()),
                above30=int((u > 30).sum()),
                min_mm=round(u.min(), 2),
                segments_below10=int(repeat > 0),
                runs_5=int(repeat >= 5),
            )
            clips.append(dict(method=k, take=t, start=a, end=b, **datum))
            for scope, variant in complete[key]:
                buckets[scope, variant, k].append(datum)
            if ("mixed", "practical_solved5") in complete[key]:
                for j, group in enumerate(("old_long", "old_short", "includes_new")):
                    v = u[origin == j]
                    if len(v):
                        rows.append(
                            dict(
                                method=k,
                                source=group,
                                take=t,
                                start=a,
                                end=b,
                                samples=len(v),
                                below10=int((v < -10).sum()),
                                below30=int((v < -30).sum()),
                                minimum=round(v.min(), 2),
                            )
                        )
    totals = []
    for (scope, variant, k), items in buckets.items():
        metrics = {name: (min if name == "min_mm" else sum)(r[name] for r in items) for name in items[0]}
        totals.append(dict(scope=scope, variant=variant, method=k, clips=len(items), **metrics))
    return dict(feet=totals, feet_attribution=rows, feet_clips=clips)


def fixed_pairs(panels):
    # Evaluate duplicate vs clean even when the declared perturbation was zero.
    rows = []
    for panel in ("human", "after", "init"):
        trials = panels[panel]
        control = trials["dr", "clean"]
        for (c, m), r in trials.items():
            if c != "dr" or m == "clean":
                continue
            for i, (t, a, b) in enumerate(identity(r)):
                data = paired(control, r, [i])
                resp = r["response"][i]
                values = r.get("geometry", [[None] * 6] * len(r["targets"]))[i]
                rows.append(
                    dict(
                        panel=panel,
                        take=t,
                        start=a,
                        end=b,
                        method=m,
                        change_z_mm=round(resp[0], 4),
                        mae_joint_mrad=round(resp[2], 5),
                        wrapped_mrad=values[0],
                        fk_mm=values[3],
                        **data,
                    )
                )
    return rows


def compare_sources(bank, tracks, folder):
    expected, clips = calendar(bank["raw"], bank)
    panels = {k: validate_report(k, load(folder, "g1-" + k)) for k in BENCH}
    output = condition_rows(panels, expected, clips)
    output["trial_clips"] = groups_complete(panels, clips)
    output.update(window_check(panels, tracks, bank["raw"], load(folder, "windows")))
    output["reset_geometry"] = startup(panels, load(folder, "g1-start"))
    output.update(geometry(load(folder, "g1-feet"), load(folder, "g1-floor"), clips, tracks))
    output["paired_windows"] = fixed_pairs(panels)
    output["human_quality"] = aligned_checks(panels, load(folder, "doc-aligned"))
    return output


def aligned_checks(panels, data):
    """Joint analysis only after the two upstream decision tracks have been sealed."""
    from scripts.document_report import site_range, unpack

    p = panels["human"]
    clean = p["dr", "clean"]
    duplicate = p["dr", "duplicate"]
    source = {(r["take"], r["mode"]): r for r in data}
    masks = {k: unpack(r) for k, r in source.items()}
    result = []
    for (condition, mode), perturbed in p.items():
        if condition != "dr" or mode in ("clean", "duplicate"):
            continue
        groups = defaultdict(list)
        for i, (take, a, b) in enumerate(identity(clean)):
            require(b == a + 121 and a + 60 in source[take, mode]["sites"], "unmatched perturbation")
            start, end = site_range(mode, a + 60, "aligned")

            def missed(on, method):
                obs = masks[take, on]
                return not obs[method][start:end].all() or obs[method + "_cut"][start + 1 : end].any()

            if any(missed("clean", key) for key in ("doc", "now")):
                groups["ineligible"].append(i)
                continue
            left, right = (missed(mode, key) for key in ("doc", "now"))
            k = ("both" if right else "doc") if left else ("current" if right else "neither")
            groups[k].append(i)
            groups["eligible"].append(i)
        require(len(groups["eligible"]) + len(groups.get("ineligible", [])) == 48, "wrong cohort size")
        for tag, ids in groups.items():
            result.append(
                dict(
                    mode=mode,
                    blocked=tag,
                    windows=len(ids),
                    clean=evaluate(clean, ids)["success"],
                    duplicate=evaluate(duplicate, ids)["success"],
                    changed=evaluate(perturbed, ids)["success"],
                    **paired(clean, perturbed, ids),
                )
            )
    return result
