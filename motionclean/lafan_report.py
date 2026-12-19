"""Audit paired LAFAN1 predictions, source indexes, height witnesses and optional samplers.

The three inputs are read only. No decision path imports this reporting module.
All frame coordinates are half-open indices in the original recording.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from .build_views import _level_ranges, flat_mask
from .core import digest, ranges, read, rows, stable_seed, write
from .inventory import environment, load_arrays
from .lafan import ARCHIVE_SHA256
from .lafan_probes import paired_inputs
from .lafan_scan import ARMS, verify
from .local_terrain import FIELDS
from .sample_audit import Dependencies, exposure, segment_stats
from .scene_controls import control_motion
from .scene_scan import SceneConfig, classify, scene_scan
from .terrain_controls import control_rows, slope_path
from .training import MODES, Windows, center_mask

ROOT = Path(__file__).resolve().parents[1] / "evidence" / "lafan"
DT = 0.033333
KINDS = (
    "stairs_up",
    "stairs_down",
    "stairs_over",
    "platform_up",
    "platform_down",
    "jump_up",
    "jump_down",
)
CHANNELS = {"minimum": "valid", "quality_pool": "a_pass", "b_only": "b_only", "flat_candidate": "fusion"}
HFD_KEYS = {"windows", "guard", "sampling_mode", "center_start", "center_end", "shorter_than_three"}


def table(dest, name, entries):
    entries = list(entries)
    if not entries:
        raise ValueError("empty table " + name)
    with (dest / (name + ".csv")).open("x", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(entries[0]), lineterminator="\n")
        w.writeheader()
        for v in entries:
            if entries[0].keys() != v.keys():
                raise ValueError("inconsistent fields " + name)
            w.writerow(v)


def grouped(data, by, *, maxima=(), skip=()):
    """Sum disjoint source counts. Only maxima may be combined by max."""
    groups = {}
    for d in data:
        group = tuple(d[x] for x in by)
        g = groups.setdefault(group, {x: d[x] for x in by})
        for key, v in d.items():
            if key in by or key in skip:
                continue
            g[key] = max(g.get(key, 0), v) if key in maxima else g.get(key, 0) + v
    return list(groups.values())


def read_refs(folder, records):
    def read_csv(name):
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    initial = read_csv("anchors.csv")
    additional = read_csv("extension.csv")
    revisions = read_csv("corrections.csv")
    if (len(initial), len(additional), len(revisions)) != (89, 26, 1):
        raise ValueError("unexpected reference set")
    out = defaultdict(list)
    for cohort, items in [("initial", initial), ("extension", additional)]:
        for r in items:
            n = records[r["take"]]["frames"]
            a, b = int(r["start"]), int(r["end"])
            if not 0 <= a < b <= n:
                raise ValueError("anchor bounds")
            out[r["take"]].append(dict(r, start=a, end=b, cohort=cohort))
    for mod in revisions:
        take = mod["take"]
        matches = [
            d
            for d in out[take]
            if d["kind"] == mod["kind"]
            and (d["start"], d["end"]) == (int(mod["original_start"]), int(mod["original_end"]))
        ]
        if len(matches) != 1 or mod["kind"] != "mixed":
            raise ValueError("ambiguous correction")
        a, b = int(mod["start"]), int(mod["end"])
        if not 0 <= a < b <= records[take]["frames"]:
            raise ValueError("correction bounds")
        # Keep both denominators intact. A corrected cohort is never summed with the original.
        for take, items in out.items():
            plus = []
            for v in items:
                if v["cohort"] == "initial" and v["kind"] == "mixed":
                    item = dict(v, cohort="revised")
                    if matches[0] is v:
                        item.update(start=a, end=b, witness=mod["reason"])
                    plus.append(item)
            items.extend(plus)
    return out


def timeline(d):
    t = np.arange(len(d["valid"]))
    return dict(frame=t, time=t * DT, dt=DT, cut_edges=d["cut_edges"], plane=d["plane"])


def parts(d, key):
    """Reconstruct source clips from saved signals, without trusting the exported intervals."""
    f = timeline(d)
    if key == "valid":
        return list(ranges(d[key]))
    if key == "b_only":
        f.update(plane=d["b_plane"], cut_edges=d["b_cut"])
    if key in ("legacy_kept", "raw_kept", "raw_pass", "a_pass"):
        return list(ranges(d[key], cut_edges=d["cut_edges" if key == "a_pass" else "raw_cut"]))
    return list(_level_ranges(d[key], f))


def verify_index(data, meta, records):
    """Check exact partition, not just total duration or legality of the individual endpoints."""
    found = defaultdict(list)
    for r in records:
        a, b = r["start"], r["end"]
        if (
            r["take"] != meta["take"]
            or r["parent_take"] != meta["take"]
            or r["dt"] != meta["dt"]
            or r["sha256"] != meta["sha256"]
            or r["split"] != "external_audit"
            or r["source_span"] != [a, b]
            or not 0 <= a < b <= meta["frames"]
            or r["authority"] != "review"
            or r["status"] != "candidate"
            or HFD_KEYS.intersection(r)
            or r["translation_z_m"] != -r["inverse_z_m"]
        ):
            raise ValueError("mixed sampling, metadata or inverse")
        view = r["view"]
        if view not in CHANNELS:
            if data["cut_edges"][a + 1 : b].any() or (data["quality"][a:b] == 2).any():
                raise ValueError("review crosses a cut")
            continue
        found[view].append((a, b))
        if view in ("flat_candidate", "b_only"):
            z = data["plane" if view == "flat_candidate" else "b_plane"][a:b]
            if not np.allclose(z, r["inverse_z_m"], rtol=0, atol=1e-9):
                raise ValueError("changing support plane")
    for view, key in CHANNELS.items():
        if found[view] != parts(data, key):
            raise ValueError("source partition mismatch " + view)
    return {v: len(found[v]) for v in CHANNELS}


def samplers(metadata, global_d, local_d):
    n = metadata["frames"]
    w = Windows.from_seconds(DT)
    values = {}
    stats = []
    for name, key, d in [
        ("document", "legacy_kept", global_d),
        ("quality", "a_pass", local_d),
        ("global", "fusion", global_d),
        ("local", "fusion", local_d),
    ]:
        clips = parts(d, key)
        lens = [b - a for a, b in clips]
        f = timeline(d)
        if key == "legacy_kept":
            f["cut_edges"] = d["raw_cut"]
        item = segment_stats(lens, DT)
        if item["frames"] != d[key].sum():
            raise ValueError("interval accounting")
        for mode in MODES:
            dep = Dependencies.of(n, clips, w, mode)
            values[(name, mode)] = dep
            expected = center_mask(f, d[key], w, constant_plane=(key == "fusion"), mode=mode)
            np.testing.assert_array_equal(dep.centers, expected)
            stats.append(
                dict(
                    take=metadata["take"],
                    family=metadata["family"],
                    source=n,
                    version=name,
                    mode=mode,
                    **item,
                    starts=int(dep.centers.sum()),
                    clips_without_start=dep.no_start,
                )
            )
    return values, stats


def flat_outcomes(meta, old, d):
    a, b = old["fusion"], d["fusion"]
    n = meta["frames"]
    q = d["quality"]
    current = d["a_pass"]
    if not np.array_equal(current, d["valid"] & (q == 0)) or not np.array_equal(
        b, current & flat_mask(d)
    ):
        raise ValueError("wrong QA input")
    for k in (
        "raw_pass",
        "raw_cut",
        "raw_mask",
        "raw_kept",
        "legacy_kept",
        "legacy_sem",
        "legacy_kin",
        "a_pass",
        "quality",
        "valid",
        "cut_edges",
    ):
        np.testing.assert_array_equal(old[k], d[k])
    out = dict(
        take=meta["take"],
        family=meta["family"],
        actor=meta["actor"],
        takes=1,
        frames=n,
        valid=int(d["valid"].sum()),
        raw_pass=int(d["raw_pass"].sum()),
        raw_a=int(d["raw_kept"].sum()),
        raw_short=int((d["raw_pass"] & ~d["raw_kept"]).sum()),
        legacy_semantic=int(d["legacy_sem"].sum()),
        legacy_kinematic=int(d["legacy_kin"].sum()),
        legacy_short=int(
            (d["raw_kept"] & ~d["legacy_sem"] & ~d["legacy_kin"] & ~d["legacy_kept"]).sum()
        ),
        document=int(d["legacy_kept"].sum()),
        quality=int(current.sum()),
        invalid=int((q == 2).sum()),
        review=int((q == 1).sum()),
        cuts=int(d["cut_edges"].sum()),
        global_b=int(old["b_only"].sum()),
        local_b=int(d["b_only"].sum()),
        global_kept=int(a.sum()),
        local_kept=int(b.sum()),
        global_empty=int(not a.any()),
        local_empty=int(not b.any()),
        gained=int((~a & b).sum()),
        lost=int((a & ~b).sum()),
        shared=int((a & b).sum()),
        net=int(b.sum() - a.sum()),
        elevated=int((d["elevated_plane"] & b).sum()),
        new_elevated=int((d["elevated_plane"] & b & ~a).sum()),
        global_clips=len(parts(old, "fusion")),
        local_clips=len(parts(d, "fusion")),
    )
    if out["raw_a"] != sum(
        out[k] for k in ("legacy_semantic", "legacy_kinematic", "legacy_short", "document")
    ):
        raise ValueError("document export not conserved")
    if not (
        out["shared"] + out["lost"] == out["global_kept"]
        and out["shared"] + out["gained"] == out["local_kept"]
    ):
        raise ValueError("paired balance")
    return out


def with_rates(d):
    d = dict(d)
    for k in (
        "frames",
        "raw_a",
        "document",
        "quality",
        "global_kept",
        "local_kept",
        "gained",
        "lost",
        "net",
    ):
        d[k + "_s"] = round(d[k] * DT, 6)
        if k != "frames":
            d[k + ("_pp" if k == "net" else "_pct")] = round(100 * d[k] / d["frames"], 5)
    return d


def route_rows(meta, old, new):
    """Describe competing gates in one explicit order. This is not a causal attribution."""
    out = []
    for mode, d in (("global", old), ("local", new)):
        unseen = np.ones(meta["frames"], bool)
        items = [
            ("native_invalid", ~d["valid"]),
            ("invalid", d["quality"] == 2),
            ("review", d["quality"] == 1),
            ("edge_or_multilevel", d["edge"] | (d["terrain"] == 2)),
            ("slope", d["terrain"] == 3),
            ("unresolved_plane", (d["terrain"] != 1) | ~np.isfinite(d["plane"])),
            ("span_boundary", ~d["proposal_guard"]),
            ("d_disagreement", d["conflict"]),
            ("other_support", d["support"] != 2),
            ("interaction", d["interaction_bits"] != 0),
            ("asset_review", d["asset_review"]),
            ("policy_review", d["policy_review"]),
            ("candidate", d["fusion"]),
        ]
        for name, signal in items:
            here = unseen & signal
            unseen &= ~signal
            if name == "candidate":
                np.testing.assert_array_equal(here, d["fusion"])
            out.append(
                dict(
                    take=meta["take"],
                    family=meta["family"],
                    version=mode,
                    gate=name,
                    first=int(here.sum()),
                    signal=int(signal.sum()),
                    gained=int((here & ~old["fusion"] & new["fusion"]).sum()),
                    lost=int((here & old["fusion"] & ~new["fusion"]).sum()),
                )
            )
        if unseen.any():
            raise ValueError("unaccounted decision")
    return out


def dynamics_row(meta, local, probe, limit):
    with_d = local["fusion"]
    no_d = local["fusion-no-D"]
    removed = no_d & ~with_d
    added = with_d & ~no_d
    status = local["d_status"]
    free = removed & (status == "flight_check") & (local["dynamic"] > limit)
    on = removed & probe["d_contact"] & (local["dynamic"] > limit)
    neighbor = removed & (status == "not_sampled")
    remaining = removed & ~(free | on | neighbor)
    dense = probe["dense_keep"]
    calibrated = probe["heel_calibrated"]
    plausible = free & probe["force_feasible_with_contact"]
    heel = plausible & probe["heel"]
    hypothetical = with_d | heel
    return dict(
        take=meta["take"],
        family=meta["family"],
        frames=len(with_d),
        sampled=int(np.isfinite(local["dynamic"]).sum()),
        eligible=int(np.isfinite(probe["dense"]).sum()),
        failures=int((status == "solver_failed").sum()),
        no_D=int(no_d.sum()),
        with_D=int(with_d.sum()),
        removed=int(removed.sum()),
        added=int(added.sum()),
        added_flight=int((added & local["flight"]).sum()),
        free=int(free.sum()),
        contact_gap=int((free & local["contact_gap"]).sum()),
        contact=int(on.sum()),
        neighbor=int(neighbor.sum()),
        other=int(remaining.sum()),
        dense=int(dense.sum()),
        dense_gained=int((dense & ~with_d).sum()),
        dense_lost=int((~dense & with_d).sum()),
        dense_mu035=int(probe["mu35"].sum()),
        dense_mu090=int(probe["mu90"].sum()),
        heel_calibrated=int((free & calibrated).sum()),
        force_possible=int(plausible.sum()),
        heel=int(heel.sum()),
        heel_tight=int((plausible & probe["heel_tight"]).sum()),
        heel_all=int((plausible & probe["heel_all"]).sum()),
        heel_any=int((plausible & probe["heel_any"]).sum()),
        heel_gap=int((heel & local["contact_gap"]).sum()),
        clips=len(parts(local, "fusion")),
        hypothetical_clips=len(list(_level_ranges(hypothetical, timeline(local)))),
    )


def local_evidence(take, old, d):
    selector = d["a_pass"]
    for k in FIELDS + (
        "ground_foot",
        "ground_knee",
        "ground_palm",
        "paired_reach",
        "policy_review",
        "v4_review",
        "slide_review",
        "v4_seat",
        "v4_jump",
        "v4_step",
        "conflict",
    ):
        z = selector & d[k]
        yield dict(
            take=take,
            signal=k,
            after_A=int(z.sum()),
            old=int((old["fusion"] & z).sum()),
            new=int((d["fusion"] & z).sum()),
            gained=int((~old["fusion"] & d["fusion"] & z).sum()),
            lost=int((old["fusion"] & ~d["fusion"] & z).sum()),
        )


def ablations(meta, old, new):
    for mode, d in (("global", old), ("local", new)):
        for arm in (*ARMS, "no_posture_veto"):
            if arm not in d or (arm == "no_posture_veto" and mode == "global"):
                continue
            x, y = d["fusion"], d[arm]
            yield dict(
                take=meta["take"],
                family=meta["family"],
                version=mode,
                variant=arm,
                frames=len(x),
                quality=int(d["a_pass"].sum()),
                kept=int(y.sum()),
                extra=int((y & ~x).sum()),
                missing=int((x & ~y).sum()),
            )


def compare_mask(ref, old, new, views):
    """All reported source hits and sampled-window hits share one reference mask."""
    x, y = old["fusion"], new["fusion"]
    # A half-second external collar is not part of the reference. It
    # quantifies collateral change that the core-only metric cannot show.
    halo = (maximum_filter1d(ref.astype(np.uint8), 31, mode="constant") > 0) & ~ref
    old_strict = views["global", "strict"]
    new_strict = views["local", "strict"]
    stats = dict(
        frames=int(ref.sum()),
        events=sum(1 for _ in ranges(ref)),
        quality=int((new["a_pass"] & ref).sum()),
        document=int((old["legacy_kept"] & ref).sum()),
        global_kept=int((x & ref).sum()),
        local_kept=int((y & ref).sum()),
        gained=int((~x & y & ref).sum()),
        lost=int((x & ~y & ref).sum()),
        global_events=sum(int(x[a:b].any()) for a, b in ranges(ref)),
        local_events=sum(int(y[a:b].any()) for a, b in ranges(ref)),
        no_D=int((new["fusion-no-D"] & ref).sum()),
        G=int((new["G"] & ref).sum()),
        posture_off=int((new["no_posture_veto"] & ref).sum()),
        B_only=int((new["b_only"] & ref).sum()),
        elevated=int((new["elevated_plane"] & ref & y).sum()),
        halo=int(halo.sum()),
        old_near=int((x & halo).sum()),
        new_near=int((y & halo).sum()),
        gained_near=int((~x & y & halo).sum()),
        lost_near=int((x & ~y & halo).sum()),
        near_new_start=int((halo & new_strict.centers & ~old_strict.centers).sum()),
    )
    for mode in ("strict", "return"):
        counts = exposure(ref, views["global", mode], views["local", mode])
        stats.update({mode + "_" + k: v for k, v in counts.items()})
    return stats


def eval_references(take, anchors, old, new, views):
    grouped_refs = defaultdict(list)
    singles = []
    for r in anchors:
        mask = np.zeros(len(old["valid"]), bool)
        mask[r["start"] : r["end"]] = True
        scores = compare_mask(mask, old, new, views)
        hits = "|".join(f"{a}-{b}" for a, b in ranges(new["fusion"] & mask))
        singles.append(dict(r, **scores, local_ranges=hits))
        kind = r["kind"]
        grouped_refs[r["cohort"], kind].append(mask)
        if kind in KINDS:
            grouped_refs[r["cohort"], "all_transfers"].append(mask)
        if kind in (*KINDS, "mixed"):
            grouped_refs[r["cohort"], "transfer_or_mixed"].append(mask)
    output = []
    for (cohort, key), masks in grouped_refs.items():
        combined = np.logical_or.reduce(masks)
        score = compare_mask(combined, old, new, views)
        output.append(
            dict(
                take=take,
                cohort=cohort,
                kind=key,
                takes=1,
                intervals=len(masks),
                any_local=sum(int((new["fusion"] & m).any()) for m in masks),
                **score,
            )
        )
    return singles, output


def witness_rows(take, probe, old, new, views):
    keys = sorted(k for k in probe if k.startswith(("split_", "three_")))
    if len(keys) != 20:
        raise ValueError("incomplete obstacle probes")
    for k in keys:
        ref = probe[k]
        scores = compare_mask(ref, old, new, views)
        yield dict(take=take, kind=k, recordings=1, positive=int(ref.any()), **scores)


def posture_rows(take, anchors, old, new, probe):
    for r in anchors:
        if r["kind"] not in ("ground_sit", "ground_lie", "crawl"):
            continue
        a, b = r["start"], r["end"]
        for label, d, force in (
            ("global", old, probe["global_dense"]),
            ("approach", old, probe["approach_dynamic"]),
            ("local", new, probe["dense"]),
        ):
            x = force[a:b]
            finite = np.isfinite(x)
            plane = np.repeat(probe["approach_z"], b - a) if label == "approach" else d["plane"][a:b]
            offset = plane[np.isfinite(plane)] - probe["approach_z"]

            def contact(k):
                masks = probe["approach_" + k] if label == "approach" else d["ground_" + k]
                return int(masks[a:b].sum())

            yield dict(
                take=take,
                kind=r["kind"],
                start=a,
                end=b,
                hypothesis=label,
                frames=b - a,
                relative_level_mm=round(float(np.median(offset)) * 1000, 3) if len(offset) else "",
                measured=int(finite.sum()),
                no_result=int((~finite).sum()),
                above=int((x > 0.14).sum()),
                foot=contact("foot"),
                palm=contact("palm"),
                knee=contact("knee"),
                kept=int(d["fusion"][a:b].sum()) if label != "approach" else "",
            )


def paired_intervals(data):
    """Descriptive paired resampling of whole actors or recordings. Never resample frames."""
    for scope in ["all", "walk", "obstacles"]:
        rows_ = [r for r in data if scope == "all" or r["family"] == scope]
        for key in ["take", "actor"]:
            groups = defaultdict(lambda: np.zeros(2))
            for r in rows_:
                groups[r[key]] += [r["net"], r["frames"]]
            x = np.stack(list(groups.values()))
            seed = stable_seed(scope + "_" + key, 20261219)
            rng = np.random.default_rng(seed)
            replicates = x[rng.integers(len(x), size=(5000, len(x)))].sum(axis=1)
            delta = 100 * replicates[:, 0] / replicates[:, 1]
            est = x.sum(0)
            without = est - x
            loo = 100 * without[:, 0] / without[:, 1]
            yield dict(
                group=scope,
                unit=key,
                n=len(x),
                seed=seed,
                resamples=len(delta),
                delta_pp=round(100 * est[0] / est[1], 5),
                p025=round(np.quantile(delta, 0.025), 5),
                p975=round(np.quantile(delta, 0.975), 5),
                omit_one_min=round(loo.min(), 5),
                omit_one_max=round(loo.max(), 5),
            )


def control_details():
    # Apply B on exactly the same valid input in each arm. No quality detector is assumed.
    for fps in (30, 60, 120):
        cases = []
        for rise, reverse in product((0, 0.020, 0.025), (True, False)):
            m, ref = slope_path(fps, rise, reverse)
            label = ("out_back" if reverse else "one_way") + f"_{round(rise * 1000)}mm"
            cases.append((label, m, ref))
        for name in (
            "single_lift",
            "alternating_lift",
            "stairs",
            "flat_steps",
            "stairs_no_return",
            "jump_up",
            "ballistic",
            "hover",
            "static",
            "squat",
            "squat_reach",
            "rear_seat",
            "ground_hands",
            "table_hands",
            "braking",
        ):
            m = control_motion(name, fps)
            cases.append((name, m, np.ones(len(m.frames), bool)))
        for name, m, ref in cases:
            for mode in ("global", "local"):
                cfg = SceneConfig(terrain_mode=mode)
                f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8), cfg)
                counts = {}
                for arm in ("G", "G+D", "fusion-no-D", "fusion-no-seat", "fusion"):
                    y = flat_mask({**f, **classify(f, cfg, arm)})
                    counts[arm] = int((ref & y).sum())
                yield dict(
                    case=name,
                    fps=fps,
                    mode=mode,
                    frames=len(ref),
                    reference=int(ref.sum()),
                    **counts,
                    strict=int((ref & center_mask(f, y, constant_plane=True)).sum()),
                )


def verify_probes(probes, original, candidate, metadata):
    verify(probes)
    manifest = read(probes / "checksums.json")
    cfg = read(probes / "params.json")
    if (
        cfg["archive_sha256"] != ARCHIVE_SHA256
        or cfg["original"] != digest(original / "checksums.json")
        or cfg["candidate"] != digest(candidate / "checksums.json")
    ):
        raise ValueError("probes with unpaired predictions")
    tests = list(rows(probes / "takes.jsonl"))
    if len(tests) != len(metadata) or {r["take"] for r in tests} != set(metadata):
        raise ValueError("incomplete paired checks")
    for t in tests:
        key = t["take"]
        if (
            not t["verified"]
            or t["sha256"] != metadata[key]["sha256"]
            or t["frames"] != metadata[key]["frames"]
            or f"masks/{key}.npz" not in manifest
            or (key.startswith("walk3_") and key + ".jsonl" not in manifest)
        ):
            raise ValueError("unverified probe " + key)
    if cfg.get("hold_freeze") and "hold.json" not in manifest:
        raise ValueError("unverified HOLD checks")


def compare(original, candidate, probes, dest, reference=ROOT):
    data, _, cfg = paired_inputs(original, candidate)
    verify_probes(probes, original, candidate, data)
    refs = read_refs(reference, data)
    dest.mkdir(parents=True, exist_ok=False)
    # Verify the concatenated index exactly matches the independent take exports.
    manifest = read(candidate / "checksums.json")
    if "views.jsonl" not in manifest:
        raise ValueError("missing clean index")
    index_hash = hashlib.sha256()
    index_counts = Counter()
    for meta in rows(candidate / "takes.jsonl"):
        index_path = Path("indexes") / (meta["take"] + ".jsonl")
        if str(index_path) not in manifest:
            raise ValueError("missing clean index part")
        index_hash.update((candidate / index_path).read_bytes())
    if index_hash.hexdigest() != manifest["views.jsonl"]:
        raise ValueError("combined index differs from exported clips")
    out = defaultdict(list)
    for take, meta in sorted(data.items()):
        old, d, p = (
            load_arrays(folder / "masks" / (take + ".npz")) for folder in (original, candidate, probes)
        )
        index_counts.update(verify_index(d, meta, rows(candidate / "indexes" / (take + ".jsonl"))))
        out["retention"].append(flat_outcomes(meta, old, d))
        out["routing"].extend(route_rows(meta, old, d))
        out["dynamics"].append(dynamics_row(meta, d, p, cfg.dynamic_limit))
        out["fields"].extend(local_evidence(take, old, d))
        out["arms"].extend(ablations(meta, old, d))
        v, stat = samplers(meta, old, d)
        out["sampling"].extend(stat)
        individual, summary = eval_references(take, refs[take], old, d, v)
        out["intervals"].extend(individual)
        out["references"].extend(summary)
        if meta["family"] == "obstacles":
            out["proxies"].extend(witness_rows(take, p, old, d, v))
        if take.startswith("walk3_"):
            out["prefix"].extend(rows(probes / (take + ".jsonl")))
            out["posture"].extend(posture_rows(take, refs[take], old, d, p))
    total = grouped(out["retention"], [], skip=("take", "family", "actor"))[0]
    table(dest, "overall", [with_rates(total)])
    table(dest, "by_take", map(with_rates, out["retention"]))
    for unit in ("family", "actor"):
        table(
            dest,
            "by_" + unit,
            map(with_rates, grouped(out["retention"], [unit], skip=("take", "actor", "family"))),
        )
    table(dest, "uncertainty", paired_intervals(out["retention"]))
    for name, group in [
        ("dynamics", ()),
        ("sampling", ("version", "mode")),
        ("routing", ("version", "gate")),
        ("arms", ("version", "variant")),
    ]:
        table(dest, name, grouped(out[name], group, skip=("family", "take"), maxima=("longest",)))
        table(
            dest,
            name + "_family",
            grouped(out[name], ("family", *group), skip=("take",), maxima=("longest",)),
        )
    for name in ("sampling", "dynamics"):
        table(dest, name + "_take", out[name])
    for k in ("intervals", "prefix", "posture"):
        table(dest, k, out[k])
    for name, group in [
        ("fields", ("signal",)),
        ("references", ("cohort", "kind")),
        ("proxies", ("kind",)),
    ]:
        table(
            dest,
            name,
            grouped(
                out[name], group, skip=("take",), maxima=("strict_max_overlap", "return_max_overlap")
            ),
        )
    for name in ("references", "proxies"):
        table(dest, name + "_take", out[name])
    if "hold.json" in read(probes / "checksums.json"):
        table(dest, "crate", read(probes / "hold.json"))
    table(dest, "stairs_ik", control_rows())
    table(dest, "controls", control_details())
    receipt = dict(
        environment=environment(),
        archive_sha256=ARCHIVE_SHA256,
        dt=DT,
        counts=total,
        clean_index=index_counts,
        source_replays=read(probes / "summary.json"),
        inputs={
            k: dict(
                manifest=digest(folder / "checksums.json"),
                code=read(folder / "params.json")["environment"]["code"],
            )
            for k, folder in [("global", original), ("local", candidate), ("probes", probes)]
        },
        references={
            p: digest(reference / p) for p in ("anchors.csv", "extension.csv", "corrections.csv")
        },
    )
    write(dest / "receipt.json", receipt)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir()) if p.is_file()})
    print(with_rates(total))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("original", "candidate", "probes", "dest"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--reference", type=Path, default=ROOT)
    compare(**vars(ap.parse_args()))
