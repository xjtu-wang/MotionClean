"""Counterfactual LAFAN1 contact and moment ablation summaries. No training or relabelling."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .core import digest, ranges, read, rows, stable_seed, write
from .inventory import environment, load_arrays
from .lafan import ARCHIVE_SHA256
from .lafan_report import DT, KINDS, ROOT, grouped, parts, read_refs, table
from .lafan_scan import verify
from .lafan_wrench import unpack
from .sample_audit import Dependencies, exposure
from .training import Windows
from .wrench_ablation import BASE, CONTACTS

ID = ("prior", "contact", "cadence", "check")
PRIMARY = ("force", "wrench", "quiet", "moving", "wrench_quiet_cop20", "wrench_cop20")
LOOK = ("force", "wrench", "gap_force", "gap_cop20", "gap_whole", "gap_stable")


def segment_edges(d):
    change = ~np.isclose(d["plane"][1:], d["plane"][:-1], rtol=0, atol=1e-9, equal_nan=True)
    return d["cut_edges"] | np.r_[False, change]


def split(mask, cuts):
    boundaries = np.flatnonzero((mask[:-1] != mask[1:]) | cuts[1:]) + 1
    run = np.r_[0, boundaries, len(mask)]
    use = mask[run[:-1]]
    return run[:-1][use], run[1:][use]


def fragmentation(mask, cuts, dt=DT):
    a, b = split(mask, cuts)
    lens = b - a
    w = Windows.from_seconds(dt)
    required = w.history + w.future + 2 * w.derivative
    short = lens * dt < 1.0 - 1e-9
    return dict(
        clips=len(a),
        single=int((lens == 1).sum()),
        tiny=int((lens < 3).sum()),
        short=int(short.sum()),
        short_frames=int(lens[short].sum()),
        full_second_frames=int(lens[~short].sum()),
        long_frames=int(lens[lens * dt >= 3].sum()),
        strict=int(np.maximum(0, lens - required).sum()),
        return_starts=int(np.maximum(1, lens - 2).sum()),
        empty=int(not len(a)),
    )


def paired_counts(mask, control):
    x, y = mask, control
    return dict(
        kept=int(x.sum()), gain=int((x & ~y).sum()), loss=int((y & ~x).sum()), net=int(x.sum() - y.sum())
    )


def row_stats(key, y, baseline, pair, d, signals, cuts):
    cadence = key[2]
    standard = signals["sampled"] if cadence in ("fixed", "source") else signals["eligible"]
    quiet = signals["quiet"]
    added = y & ~pair
    removed = ~y & pair
    return dict(
        **paired_counts(y, baseline),
        **fragmentation(y, cuts),
        paired_gain=int(added.sum()),
        paired_loss=int(removed.sum()),
        quiet_kept=int((y & quiet).sum()),
        gain_during_gap=int((added & signals["gap"]).sum()),
        gain_no_contact=int((added & signals["no_contact"]).sum()),
        gain_old_flight=int((added & signals["flight"]).sum()),
        loss_old_flight=int((removed & signals["flight"]).sum()),
        gain_off_schedule=int((added & ~standard).sum()),
        gain_high=int((added & d["elevated_plane"]).sum()),
        gain_outside_original_gate=int((added & ~signals["original_force_eligible"]).sum()),
    )


def make_refs(anchors, probe, n):
    names = (
        "initial",
        "extension",
        "mixed",
        "revised",
        "jump",
        "elevated",
        "lift",
        "kneel",
        "low",
        "walk_prefix",
        "three_up",
        "three_down",
        "split_raw",
        "split_smooth",
    )
    out = {k: np.zeros(n, bool) for k in names}
    for r in anchors:
        k = r["kind"]
        if k in KINDS:
            label = r["cohort"]
        elif k == "mixed":
            label = "revised" if r["cohort"] == "revised" else "mixed"
        elif k == "high_interior":
            label = "elevated"
        elif k in ("lift", "kneel"):
            label = k
        elif k == "walk":
            label = "walk_prefix"
        else:
            label = "low"
        sl = slice(r["start"], r["end"])
        out[label][sl] = True
        if k.startswith("jump_"):
            out["jump"][sl] = True
    for k in ("three_up", "three_down", "split_raw", "split_smooth"):
        key = k + ("_35_10" if k.startswith("split_") else "")
        if key in probe:
            out[k] = probe[key]
    return out


def reference_scores(refs, mask, base, cuts, origins):
    """Frame and optional exposure costs. A collared sample remains inside its own clip."""
    clips = list(zip(*split(mask, cuts)))
    current = {
        mode: Dependencies.of(len(mask), clips, Windows.from_seconds(DT), mode) for mode in origins
    }
    for name, r in refs.items():
        if not r.any():
            continue
        slices = list(ranges(r))
        row = dict(
            kind=name,
            frames=int(r.sum()),
            ranges=len(slices),
            kept=int((r & mask).sum()),
            hit_ranges=sum(int(mask[i:j].any()) for i, j in slices),
            gained=int((r & mask & ~base).sum()),
            lost=int((r & ~mask & base).sum()),
        )
        for mode, prev in origins.items():
            changes = exposure(r, prev, current[mode])
            for k in ("new_center", "new_touch", "gained_touch", "lost_touch", "added_centers_touch"):
                row[mode + "_" + k] = changes[k]
        yield row


def evidence_selector(d, signals):
    return d["fusion-no-D"] & ~d["fusion"] & (d["d_status"] == "flight_check") & (d["dynamic"] > 0.14)


def heel_stats(d, probe, signals):
    free = evidence_selector(d, signals)
    possible = free & probe["force_feasible_with_contact"]
    hit = possible & signals["heel_on"].any(1)
    screened = possible & signals["heel_strict"].any(1)
    first = possible & signals["screened_first"].any(1)
    second = possible & signals["screened_second"].any(1)
    all_agree = possible & signals["heel_stable"].any(1)
    delta = abs(signals["offset_first"] - signals["offset_second"])
    both_known = np.isfinite(delta)
    same_foot = signals["heel_strict"] & both_known & possible[:, None]
    return dict(
        free=int(free.sum()),
        possible=int(possible.sum()),
        calibrated=int((possible & signals["coverage"]).sum()),
        nominal=int(hit.sum()),
        first=int((possible & signals["nominal_first"].any(1)).sum()),
        second=int((possible & signals["nominal_second"].any(1)).sum()),
        same_foot_nine=int((possible & signals["heel_agree"].any(1)).sum()),
        toe_anchor=int((possible & signals["heel_anchor"].any(1)).sum()),
        toe_past=int((possible & signals["heel_past"].any(1)).sum()),
        screened=int(screened.sum()),
        first_screened=int(first.sum()),
        second_screened=int(second.sum()),
        differing=int((first ^ second).sum()),
        stable_foot=int(all_agree.sum()),
        gap=int((screened & signals["gap"]).sum()),
        gap_diff=int(((first ^ second) & signals["gap"]).sum()),
        gap_stable=int((all_agree & signals["gap"]).sum()),
        missing_calibration=int((screened & ~(same_foot.any(1))).sum()),
        **{
            "tol" + str(mm): int(
                (
                    possible & (signals["heel_on"] & (abs(signals["heel_offset"]) <= mm / 1000)).any(1)
                ).sum()
            )
            for mm in (20, 10, 5, 3)
        },
    ), delta[same_foot]


def gate_pairs(t):
    """Account for moment suppression on matched opportunities and for rescheduling separately."""
    for cadence in ("source", "dense"):
        frozen = "fixed" if cadence == "source" else "fixed_dense"
        for name, contact, mode, check, other, prev, before in [
            ("rebuild", "heel", cadence, "force", "toe", cadence, "force"),
            ("D_only", "heel", frozen, "force", "toe", cadence, "force"),
            ("contacts_and_schedule", "heel", cadence, "force", "heel", frozen, "force"),
            ("toe_moment", "toe", cadence, "wrench", "toe", cadence, "force"),
            ("heel_moment", "heel", cadence, "wrench", "heel", cadence, "force"),
            ("heel_given_moment", "heel", cadence, "wrench", "toe", cadence, "wrench"),
            ("area", "patch", cadence, "wrench", "heel", cadence, "wrench"),
            ("pressure_at_rest", "heel", cadence, "wrench_quiet_cop20", "heel", cadence, "wrench"),
            ("screen", "screened", cadence, "force", "heel", cadence, "force"),
            ("quiet", "heel", cadence, "quiet", "heel", cadence, "force"),
            ("moving", "heel", cadence, "moving", "heel", cadence, "force"),
        ]:
            x = t.masks["reference", contact, mode, check]
            y = t.masks["reference", other, prev, before]
            base = t.masks["reference", "toe", cadence, "force"]
            yield dict(
                cadence=cadence,
                comparison=name,
                before=int(y.sum()),
                **paired_counts(x, y),
                lost_from_baseline=int((base & ~x & y).sum()),
                lost_from_gain=int((~base & ~x & y).sum()),
                retained_gain=int((~base & x & y).sum()),
            )


def is_primary(key):
    prior, contact, cadence, check = key
    return (
        prior == "reference"
        and contact in CONTACTS
        and (
            (cadence in ("source", "dense") and (check in PRIMARY or check.startswith("gap")))
            or (cadence in ("fixed", "fixed_dense") and check in ("force", "wrench"))
        )
    )


def take_view(key):
    p, c, m, k = key
    return p == "reference" and c in CONTACTS and m in ("source", "dense") and k in LOOK


def uncertainty(takes):
    """All comparisons pair the same original source records. Resample actors or whole takes."""
    for scope in ("all", "walk", "run", "obstacles"):
        x = [r for r in takes if scope == "all" or r["family"] == scope]
        ref = {r["take"]: r for r in x if tuple(r[k] for k in ID) == BASE}
        for unit in ("take", "actor"):
            keys = sorted({r[unit] for r in ref.values()})
            rng = np.random.default_rng(stable_seed(scope + unit, 20261219))
            ids = rng.integers(len(keys), size=(4000, len(keys)))
            for contact, check in [
                ("toe", "wrench"),
                ("heel", "force"),
                ("heel", "wrench"),
                ("screened", "force"),
                ("screened", "gap_force"),
                ("screened", "gap_whole"),
                ("screened", "gap_stable"),
                ("patch", "wrench"),
            ]:
                arms = [
                    r
                    for r in x
                    if r["cadence"] == "source" and r["contact"] == contact and r["check"] == check
                ]
                if len(arms) != len(ref):
                    raise ValueError("missing paired take")
                z = np.zeros((len(keys), 4))
                for r in arms:
                    base = ref[r["take"]]
                    z[keys.index(r[unit])] += [
                        r["frames"],
                        r["net"],
                        r["clips"] - base["clips"],
                        base["clips"],
                    ]
                b = z[ids].sum(1)
                total = z.sum(0)
                pct = 100 * b[:, 1] / b[:, 0]
                clips = 100 * np.divide(b[:, 2], b[:, 3], out=np.full(len(b), np.nan), where=b[:, 3] > 0)
                yield dict(
                    scope=scope,
                    unit=unit,
                    n=len(keys),
                    contact=contact,
                    check=check,
                    resamples=len(b),
                    pp=round(100 * total[1] / total[0], 5),
                    p025=round(np.percentile(pct, 2.5), 5),
                    p975=round(np.percentile(pct, 97.5), 5),
                    change_clips_pct=round(100 * total[2] / total[3], 5),
                    clips_p025=round(np.nanpercentile(clips, 2.5), 5),
                    clips_p975=round(np.nanpercentile(clips, 97.5), 5),
                )


def calibration_summary(items):
    for scope in ("all", "walk", "run", "obstacles"):
        z = np.concatenate([v for k, v in items if k == scope or scope == "all"])
        if len(z):
            yield dict(
                scope=scope,
                side_frames=len(z),
                p50_mm=round(1000 * np.median(z), 5),
                p95_mm=round(1000 * np.percentile(z, 95), 5),
                max_mm=round(1000 * np.max(z), 5),
            )


def summary_quantiles(items):
    for key, values in sorted(items.items()):
        x = np.concatenate(values)
        x = x[np.isfinite(x)]
        if len(x):
            q = np.percentile(x, [25, 50, 75, 95, 99])
            yield dict(
                metric=key,
                frames=len(x),
                **{k: round(v, 7) for k, v in zip(("p25", "p50", "p75", "p95", "p99"), q)},
            )


def collect_quantiles(store, h):
    for key in ("orbit_rate", "spin_rate"):
        store[key].append(h[key][h["angular"]])
    for label in CONTACTS:
        for phase, mask in (("quiet", h["quiet"]), ("moving", h["angular"] & ~h["quiet"])):
            store[label + "_cop_mm_" + phase].append(1e3 * h[label + "_cop_m"][mask])


def check_sources(local, probes, exp):
    for root in (local, probes, exp):
        verify(root)
    params = read(exp / "params.json")
    if (
        params["candidate"] != digest(local / "checksums.json")
        or params["probes"] != digest(probes / "checksums.json")
        or params["archive_sha256"] != ARCHIVE_SHA256
    ):
        raise ValueError("unpaired reports")
    meta = {m["take"]: m for m in rows(local / "takes.jsonl")}
    keys = list(rows(exp / "takes.jsonl"))
    checks = read(exp / "checksums.json")
    if len(meta) != 77 or len(keys) != 77 or set(meta) != {r["take"] for r in keys}:
        raise ValueError("require all 77 takes")
    for r in keys:
        k = r["take"]
        if (
            any(meta[k][x] != r[x] for x in ("family", "actor", "sha256", "frames"))
            or ("masks/" + k + ".npz") not in checks
            or ("diagnostics/" + k + ".jsonl") not in checks
        ):
            raise ValueError("unpaired take")
    return meta


def summarize(local, probes, exp, dest, reference=ROOT):
    meta = check_sources(local, probes, exp)
    anchors = read_refs(reference, meta)
    dest.mkdir(parents=True, exist_ok=False)
    out = defaultdict(list)
    quantiles = defaultdict(list)
    delta = []
    keys = None
    for n, (name, r) in enumerate(sorted(meta.items()), 1):
        d = load_arrays(local / "masks" / (name + ".npz"))
        p = load_arrays(probes / "masks" / (name + ".npz"))
        trial = unpack(exp / "masks" / (name + ".npz"))
        y = trial.masks
        if keys is not None and keys != list(y):
            raise ValueError("trial matrix incomplete")
        keys = list(y)
        np.testing.assert_array_equal(y[BASE], d["fusion"])
        np.testing.assert_array_equal(y["reference", "toe", "dense", "force"], p["dense_keep"])
        identity = dict(take=name, actor=r["actor"], family=r["family"])
        cuts = segment_edges(d)
        base = y[BASE]
        clips = parts(d, "fusion")
        if clips != list(zip(*split(base, cuts))):
            raise ValueError("unsafe segmentation")
        origins = {
            k: Dependencies.of(len(base), clips, Windows.from_seconds(DT), k)
            for k in ("strict", "return")
        }
        refs = make_refs(anchors[name], p, len(base))
        has_refs = any(mask.any() for mask in refs.values())
        a, change = heel_stats(d, p, trial.signals)
        delta.append((r["family"], change))
        out["calibration"].append(dict(**identity, **a))
        collect_quantiles(quantiles, trial.signals)
        for point in rows(exp / "diagnostics" / (name + ".jsonl")):
            if (
                point["solved"] != point["angular"] + point["angular_missing"]
                or point["quiet"] + point["moving"] != point["angular"]
            ):
                raise ValueError("angular denominator")
            out["physics"].append(dict(**identity, **point))
        for point in gate_pairs(trial):
            out["gates"].append(dict(**identity, **point))
        for key, v in y.items():
            arm = dict(zip(ID, key))
            pair = y[
                "reference", "toe", "dense" if key[2] in ("dense", "fixed_dense") else "source", "force"
            ]
            stats = row_stats(key, v, base, pair, d, trial.signals, cuts)
            row = dict(**identity, **arm, frames=len(base), **stats)
            out["stats"].append(row)
            if is_primary(key):
                out["family"].append(row)
            if take_view(key):
                out["takes"].append(row)
            if has_refs and is_primary(key):
                for point in reference_scores(refs, v, base, cuts, origins):
                    out["risk"].append(dict(**arm, **point))
                    if (
                        key[2] == "source"
                        and key[3] in LOOK
                        and (point["gained"] or point["strict_gained_touch"])
                    ):
                        out["changes"].append(dict(**identity, **arm, **point))
        if n % 10 == 0:
            print(n, name, flush=True)
    skip = ("actor", "take", "family")
    for table_name, group in (
        ("stats", ID),
        ("physics", ID[:3]),
        ("gates", ("cadence", "comparison")),
        ("calibration", ()),
    ):
        g = grouped(out[table_name], group, skip=skip)
        table(dest, table_name, g)
    table(dest, "by_family", grouped(out["family"], ("family", *ID), skip=skip))
    table(dest, "by_take", out["takes"])
    table(dest, "calibration_family", grouped(out["calibration"], ("family",), skip=skip))
    table(dest, "calibration_take", out["calibration"])
    table(dest, "calibration_delta", calibration_summary(delta))
    table(dest, "gates_family", grouped(out["gates"], ("family", "cadence", "comparison"), skip=skip))
    table(dest, "uncertainty", uncertainty(out["takes"]))
    table(dest, "quantiles", summary_quantiles(quantiles))
    table(dest, "risk", grouped(out["risk"], (*ID, "kind")))
    if out["changes"]:
        table(dest, "added_exposure", out["changes"])
    receipt = dict(
        environment=environment(),
        source=read(exp / "summary.json"),
        inputs={
            k: dict(
                manifest=digest(v / "checksums.json"),
                code=read(v / "params.json")["environment"]["code"],
            )
            for k, v in (("experiment", exp), ("candidate", local), ("probes", probes))
        },
        archive_sha256=ARCHIVE_SHA256,
        references={
            k: digest(reference / k) for k in ("anchors.csv", "corrections.csv", "extension.csv")
        },
    )
    write(dest / "receipt.json", receipt)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir()) if p.is_file()})
    print(len(keys), "arms", len(meta), "takes", sum(r["frames"] for r in meta.values()), "frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("local", "probes", "exp", "dest"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT)
    summarize(**vars(parser.parse_args()))
