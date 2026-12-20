"""Replay and verify the numeric records and publish a training-utility audit.

Usage: python -m scripts.build_tolerance_report [--check]
All intervals are offline comparisons on original native frames, never a
training index. Inputs are authenticated separately from derived tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from motionclean.core import ranges
from motionclean.gait_tolerance import ANCHOR, grid
from motionclean.run_gait_report import long_mask
from motionclean.tolerance_segments import (
    BUDGETS,
    PARENTS,
    cuts,
    mask,
    requests,
    strict_mask,
    tests,
    witnesses,
)
from motionclean.tolerance_study import EVENT, STATS, stat
from scripts.run_tolerance_tracker import SOURCE
from scripts.tolerance_inputs import COUNTS, DEST, bits, load, require, strict_rows


def emit(records):
    buf = io.StringIO()
    writer = None
    for row in records:
        if writer is None:
            writer = csv.DictWriter(buf, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        require(set(writer.fieldnames) == set(row), "inconsistent columns")
        writer.writerow(row)
    require(writer is not None, "empty table")
    return buf.getvalue().encode("utf8")


def summary(ar):
    return dict(zip(STATS, map(int, ar), strict=True))


def counts(rows):
    return summary(np.sum(list(rows), axis=0))


def verify_grid(raw):
    names = [b.name for b in grid()]
    for layer in ("none", "guard", "practical"):
        for r in raw:
            group = r["sweep"][layer]
            require(set(group) == set(names), "incomplete threshold grid")
            matrix = np.array([group[k] for k in names]).reshape(6, 5, 6, 3, -1)
            for j in (0, 1, 2):
                for column, direction in (
                    ("kept", 1),
                    ("long_frames", 1),
                    ("sustained", 1),
                    ("clips", -1),
                ):
                    diff = np.diff(matrix[..., STATS.index(column)], axis=j)
                    require(np.all(direction * diff >= 0), "non-monotone gain")
            for idx in ("kept", "long_frames", "sustained"):
                ar = matrix[..., STATS.index(idx)]
                require(
                    (ar[..., 1] <= ar[..., 2]).all() and (ar[..., 2] <= ar[..., 0]).all(),
                    "exposure order",
                )
            require(group["p5_h10_f0.85_t50"] == r["stats"][layer], "named parent changed")
        for b in grid():
            yield dict(
                layer=layer,
                position_mm=b.position,
                foot_mm=b.foot,
                peak=b.peak,
                duration_ms=b.duration,
                **counts(r["sweep"][layer][b.name] for r in raw),
            )


def review_groups(run, masks, whole):
    """Count each changed long interval once, keeping interacting gaps together."""
    rows = []
    for r in run:
        name, dt = r["take"], r["dt"]
        edge, fast = cuts(r), mask(r, "fast")
        base = masks[name]["pressure0"]
        expanded = masks[name]["practical_solved5"]
        require(not (base & ~expanded).any(), "non-nested review methods")
        longer = long_mask(expanded, edge, dt) & ~long_mask(base, edge, dt)
        faster = long_mask(expanded & fast, edge, dt) & ~long_mask(base & fast, edge, dt)
        # A new sustained run can include frames that already belonged to a long
        # clip but missed the separate speed criterion because of a nearby gap.
        restored = base.copy()
        for a, b in ranges(expanded, cut_edges=edge):
            if not longer[a:b].any():
                continue
            gaps = [(a + i, a + j) for i, j in ranges(~base[a:b])]
            require(gaps and a < gaps[0][0] and gaps[-1][1] < b, "missing original flank")
            restored[a:b] = True
            extra = sum(j - i for i, j in gaps)
            gain = int(longer[a:b].sum())
            rows.append(
                dict(
                    take=name,
                    start=a,
                    end=b,
                    gaps=len(gaps),
                    intervals=" ".join(f"[{i},{j})" for i, j in gaps),
                    added=extra,
                    carried=gain - extra,
                    gain_long=gain,
                    gain_sustained=int(faster[a:b].sum()),
                    merged_upper_mm=whole[name, a, b],
                    authority="review_only",
                )
            )
        for domain in (np.ones_like(fast), fast):
            np.testing.assert_array_equal(
                long_mask(restored & domain, edge, dt), long_mask(expanded & domain, edge, dt)
            )
    rows.sort(key=lambda x: (-x["gain_sustained"], -x["gain_long"], x["take"], x["start"]))
    return [dict(group=i, **row) for i, row in enumerate(rows, 1)]


def series(raw, strict, lp, merged, replay):
    local = witnesses(lp, "gap")
    whole = witnesses(merged, "merged")
    expected = requests(raw, lp)
    need = {(take, i, j) for take, r in expected.items() for i, j in r["intervals"]}
    require(set(whole) == need, "incorrect segment schedule")
    actual = {r["take"]: r for r in replay if r["panel"] == "raw"}
    require(set(actual) == {r["take"] for r in raw}, "incomplete fresh replay")
    obs = [r for r in raw if r["family"] != "run"]
    run = [r for r in raw if r["family"] == "run"]
    require(len(obs) == 17 and {r["take"]: r["sha256"] for r in run} == SOURCE, "recording identity")
    require(sum(r["n"] for r in run) == 28960, "mismatched record length")
    masks = {}
    by_take = []
    per_arm = defaultdict(list)
    gap_arms = defaultdict(set)
    spans = []
    study = []
    for r in run:
        name, dt = r["take"], r["dt"]
        edge, old, fast, contact = cuts(r), mask(r, ANCHOR), mask(r, "fast"), mask(r, "contact")
        old_long = long_mask(old, edge, dt)
        full = actual[name]
        require(full["sha256"] == r["sha256"], "different replay")
        np.testing.assert_array_equal(bits(full["cuts"], r["n"]), edge)
        active = {k: mask(r, k) for k in r["stats"]}
        active["cycle_all"] = strict_mask(r, strict)
        for parent in PARENTS:
            for budget in BUDGETS:
                for mode in ["padded", "merged"]:
                    y = tests(r, parent, budget, local, whole if mode == "merged" else None)
                    study.append(
                        dict(
                            take=name,
                            parent=parent,
                            mm=budget,
                            mode=mode,
                            **summary(stat(y, edge, dt, fast, old, closed=True)),
                        )
                    )
                    if mode == "merged" and budget == 5:
                        active[parent + "_solved5"] = y
        for k, code in full["masks"].items():
            if k in active:
                np.testing.assert_array_equal(active[k], bits(code, r["n"]))
            else:
                active[k] = bits(code, r["n"])
        masks[name] = active
        reference = active["ceiling"]
        shift = np.full(len(old), np.nan)
        for k in ("original", "ceiling"):
            for i, j, dz in r["spans"][k]:
                shift[i:j] = dz
        for k, y in active.items():
            is_new = k not in ("original", "cycle_all")
            line = stat(y, edge, dt, fast, old, closed=is_new)
            if k in r["stats"]:
                require(r["stats"][k] == line, f"replay mismatch {k}")
            if is_new:
                require(not (y & ~reference).any(), "protected gate violated")
                for i, j in ranges(y & ~old, cut_edges=edge):
                    require(
                        (name, i, j) in local and old[i - 1] and old[j] and not edge[i] and not edge[j],
                        "partial gap or edge crossed",
                    )
                    gap_arms[name, i, j].add(k)
            for i, j in ranges(y, cut_edges=edge):
                require(np.isfinite(shift[i:j]).all() and np.ptp(shift[i:j]) <= 1e-9, "multi-plane clip")
                if k != "original":
                    require(contact[i:j].any(), "unanchored segment")
            if k in {
                "cycle_all",
                ANCHOR,
                "practical",
                "practical_solved5",
                "pressure0",
                "practical_wide_solved5",
            }:
                for i, j in ranges(y, cut_edges=edge):
                    additions = int((~old[i:j]).sum())
                    bound = whole.get((name, i, j)) if k.endswith("_solved5") and additions else None
                    if k.endswith("_solved5") and additions:
                        require(bound is not None and bound <= 5, "missing solution")
                    spans.append(
                        dict(
                            take=name,
                            variant=k,
                            start=i,
                            end=j,
                            frames=j - i,
                            dz_m=round(shift[i], 10),
                            plus=additions,
                            two_sec=int((j - i) * dt >= 2 - 1e-9),
                            old_long=int(old_long[i:j].sum()),
                            fast=int(fast[i:j].sum()),
                            merged_upper_mm=bound,
                            authority="review_only",
                        )
                    )
            row = summary(line)
            per_arm[k].append(line)
            by_take.append(dict(take=name, variant=k, frames=r["n"], **row))
    joined = []
    for r in lp:
        if r["panel"] != "gap" or r["model"] != "material":
            continue
        t, a, b = r["take"], r["lo"], r["hi"]
        keys = gap_arms[t, a, b]
        require("ceiling" in keys, "incomplete gap calendar")
        joined.append(
            dict(
                take=t,
                start=a,
                end=b,
                frames=b - a,
                pad_start=r["start"],
                pad_end=r["end"],
                lower_mm=r["mix_mm"],
                ref_mm=r["ref_mm"],
                upper_mm=r["upper_mm"],
                **{
                    k: int(k in keys)
                    for k in (
                        "guard",
                        "practical",
                        "practical_solved5",
                        "pressure0",
                        "pressure3",
                        "practical_relaxed",
                        "practical_wide",
                        "practical_wide_solved5",
                    )
                },
            )
        )
    require(len(joined) == len(gap_arms) == 924, "wrong number of candidates")
    total = [dict(variant=k, frames=sum(r["n"] for r in run), **counts(v)) for k, v in per_arm.items()]
    tables = {
        "summary": total,
        "by_take": by_take,
        "fragments": spans,
        "joins": joined,
        "review_groups": review_groups(run, masks, whole),
        "sweep": list(verify_grid(run)),
        "solutions": study,
    }
    return masks, tables


def scores(records, keys):
    counts = defaultdict(Counter)
    for label, n, metrics in records:
        for k in keys:
            r = metrics[k]
            w = dict(zip(EVENT, r, strict=True))
            for prefix in ("", "long_"):
                require(0 <= w[prefix + "whole"] <= w[prefix + "hit"] <= 1, "invalid observation")
            require(
                w["whole"] == (w["retained"] == n)
                and w["hit"] == (w["retained"] > 0)
                and w["long_whole"] == (w["long_kept"] == n)
                and w["long_hit"] == (w["long_kept"] > 0)
                and 0 <= w["long_kept"] <= w["retained"] <= n,
                "mismatched target",
            )
            require(
                w["gain"] - w["loss"] == w["retained"] - metrics[ANCHOR][2]
                and w["gain_long"] - w["loss_long"] == w["long_kept"] - metrics[ANCHOR][5]
                and w["gain_long"] == w["new_long_from_added"] + w["new_long_from_existing"],
                "gain mismatch",
            )
            counts[label, k].update(dict(cases=1, frames=n, **w))
    for (group, k), w in sorted(counts.items()):
        yield dict(group=group, variant=k, **w)


def changes(panel, kind, value):
    return (
        (panel == "support" and kind != "arc")
        or (panel == "scale" and value != 1)
        or (panel == "skim" and (kind != "plain" or value != 1))
        or (panel == "flight" and kind not in ("gravity", "hover", "stall"))
        or panel in ("vary", "rotate")
    )


def challenges(bank):
    groups = []
    for r in bank["raw"]:
        for key, n in r["den"].items():
            groups.append((r["family"] + "/" + key, n, r["risk"][key]))
    for r in bank["ik"]:
        p, k = r["panel"], r["kind"]
        labels = ["ik/" + p + "/" + k]
        if changes(p, k, r["value"]):
            labels.append("ik/load")
        if k in ("box", "stair", "curb"):
            labels.append("ik/cross")
        if k in ("hover", "stall"):
            labels.append("ik/hover")
        for label in labels:
            for field, height in (
                ("score", "frames"),
                ("clear3", "above3"),
                ("bad", "wrong"),
                ("land", "stance"),
            ):
                if field in r:
                    groups.append(
                        (label + ("/" + field if field != "score" else ""), r[height], r[field])
                    )

    def key(r):
        return r["take"], r["start"], r["end"], r["mode"]

    jobs = {key(x) for x in bank["single"]}
    require(len(jobs) == 4200 and jobs == {key(x) for x in bank["batch"]}, "different paired locations")
    for panel in ("batch", "single"):
        for r in bank[panel]:
            mode = r["mode"]
            labels = [panel + "/" + mode]
            if mode.startswith("shift"):
                labels.append(panel + "/level")
            for label in labels:
                for field, height in (("score", "frames"), ("bad", "wrong"), ("land", "stance")):
                    if field in r:
                        groups.append(
                            (label + ("/" + field if field != "score" else ""), r[height], r[field])
                        )
    result = list(
        scores(
            groups,
            (
                "original",
                ANCHOR,
                "ceiling",
                "none",
                "guard",
                "practical",
                "practical_relaxed",
                "practical_wide",
            ),
        )
    )
    return result


def new_controls(bank):
    """Independent replay, including a clock with prescribed exact contact times."""
    groups = []
    pulses = []
    motion = []
    rows = [r for r in bank["verify"] if r["panel"] != "raw"]
    for index, (base, test) in enumerate(zip(bank["controls"], rows, strict=True)):
        for k in ("panel", "kind", "n", "hz", "frames"):
            require(base[k] == test[k], "control order")
        require(test["index"] == index, "unexpected index")
        for k in (ANCHOR, "guard", "practical"):
            for field in ("stats", "score"):
                require(base[field][k] == test[field][k], "control mismatch")
        panel, kind = base["panel"], base["kind"]
        agg = {**base["score"], **test["score"]}
        stats = {**base["stats"], **test["stats"]}
        aliases = [panel, panel + "/" + kind]
        if panel in ("pitch", "hold", "drift"):
            aliases.append(f"{panel}/{kind}/{base['mm']}")
            if base["mm"] > 3:
                aliases.append(panel + "/>3")
            if panel == "hold" and base["mm"] == 5:
                aliases.append("hold/5")
        if panel == "forces":
            n = base["frames"]
            if kind != "zero":
                aliases.append("load")
                if base["com_mm"] > 10:
                    aliases.append("load/>10")
            require(0 <= test["ideal_lower_mm"] <= test["ideal_upper_mm"] + 1e-5, "invalid force bounds")
            original = bits(test["admit"][ANCHOR], n)
            z = np.asarray(base["min_mm"])
            force = np.asarray(base["peak"])
            require(z.shape == force.shape == (n,) and np.min(z) > -1e-6, "bad injected load geometry")
            for k, values in agg.items():
                for code in ("admit", "long"):
                    if k in base[code] and k in test[code]:
                        require(base[code][k] == test[code][k], "independent replay changed")
                pair = base if k in base["admit"] else test
                y = bits(pair["admit"][k], n)
                lo = bits(pair["long"][k], n)
                require(
                    not (lo & ~y).any() and y.sum() == values[2] and lo.sum() == values[5], "target mask"
                )
                add = y & ~original
                require(add.sum() == values[6], "target gain")
                if k in (
                    ANCHOR,
                    "guard",
                    "none",
                    "practical",
                    "practical_solved5",
                    "practical_wide",
                    "pressure0",
                    "pressure3",
                ):
                    pulses.append(
                        dict(
                            kind=kind,
                            group=base["group"],
                            variant=k,
                            hz=base["hz"],
                            phase=round(base["phase"], 7),
                            frames=n,
                            gap_mm=base["mm"],
                            com_mm=round(base["com_mm"], 6),
                            lower_mm=round(test["ideal_lower_mm"], 6),
                            upper_mm=round(test["ideal_upper_mm"], 6),
                            retained=int(y.sum()),
                            long_frames=int(lo.sum()),
                            whole=int(y.all()),
                            new_whole=int(y.all() and not original.all()),
                            extra=int(add.sum()),
                            extra_above3=int((add & (z > 3 + 1e-8)).sum()),
                            extra_above10=int((add & (z > 10 + 1e-8)).sum()),
                            extra_large=int((add & (force >= 1 - 1e-9)).sum()),
                        )
                    )
        for name in aliases:
            groups.append((name, base["frames"], agg))
            for k in ("double", "both"):
                if k in agg:
                    groups.append((name + "/relative", base["frames"], {ANCHOR: agg[ANCHOR], k: agg[k]}))
        if panel in ("scene", "drift"):
            for k in (ANCHOR, "practical", "practical_solved5", "steady", "double", "both"):
                if k in stats:
                    motion.append(
                        dict(
                            panel=panel,
                            kind=kind,
                            hz=base["hz"],
                            mm=base.get("mm", ""),
                            variant=k,
                            n=base["n"],
                            target=base["frames"],
                            kept_target=agg[k][2],
                            **summary(stats[k]),
                        )
                    )
    basic = (
        "original",
        ANCHOR,
        "none",
        "guard",
        "practical",
        "practical_relaxed",
        "practical_wide",
        "practical_solved5",
        "pressure0",
        "pressure3",
        "steady",
    )
    overall = list(scores([x for x in groups if not x[0].endswith("/relative")], basic))
    for k in ("double", "both"):
        overall.extend(scores([x for x in groups if x[0].endswith("/relative") and k in x[2]], (k,)))
    return dict(controls=overall, force_trials=pulses, precision=motion)


def damage(bank):
    originals = {r["take"]: r for r in bank["inject"] if r["key"] == "clean"}
    rows = []
    for r in bank["inject"]:
        t, n, dt = r["take"], r["n"], r["dt"]
        ref = originals[t]
        sites = np.array(r["sites"])
        deleted = r["key"] == "missing"
        before = np.asarray(ref["sites"])
        np.testing.assert_array_equal(before, sites + deleted * np.arange(len(sites)))
        index = np.ones(ref["n"], bool)
        if deleted:
            index[before] = False
        edge, bad, fast = (bits(r["flags"][k], n) for k in ("cuts", "bad", "fast"))
        old_bad = bits(ref["flags"]["bad"], ref["n"])[index]
        require(n == index.sum() and len(sites) == 12, "perturbation schedule")
        for k, encoded in r["masks"].items():
            y = bits(encoded, n)
            np.testing.assert_array_equal(
                stat(y, edge, dt, fast, bits(r["masks"][ANCHOR], n), closed=True), r["stats"][k]
            )
            a = bits(ref["masks"][k], ref["n"])
            b = long_mask(a, bits(ref["flags"]["cuts"], ref["n"]), dt)[index]
            z = long_mask(y, edge, dt)
            paired = y[sites] & (~edge[sites] & y[sites - 1] if deleted else True)
            rows.append(
                dict(
                    take=t,
                    mode=r["key"],
                    variant=k,
                    frames=n,
                    targets=len(sites),
                    selected=int(paired.sum()),
                    target_long=int((paired & z[sites]).sum()),
                    new_quality=int((bad & ~old_bad).sum()),
                    delta_in=int((y & ~a[index]).sum()),
                    delta_out=int((~y & a[index]).sum()),
                    long_in=int((z & ~b).sum()),
                    long_out=int((~z & b).sum()),
                    **summary(r["stats"][k]),
                )
            )
    return rows


def aggregate(source):
    """Reconstruct from observation files only. Simulator reads follow the motion decisions."""
    from scripts.document_report import assemble
    from scripts.tolerance_inputs import DOCUMENT
    from scripts.tolerance_tracking import compare_sources

    def observe(k, n):
        readings = load(source, k)
        require(len(readings) == n, f"incorrect sample count for {k}")
        return readings

    bank = {k: observe(k, v) for k, v in COUNTS.items()}
    raw = bank["raw"]
    masks, tables = series(raw, strict_rows(), bank["lp"], bank["merged"], bank["verify"])
    run = {r["take"]: (masks[r["take"]], cuts(r)) for r in raw if r["family"] == "run"}
    readings = {key: observe("doc-" + key, n) for key, n in DOCUMENT.items()}
    tracks, doc = assemble(readings, bank, run)
    tables.update(doc)
    tables.update(challenges=challenges(bank), damage=damage(bank), **new_controls(bank))
    tables.update(compare_sources(bank, tracks, source))
    return tables, tracks, readings["raw"], run


def files(source):
    from scripts.build_tolerance_review import render

    tables, tracks, readings, run = aggregate(source)
    artifacts = {f"{name}.csv": emit(rows) for name, rows in tables.items()}
    artifacts["index.html"] = render(tables, tracks, readings, run)
    return artifacts


def publish(source, artifacts, check):
    # All inputs are local, names relative to a dedicated experiment folder.
    import os
    import tempfile

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    hashes = {
        p.relative_to(source).as_posix(): digest(p.read_bytes())
        for p in sorted((source / "measures").glob("*.jsonl.xz"))
    }
    require(
        hashes and all(re.fullmatch(r"[a-z0-9_]+\.(?:csv|html)", name) for name in artifacts),
        "unexpected input or product name",
    )
    hashes.update({name: digest(buf) for name, buf in artifacts.items()})
    manifest = "".join(f"{hashes[k]}  {k}\n" for k in sorted(hashes)).encode()
    items = {**artifacts, "SHA256SUMS": manifest}
    stale = set(p.name for p in source.glob("*.csv")) - artifacts.keys()
    require(not stale, f"stale unreferenced tables {sorted(stale)}")
    if check:
        changed = [
            k
            for k, data in items.items()
            if not (source / k).is_file() or (source / k).read_bytes() != data
        ]
        require(not changed, f"inconsistent evidence: {', '.join(changed)}")
    else:
        for name, data in items.items():
            target = source / name
            if target.is_file() and target.read_bytes() == data:
                continue
            with tempfile.NamedTemporaryFile(dir=source, delete=False) as tmp:
                tmp.write(data)
            os.chmod(tmp.name, 0o644)
            os.replace(tmp.name, target)
    print(f"{len(hashes)} files checked, {len(artifacts) - 1} tables plus offline comparison")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true", help="Verify all local reports without writing")
    p.add_argument("--folder", type=Path, default=DEST)
    args = p.parse_args()
    publish(args.folder, files(args.folder), args.check)


if __name__ == "__main__":
    main()
