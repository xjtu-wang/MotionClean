"""Pair the frozen whole-gap experiment by take. All labels are post hoc.

Clean coverage, optional training reads and physical uncertainty are separate
outputs. No review flag computed here is passed into a production classifier.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d

from .core import digest, ranges, read, rows, stable_seed, write
from .heel_bridge import CONFIG, MAIN, PLAN, propose
from .inventory import environment, load_arrays
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import DT, KINDS, ROOT, grouped, read_refs, table
from .lafan_scan import verify
from .lafan_wrench import unpack
from .sample_audit import Dependencies, exposure
from .scene_scan import SceneConfig
from .shallow_audit import displacement_witnesses
from .training import Windows
from .wrench_report import make_refs, segment_edges, split

HIGHLIGHTS = (*MAIN, "limit4", "limit1", "upper5", "consensus", "moment")
METRICS = ("kept", "clips", "short", "at_least_60", "two_seconds")


def summarize(y, cuts, dt=DT):
    """Publish both nominal frame conventions and elapsed-time thresholds."""
    a, b = split(y, cuts)
    lengths = b - a
    short = lengths * dt < 1 - 1e-9
    two = lengths * dt >= 2 - 1e-9

    def count(k):
        return int(lengths[lengths >= k].sum())

    return dict(
        takes=1,
        frames=len(y),
        kept=int(y.sum()),
        clips=len(lengths),
        empty=int(not len(lengths)),
        single=int((lengths == 1).sum()),
        tiny=int((lengths <= 3).sum()),
        short=int(short.sum()),
        short_frames=int(lengths[short].sum()),
        under_30=int((lengths < 30).sum()),
        at_least_30=count(30),
        at_least_60=count(60),
        at_least_90=count(90),
        at_least_150=count(150),
        two_second_clips=int(two.sum()),
        two_seconds=int(lengths[two].sum()),
    )


def paired(y, x, edges):
    d = summarize(y, edges)
    for k in ("toe", "screened", "heel"):
        d["gain_" + k] = int((y & ~x[k]).sum())
        d["loss_" + k] = int((~y & x[k]).sum())
    return d


def transitions(before, after, edges, dt=DT):
    """Count source frames once, even when many joins share an original clip."""
    a, b = split(before, edges)
    i, j = split(after, edges)
    parent, child = np.zeros((2, len(before)), bool)
    for left, right in zip(a, b):
        if (right - left) * dt >= 2 - 1e-9:
            parent[left:right] = True
    for left, right in zip(i, j):
        if (right - left) * dt >= 2 - 1e-9:
            child[left:right] = True
    return dict(
        old_short_now_two=int((child & before & ~parent).sum()),
        new_now_two=int((child & ~before).sum()),
        lost_from_two=int((parent & ~child).sum()),
        old_clips_now_two=sum(
            int(not parent[start] and child[start:stop].all()) for start, stop in zip(a, b)
        ),
    )


def restrict(y, strict, cuts, witness):
    """Additional sensitivity: apply a further condition to an ENTIRE proposed gap."""
    if (strict & ~y).any():
        raise ValueError("not an additive experiment")
    out = strict.copy()
    for a, b in ranges(y & ~strict, cut_edges=cuts):
        if witness[a:b].all():
            out[a:b] = True
    return out


def additions(x, t):
    """Keep every strict frame, even when a secondary sensitivity disagrees."""
    c = x["bridge"]
    s = x["screened"]
    ang = t.signals["angular"]
    moment = t.masks["reference", "heel", "dense", "wrench"] & ang
    methods = {k: x[k] for k in PLAN["variants"]}
    for name, w in [
        ("consensus", x["bridge_first"] & x["bridge_second"]),
        ("moment", moment),
        ("pressure", ang & t.masks["reference", "heel", "dense", "wrench_cop20"]),
    ]:
        methods[name] = restrict(c, s, x["cuts"], w)
    for part in ("first", "second"):
        for k in ("screened", "heel", "bridge"):
            methods[k + "_" + part] = x[k + "_" + part]
    return methods


def risk_flags(m, ref, pr, d, x):
    flags = make_refs(ref, pr, len(m.frames))
    for k in KINDS:
        flags[k] = np.zeros(len(m.frames), bool)
    for r in ref:
        if r["kind"] in KINDS:
            flags[r["kind"]][r["start"] : r["end"]] = True
    wide = flags["initial"] | flags["extension"]
    collar = np.zeros_like(wide)
    for a, b in m.pieces(d["quality"] != 2, d["cut_edges"]):
        collar[a:b] = maximum_filter1d(wide[a:b], 31)
    flags["wide"] = wide
    flags["collar15"] = collar & ~wide
    for mm, mask in displacement_witnesses(m, m.pieces(d["quality"] != 2, d["cut_edges"])).items():
        flags[f"shift{mm}"] = mask
    flags.update(
        elevated_plane=d["elevated_plane"],
        flight=d["flight"],
        hover_hint=x["hover"],
        low_pelvis=d["low_pelvis"],
        low_knee=d["low_knee"],
    )
    return flags


def reads(y, cuts):
    clips = list(zip(*split(y, cuts)))
    return {k: Dependencies.of(len(y), clips, Windows.from_seconds(DT), k) for k in ("strict", "return")}


def source_scores(ident, methods, edges, flags):
    """Count original and new exposures, including unchanged centres reading a longer clip."""
    s = methods["screened"]
    before = reads(s, edges)
    for arm in HIGHLIGHTS:
        y = methods[arm]
        current = reads(y, edges)
        for mode, v in current.items():
            plus = v.overlap(y & ~s) > 0
            yield (
                "training",
                dict(
                    **ident,
                    arm=arm,
                    mode=mode,
                    frames=len(y),
                    starts=int(v.centers.sum()),
                    no_start=v.no_start,
                    new_starts=int((v.centers & ~before[mode].centers).sum()),
                    lost_starts=int((~v.centers & before[mode].centers).sum()),
                    touches_added=int(plus.sum()),
                    old_start_touches_added=int((plus & before[mode].centers).sum()),
                ),
            )
        for kind, ref in flags.items():
            score = dict(
                arm=arm,
                kind=kind,
                frames=int(ref.sum()),
                hits=int((ref & y).sum()),
                affected_takes=int((ref & y).any()),
                retained_strict=int((ref & y & s).sum()),
                gained=int((ref & y & ~s).sum()),
                lost=int((ref & ~y & s).sum()),
                gain_toe=int((ref & y & ~methods["toe"]).sum()),
                loss_toe=int((ref & ~y & methods["toe"]).sum()),
            )
            for mode, v in current.items():
                e = exposure(ref, before[mode], v)
                for name in (
                    "new_center",
                    "new_touch",
                    "gained_touch",
                    "lost_touch",
                    "added_centers_touch",
                ):
                    score[mode + "_" + name] = e[name]
            yield "risk", score


def paired_interval(data):
    """Reweight matched takes or actors, never treat frames as independent draws."""
    for scope in ("all", "walk", "run", "obstacles", "dance"):
        rows0 = [r for r in data if scope == "all" or r["family"] == scope]
        for unit in ("actor", "take"):
            units = sorted({v[unit] for v in rows0})
            rng = np.random.default_rng(stable_seed("whole-heel" + scope + unit, 20261219))
            ids = rng.integers(0, len(units), size=(4000, len(units)))

            def totals(which):
                d = np.array(
                    [
                        [
                            sum(r[k] for r in rows0 if r["arm"] == which and r[unit] == u)
                            for k in ("frames", *METRICS)
                        ]
                        for u in units
                    ],
                    dtype=float,
                )
                return np.concatenate((d.sum(0, keepdims=True), d[ids].sum(1)))

            after = totals("bridge")
            for arm in ("screened", "toe", "heel"):
                ref = totals(arm)
                delta = after - ref
                for k, v in [
                    ("coverage_pp", 100 * delta[:, 1] / ref[:, 0]),
                    ("clips_pct", 100 * delta[:, 2] / ref[:, 2]),
                    ("short_pct", 100 * delta[:, 3] / ref[:, 3]),
                    ("coverage60_pp", 100 * delta[:, 4] / ref[:, 0]),
                    ("two_seconds_pp", 100 * delta[:, 5] / ref[:, 0]),
                ]:
                    bounds = np.quantile(v[1:], [0.025, 0.975])
                    yield dict(
                        scope=scope,
                        unit=unit,
                        units=len(units),
                        draws=4000,
                        reference=arm,
                        metric=k,
                        delta=round(float(v[0]), 7),
                        lo=round(float(bounds[0]), 7),
                        hi=round(float(bounds[1]), 7),
                    )


def review_rows(x, t, events, flags, ident):
    ang = t.signals["angular"]
    wrench = t.masks["reference", "heel", "dense", "wrench"]
    first, second = x["bridge_first"], x["bridge_second"]
    strict = x["screened"]
    onset, end = split(strict, x["cuts"])
    left = {b: b - a for a, b in zip(onset, end)}
    right = {a: b - a for a, b in zip(onset, end)}
    for event in events:
        i, j = event["start"], event["end"]
        sl = slice(i, j)

        def frames(m):
            return int(m[sl].sum())

        yield dict(
            **ident,
            **event,
            left=int(left.get(i, 0)),
            right=int(right.get(j, 0)),
            no_contact=frames(x["no_contact"]),
            flight=frames(x["flight"]),
            hover_hint=frames(x["hover"]),
            angular=frames(ang),
            moment_blocked=frames(ang & ~wrench),
            moment_missing=frames(~ang),
            first_keep=frames(first),
            second_keep=frames(second),
            both_keep=frames(first & second),
            strict_first=frames(x["screened_first"]),
            strict_second=frames(x["screened_second"]),
            **{
                k: frames(flags[k])
                for k in (
                    "wide",
                    "collar15",
                    "mixed",
                    "three_up",
                    "three_down",
                    "shift8",
                    "shift20",
                    "shift40",
                )
            },
        )


def validate(root):
    experiment = root / "bridge-r1"
    verify(experiment)
    params = read(experiment / "params.json")
    if (
        params["archive_sha256"] != ARCHIVE_SHA256
        or SceneConfig.from_snapshot(params["scene"]) != CONFIG
        or params["plan"] != {**PLAN, "variants": list(PLAN["variants"])}
    ):
        raise ValueError("changed experiment")
    for name, code in params["inputs"].items():
        if digest(root / name / "checksums.json") != code:
            raise ValueError("unpaired input")
        verify(root / name)
    if set(params["inputs"]) != {"local-r2", "probes-r1", "wrench-r1", "guard-empty-r1"}:
        raise ValueError("missing source")
    meta = {v["take"]: v for v in rows(root / "local-r2/takes.jsonl")}
    recorded = {v["take"]: v for v in rows(experiment / "takes.jsonl")}
    if len(meta) != 77 or meta.keys() != recorded.keys():
        raise ValueError("bad cohort")
    checked = read(experiment / "checksums.json")
    for name, m in meta.items():
        if any(recorded[name][k] != m[k] for k in ("sha256", "family", "actor", "frames")) or any(
            stem + name + ext not in checked
            for stem, ext in (("masks/", ".npz"), ("episodes/", ".jsonl"))
        ):
            raise ValueError("unpaired recording")
    return meta


def score_take(archive, root, record, refs):
    name = record["take"]
    m, _ = load(archive, record["member"])
    if m.sha256 != record["sha256"] or m.take != name:
        raise ValueError("unpaired motion")
    rel = Path("masks") / (name + ".npz")
    d, pr, x = (load_arrays(root / k / rel) for k in ("local-r2", "probes-r1", "bridge-r1"))
    t = unpack(root / "wrench-r1" / rel)
    keep, events = propose(x)
    for k, y in keep.items():
        np.testing.assert_array_equal(x[k], y)
    if list(rows(root / "bridge-r1/episodes" / (name + ".jsonl"))) != events:
        raise ValueError("episode replay")
    edges = segment_edges(d)
    np.testing.assert_array_equal(edges, x["cuts"])
    flags = risk_flags(m, refs, pr, d, x)
    methods = additions(x, t)
    methods["r2"] = d["fusion"]
    ident = dict(take=name, family=record["family"], actor=record["actor"])
    for k, y in methods.items():
        result = paired(y, x, edges)
        result.update(transitions(x["screened"], y, edges))
        if k in PLAN["variants"][3:] or k in ("consensus", "moment", "pressure"):
            joins = len(list(ranges(y & ~x["screened"], cut_edges=edges)))
            if (
                result["loss_screened"]
                or result["clips"] + joins != len(split(x["screened"], edges)[0])
                or (y & ~x["screened"] & (~x["heel"] | x["toe"])).any()
            ):
                raise ValueError("not a whole gap")
        yield "by_take", dict(**ident, arm=k, **result)
    yield from source_scores(ident, methods, edges, flags)
    for row in review_rows(x, t, events, flags, ident):
        yield "episodes", row
    # Disjoint partitions for the central comparison, independent of the order
    # of the arms. S-based additions never include toe-only admissions.
    for label, focus in (
        ("strict_all", x["screened"]),
        ("strict_over_toe", x["screened"] & ~x["toe"]),
        ("bridge_over_strict", x["bridge"] & ~x["screened"]),
        ("nominal_only", x["heel"] & ~x["bridge"] & ~x["toe"]),
    ):
        foot = "screened" if label.startswith("strict") else "heel"
        angular = t.signals["angular"]

        def count(a):
            return int((a & focus).sum())

        yield (
            "mechanism",
            dict(
                family=record["family"],
                group=label,
                frames=int(focus.sum()),
                no_contact=count(x["no_contact"]),
                flight=count(x["flight"]),
                gap=count(t.signals["gap"]),
                hover_hint=count(x["hover"]),
                missing_angular=count(~angular),
                dense_blocked=count(~x[foot + "_dense"]),
                extra_moment=count(
                    angular & x[foot + "_dense"] & ~t.masks["reference", foot, "dense", "wrench"]
                ),
                no_moment_and_cop=count(
                    angular & x[foot + "_dense"] & ~t.masks["reference", foot, "dense", "wrench_cop20"]
                ),
                first_keep=count(x["bridge_first"]),
                second_keep=count(x["bridge_second"]),
                agree_keep=count(x["bridge_first"] & x["bridge_second"]),
                first_second_diff=count(x["bridge_first"] ^ x["bridge_second"]),
                strict_first=count(x["screened_first"]),
                strict_second=count(x["screened_second"]),
                strict_either=count(x["screened_first"] | x["screened_second"]),
            ),
        )
    for k in ("toe", "screened", "heel", "bridge", "limit4"):
        for kind in ("wide", "shift40", "split_raw", "mixed", "revised", "three_up", "three_down"):
            mask = methods[k] & flags[kind]
            for a, b in ranges(mask, cut_edges=edges):
                yield (
                    "hits",
                    dict(
                        **ident,
                        arm=k,
                        kind=kind,
                        start=a,
                        end=b,
                        frames=b - a,
                        new_vs_strict=int((~x["screened"][a:b]).sum()),
                        new_vs_toe=int((~x["toe"][a:b]).sum()),
                    ),
                )


def study(archive, root, dest):
    meta = validate(root)
    if {k: v["member"] for k, v in meta.items()} != members(archive):
        raise ValueError("different archive")
    refs = read_refs(ROOT, meta)
    out = defaultdict(list)
    for i, (name, v) in enumerate(sorted(meta.items()), 1):
        for kind, row in score_take(archive, root, v, refs[name]):
            out[kind].append(row)
        if i % 10 == 0:
            print(i, len(out["episodes"]), flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    for file in ("by_take", "episodes", "hits", "training"):
        table(dest, file, out[file])
    for file, grouping in (
        ("stats", ("arm",)),
        ("family", ("family", "arm")),
        ("actors", ("actor", "arm")),
    ):
        table(dest, file, grouped(out["by_take"], grouping, skip=("take", "family", "actor")))
    for file, grouping in (
        ("sampling", ("arm", "mode")),
        ("sampling_family", ("family", "arm", "mode")),
    ):
        table(dest, file, grouped(out["training"], grouping, skip=("take", "family", "actor")))
    table(dest, "risk", grouped(out["risk"], ("arm", "kind")))
    table(dest, "mechanism", grouped(out["mechanism"], ("group",), skip=("family",)))
    table(dest, "mechanism_family", grouped(out["mechanism"], ("family", "group")))
    table(dest, "intervals", paired_interval(out["by_take"]))
    summary = read(root / "bridge-r1/summary.json")
    scalar = grouped(out["by_take"], ("arm",), skip=("take", "family", "actor"))
    if (
        any(v["kept"] != summary["counts"].get(v["arm"], v["kept"]) for v in scalar)
        or len(out["episodes"]) != summary["candidates"]
    ):
        raise ValueError("episode denominator")
    info = dict(
        environment=environment(),
        archive_sha256=ARCHIVE_SHA256,
        authority="diagnostic_only",
        source=digest(root / "bridge-r1/checksums.json"),
        inputs=read(root / "bridge-r1/params.json")["inputs"],
        references={k: digest(ROOT / k) for k in ("anchors.csv", "extension.csv", "corrections.csv")},
        takes=len(meta),
        dt=DT,
        frames=summary["frames"],
        episodes=len(out["episodes"]),
        bridges=sum(e["bridge"] for e in out["episodes"]),
        settings=len(scalar),
    )
    write(dest / "receipt.json", info)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})
    for r in scalar:
        if r["arm"] in MAIN:
            print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "root", "dest"):
        parser.add_argument(key, type=Path)
    study(**vars(parser.parse_args()))
