"""Rank unresolved, very short transitions without authorizing a single new frame.

Assess the opportunity of reviewing an entire original low-contact episode.
No automatic bridge, edited motion or training candidate is written. The counter-
factual union only counts the consequences if every frame was later verified.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .core import digest, ranges, read, rows, write
from .inventory import environment, load_arrays
from .lafan_report import grouped, table
from .lafan_scan import verify
from .lafan_wrench import unpack
from .scene_scan import SceneConfig
from .wrench_ablation import BASE
from .wrench_report import check_sources, segment_edges, split

TIERS = ("observed_gap", "nominal", "screened", "stable", "stable_moment", "stable_pressure")
DURATIONS = (30, 60, 90)


def at_least(length, n):
    return length if length >= n else 0


def anchors(mask, cuts):
    """Flanking lengths, respecting real cuts even for adjacent source IDs."""
    left, right = split(mask, cuts)
    return {b: b - a for a, b in zip(left, right)}, {a: b - a for a, b in zip(left, right)}


def inspect(d, t, guard):
    """Rank a gap only if its entire support transition can be inspected."""
    a = t.signals
    y = t.masks
    cuts = segment_edges(d)
    np.testing.assert_array_equal(y[BASE], d["fusion"])
    if np.any(guard & ~y[BASE]):
        raise ValueError("unverified parent expansion")
    left, right = anchors(guard, cuts)
    for i, j in ranges(a["gap"]):
        if i not in left or j not in right or guard[i:j].any() or cuts[i : j + 1].any():
            continue
        sl = slice(i, j)
        if not (a["eligible"] & a["no_contact"] & ~a["flight"] & d["a_pass"] & d["fusion-no-D"])[
            sl
        ].all():
            continue
        if not np.isfinite(d["plane"][i - 1 : j + 1]).all():
            continue
        if not ((d["d_status"][sl] == "flight_check") & (d["dynamic"][sl] > 0.14)).all():
            continue

        def entire(key, check):
            return all(y["reference", key, c, check][sl].all() for c in ("fixed", "source", "dense"))

        foot = a["heel_on"][sl].all(0)
        strict = a["heel_strict"][sl].all(0)
        consistent = a["heel_stable"][sl].all(0)
        nominal = bool(foot.any() and entire("heel", "force"))
        screened = bool(nominal and strict.any() and entire("screened", "force"))
        stable = bool(screened and consistent.any())
        moment = bool(stable and a["angular"][sl].all() and entire("screened", "wrench"))
        pressure = bool(
            moment
            and a["heel_consensus"][sl].all()
            and a["heel_cop_consensus"][sl].all()
            and entire("screened", "wrench_cop20")
        )
        conditions = [True, nominal, screened, stable, moment, pressure]
        if conditions != sorted(conditions, reverse=True):
            raise ValueError("non-nested review sets")
        x, z = int(left[i]), int(right[j])
        whole = x + z + j - i

        def marginal(n):
            return at_least(whole, n) - at_least(x, n) - at_least(z, n)

        yield dict(
            start=int(i),
            end=int(j),
            frames=int(j - i),
            left=x,
            right=z,
            tier=TIERS[sum(conditions) - 1],
            **{k: int(ok) for k, ok in zip(TIERS, conditions)},
            max_contiguous_if_confirmed=int(whole),
            **{"marginal_" + str(n): int(marginal(n)) for n in DURATIONS},
        )


def ordered(candidates):
    # A single short interruption can split a long continuous action. Rank by
    # the weaker flank, with a deterministic tie break. No H/F/D or clip gate.
    return sorted(
        candidates,
        key=lambda r: (
            -min(r["left"], r["right"]),
            -r["left"] - r["right"],
            r["frames"],
            r["take"],
            r["start"],
        ),
    )


def opportunity(clips, selected):
    """Count unions once for shared flanks. This function never returns an altered mask."""
    delta = Counter()
    by_take = {}
    for r in selected:
        by_take.setdefault(r["take"], []).append(r)
    for name, items in by_take.items():
        base, cuts = clips[name]
        possible = base.copy()
        for r in items:
            i, j = r["start"], r["end"]
            if not (
                0 < i < j < len(base)
                and base[i - 1]
                and base[j]
                and not possible[i:j].any()
                and not cuts[i : j + 1].any()
            ):
                raise ValueError("overlap, missing flank or broken boundary")
            possible[i:j] = True
        for sign, m in ((-1, base), (1, possible)):
            a, b = split(m, cuts)
            lengths = b - a
            delta["fragments"] += sign * len(a)
            delta["frames"] += sign * int(m.sum())
            for n in DURATIONS:
                delta["n" + str(n)] += sign * int(lengths[lengths >= n].sum())
    if delta["fragments"] != -len(selected) or delta["frames"] != sum(x["frames"] for x in selected):
        raise ValueError("counterfactual does not conserve gaps")
    return dict(
        takes=len(by_take),
        episodes=len(selected),
        possible_frames=delta["frames"],
        fewer_clips=-delta["fragments"],
        **{"coverage_" + str(n): delta["n" + str(n)] for n in DURATIONS},
    )


def review(local, probes, exp, guarded, dest):
    meta = check_sources(local, probes, exp)
    verify(guarded)
    if SceneConfig.from_snapshot(read(guarded / "params.json")["scene"]) != SceneConfig(
        verify_empty=True, guard_empty=True
    ):
        raise ValueError("require the one-way guard comparison")
    gdata = {x["take"]: x for x in rows(guarded / "takes.jsonl")}
    signed = read(guarded / "checksums.json")
    dest.mkdir(parents=True, exist_ok=False)
    queue = []
    clips = {}
    counts = []
    for name, m in meta.items():
        path = "masks/" + name + ".npz"
        if name not in gdata or gdata[name]["sha256"] != m["sha256"] or path not in signed:
            raise ValueError("unpaired guard")
        d = load_arrays(local / path)
        t = unpack(exp / path)
        ref = load_arrays(guarded / path)
        for k in ("quality", "a_pass", "cut_edges", "plane", "fusion-no-D", "terrain"):
            np.testing.assert_array_equal(ref[k], d[k])
        base = ref["fusion"]
        clips[name] = (base, segment_edges(d))
        individual = list(inspect(d, t, base))
        for r in individual:
            queue.append(dict(take=name, family=m["family"], **r))
        counts.append(
            dict(
                family=m["family"],
                takes=1,
                gap_frames=int(t.signals["gap"].sum()),
                **{k: sum(r[k] for r in individual) for k in TIERS},
            )
        )
    # The queue carries source IDs and a review question, never a clean interval.
    result = []
    for scope in ("all", "walk", "run", "obstacles"):
        items = ordered([r for r in queue if scope == "all" or scope == r["family"]])
        for key in TIERS:
            candidates = [r for r in items if r[key]]
            for n in (10, 25, 50, 100, None):
                chosen = candidates[:n]
                result.append(
                    dict(scope=scope, tier=key, budget=n if n else "all", **opportunity(clips, chosen))
                )
    table(dest, "budget", result)
    table(dest, "by_family", grouped(counts, ("family",)))
    table(dest, "totals", grouped(counts, (), skip=("family",)))

    def cases():
        for r in ordered(queue):
            m = meta[r["take"]]
            yield dict(
                **r,
                parent_sha256=m["sha256"],
                source="lafan",
                authority="review_only",
                dt=m["dt"],
                question="Independent contact evidence present throughout?",
                decision="unreviewed",
            )

    table(dest, "queue", cases())
    info = dict(
        environment=environment(),
        inputs={p.name: digest(p / "checksums.json") for p in (local, probes, exp, guarded)},
        episodes=len(queue),
        takes=len(clips),
        verified_recoveries=0,
        human_labels=0,
        authority="review_only",
    )
    write(dest / "receipt.json", info)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir()) if p.is_file()})
    print(len(clips), len(queue), dict(zip(TIERS, [sum(r[k] for r in queue) for k in TIERS])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("local", "probes", "exp", "guarded", "dest"):
        p.add_argument(k, type=Path)
    review(**vars(p.parse_args()))
