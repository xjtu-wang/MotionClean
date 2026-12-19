"""Replay each Run take and explain its fragments without changing any release."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import summarize, validate
from .core import digest, write
from .dynamics import G
from .heel_bridge import CONFIG
from .inventory import environment, load_arrays
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_probes import force_distance
from .lafan_report import grouped, table
from .run_controls import controls
from .run_flight import ORDER, Trace, episode_features, finite, gap_runs, replay_arms, trace
from .wrench_report import split


def obstruction_rows(t: Trace):
    for i, a, b, j, cut in gap_runs(t.keep, t.cuts):
        sl = slice(a, b)
        reason = t.reason[sl]
        mask = reason == "empty"
        distance = t.distance[sl][mask]
        counts = {k: int((reason == k).sum()) for k in ORDER[1:]}
        yield dict(
            start=a,
            end=b,
            frames=b - a,
            left=a - i,
            right=j - b,
            break_inside=int(cut),
            explicit_cut=int(t.f["cut_edges"][a : b + 1].any()),
            has_level_change=int(
                np.any(
                    ~np.isclose(
                        t.f["plane"][a - 1 : b],
                        t.f["plane"][a : b + 1],
                        atol=1e-9,
                        rtol=0,
                        equal_nan=True,
                    )
                )
            ),
            only_empty=int(b > a and mask.all()),
            flight=int(t.schedule.flight[sl].sum()),
            core20=int((mask & (t.low[sl] > 0.02)).sum()),
            mixed_stencil=int((mask & t.reads_stance[sl]).sum()),
            peak_mm=finite(np.max(t.low[sl]), 1000) if b > a else "",
            min_force=finite(distance.min()) if len(distance) else "",
            max_force=finite(distance.max()) if len(distance) else "",
            a_reasons="|".join(sorted(set(t.a_reason[sl]) - {""})),
            **counts,
        )


def empty_evidence(t: Trace):
    sel = t.reason == "empty"
    acc = t.f["acc"] / G
    tangential = np.linalg.norm(acc[:, :2], axis=1)
    vertical = np.abs(acc[:, 2] + 1)
    height = t.low
    d = t.distance
    t3 = t.d3

    def size(mask):
        return int((mask & sel).sum())

    low = np.abs(t.z) <= CONFIG.tolerance
    slow = low & (t.speed <= CONFIG.speed_limit)
    data = dict(
        frames=int(sel.sum()),
        missing=size(~np.isfinite(height)),
        below20=size(height < -0.020),
        near20=size(abs(height) <= 0.020),
        over0=size(height > 0),
        over10=size(height > 0.010),
        over20=size(height > 0.020),
        over45=size(height > 0.045),
        always20=size(t.low_min > 0.020),
        possible20=size(t.low_max > 0.020),
        no_point45=size(~low.any(1)),
        speed=size(low.any(1) & ~slow.any(1)),
        slow=size(slow.any(1)),
        original_flight=size(t.schedule.flight),
        sg_reads_contact=size(t.reads_stance),
        three_point_pass=size(t3 <= CONFIG.dynamic_limit),
        vertical=size(vertical > CONFIG.dynamic_limit),
        tangent=size(tangential > CONFIG.dynamic_limit),
        vertical_only=size((vertical > CONFIG.dynamic_limit) & (tangential <= CONFIG.dynamic_limit)),
        tangent_only=size((vertical <= CONFIG.dynamic_limit) & (tangential > CONFIG.dynamic_limit)),
        both=size((vertical > CONFIG.dynamic_limit) & (tangential > CONFIG.dynamic_limit)),
        combined=size((vertical <= CONFIG.dynamic_limit) & (tangential <= CONFIG.dynamic_limit)),
        high_over_half=size(d > 0.5),
        if_contact_pass=size(force_distance(t.f["acc"], True) <= CONFIG.dynamic_limit),
    )
    if any(
        sum(data[k] for k in group.split()) != data["frames"]
        for group in (
            "missing below20 near20 over20",
            "no_point45 speed slow",
            "vertical_only tangent_only both combined",
        )
    ):
        raise ArithmeticError("unpartitioned force conflicts")
    return data


def ledger(t, events, gaps):
    kept, cuts = t.keep, t.cuts
    a, b = split(kept, cuts)
    head, tail = (int(a[0]), len(kept) - int(b[-1])) if len(a) else (len(kept), 0)
    empty = t.reason == "empty"
    tally = {k: int((t.reason == k).sum()) for k in ORDER}
    if sum(tally.values()) != len(kept) or len(kept) - int(kept.sum()) != head + tail + sum(
        r["frames"] for r in gaps
    ):
        raise ValueError("inconsistent timeline")
    if sum(r["lost_empty"] for r in events) != int(empty.sum()):
        raise ValueError("no-contact events do not cover first failures")
    return dict(
        frames=len(kept),
        clips=len(a),
        head=head,
        tail=tail,
        internal=len(gaps),
        **tally,
        gaps_with_empty=sum(int(g["empty"] > 0) for g in gaps),
        gaps_only_empty=sum(g["only_empty"] for g in gaps),
        gaps_cut=sum(g["break_inside"] for g in gaps),
        empty_episodes=len(events),
        opposite=sum(e["opposite"] for e in events),
        opposite_empty=sum(e["lost_empty"] * e["opposite"] for e in events),
        opposite_short=sum(e["opposite"] and not e["length_ok"] for e in events),
        recognized=int(t.schedule.flight.sum()),
        flight_episodes=sum(int(r["flight"] > 0) for r in events),
        flight_kept=int((kept & t.schedule.flight).sum()),
        core_events=sum(int(r["core_n"] >= 4 and r["opposite"]) for r in events),
        core_frames=sum(r["core_n"] for r in events if r["core_n"] >= 4 and r["opposite"]),
        strict_arcs=sum(r["strict_arc"] * r["opposite"] for r in events),
        review_arcs=sum(r["arc_review"] * r["opposite"] for r in events),
        anchored_arcs=sum(r["arc_flanks"] for r in events),
    )


def breakdown(t, masks):
    for method, y in masks.items():
        added = y & ~t.keep
        yield dict(
            method=method,
            **summarize(y, t.cuts),
            gain=int(added.sum()),
            loss=int((t.keep & ~y).sum()),
            gain_empty=int((added & (t.reason == "empty")).sum()),
            gain_stance=int((added & (t.reason == "supported")).sum()),
            gain_near=int((added & (abs(t.low) <= 0.02)).sum()),
            gain_clear=int((added & (t.low > 0.02)).sum()),
        )


def spans(t):
    """Run-length evidence for all frames. No raw channels, labels or motion data."""
    from .core import ranges

    for code in ORDER:
        for a, b in ranges(t.reason == code, cut_edges=t.cuts):
            yield dict(
                start=a,
                end=b,
                reason=code,
                cut=int(t.cuts[a]),
                frames=b - a,
                bridge_gain=int((~t.x["screened"][a:b] & t.keep[a:b]).sum()),
                flight=int(t.schedule.flight[a:b].sum()),
                quality="|".join(sorted(set(t.a_reason[a:b]) - {""})),
            )


def analyze(archive, root, record):
    m, _ = load(archive, record["member"])
    if (
        m.take != record["take"]
        or m.sha256 != record["sha256"]
        or not np.array_equal(m.frames, np.arange(record["frames"]))
    ):
        raise ValueError("source identity")
    x = load_arrays(root / "bridge-r1/masks" / (m.take + ".npz"))
    t = trace(m, x)
    events = list(episode_features(t))
    gaps = list(obstruction_rows(t))
    masks = replay_arms(t, events)
    s = ledger(t, events, gaps)
    parts = dict(
        takes=[s],
        channels=[empty_evidence(t)],
        events=events,
        gaps=gaps,
        arms=list(breakdown(t, masks)),
        spans=sorted(spans(t), key=lambda r: r["start"]),
    )
    return {key: [dict(take=m.take, **r) for r in data] for key, data in parts.items()}


def audit(archive, root, dest):
    begin = perf_counter()
    if dest.exists():
        raise FileExistsError(dest)
    cohort = validate(root)
    if members(archive) != {n: r["member"] for n, r in cohort.items()}:
        raise ValueError("source inventory")
    records = [r for r in cohort.values() if r["family"] == "run"]
    if len(records) != 4 or sum(r["frames"] for r in records) != 28960:
        raise ValueError("run cohort")
    data = {}
    env = environment()
    for r in records:
        parts = analyze(archive, root, r)
        for key, values in parts.items():
            data.setdefault(key, []).extend(values)
        print(r["take"], parts["takes"][0]["clips"], flush=True)
    data["summary"] = grouped(data["arms"], ("method",), skip=("take",))
    data["analytic"] = list(controls())
    data["noise"] = grouped(
        [
            dict(
                cases=1,
                **{
                    k: r[k]
                    for k in (
                        "fps",
                        "gravity",
                        "noise_mm",
                        "air",
                        "sg_fail",
                        "sg_fail_inside",
                        "short_fail",
                        "fit_pass",
                        "whole_sg",
                        "whole_short",
                    )
                },
            )
            for r in data["analytic"]
            if r["noise_mm"] > 0
        ],
        ("fps", "gravity", "noise_mm"),
    )
    dest.mkdir(parents=True, exist_ok=False)
    for name, values in data.items():
        table(dest, name, values)
    marker = dict(
        environment=env,
        source=digest(root / "bridge-r1/checksums.json"),
        archive_sha256=ARCHIVE_SHA256,
        authority="diagnostic_only",
        tables={k: len(v) for k, v in data.items()},
        wall_s=round(perf_counter() - begin, 3),
    )
    write(dest / "receipt.json", marker)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    audit(args.archive, args.root, args.dest)
