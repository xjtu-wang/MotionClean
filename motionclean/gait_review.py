"""Inspect recovered run clips and calculate the value of resolving whole gaps.

A conditional review is never a retained interval. An additional sensor or
expert would have to independently resolve *every* listed objection before
these durations could be realized. No cross-recording joins are allowed.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .core import digest, ranges, read
from .gait_admission import classify
from .gait_calibration import features
from .gait_certificate import envelope
from .gait_costs import report
from .gait_queue import best, blocks, count, random_expectation, sections, standalone
from .gait_replay import evidence, verified
from .inventory import environment
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped
from .run_gait_report import long_mask, save
from .run_level_study import read_csv


def signed(folder):
    if any(digest(folder / k) != v for k, v in read(folder / "checksums.json").items()):
        raise ValueError("modified study")
    return read(folder / "receipt.json")


def audit_budget(pieces, reference, reasons, minimum, dt, policy):
    """Use a budget measured in complete uncertain intervals."""
    n = sum(p.can_join for p in pieces)
    base = count(pieces, [], minimum)
    budgets = sorted({c for c in (0, 5, 10, 20, 25, 50, 100, 200, n) if c <= n})
    order = standalone(pieces, minimum)
    records = []
    queue = []
    for budget, chosen in best(pieces, minimum, budgets).items():
        gain = count(pieces, chosen, minimum) - base
        r = random_expectation(pieces, minimum, budget)
        naive = count(pieces, order[:budget], minimum)
        if gain + base < max(naive, r - 1e-6):
            raise ArithmeticError("suboptimal solution")
        # Component = one set of source clips whose joint review would
        # produce the stated gain. Credit that gain exactly once.
        verified = carried = added = direct = total = 0
        for i, j, length in blocks(pieces, chosen):
            if i == j:
                continue
            inherited = sum(p.size for p in pieces[i : j + 1] if p.size >= minimum)
            if length < minimum:
                raise ArithmeticError("redundant check")
            a, b = pieces[i].start, pieces[j].end
            old = sum(p.size for p in pieces[i : j + 1])
            verified += j - i
            direct += length - old
            carried += old - inherited
            name = pieces[i].take
            added += length - inherited
            total += 1
            amount = reference[name][a:b].sum()
            for k in range(i + 1, j + 1):
                left = pieces[k - 1]
                right = pieces[k]
                u, v = left.end, right.start
                row = reasons[(name, u, v)]
                queue.append(
                    dict(
                        policy=policy,
                        budget=budget,
                        component=total,
                        take=name,
                        clip_start=a,
                        clip_end=b,
                        start=u,
                        end=v,
                        frames=v - u,
                        before=left.size,
                        after=right.size,
                        tags=row["tags"],
                        checks=j - i,
                        component_gain=length - inherited if k == i + 1 else 0,
                        old_cjh_frames=int(amount) if k == i + 1 else 0,
                    )
                )
        if carried + direct != gain or added != gain or verified != len(chosen):
            raise ArithmeticError("misattributed threshold crossing")
        records.append(
            dict(
                policy=policy,
                eligible=n,
                budget=budget,
                used=verified,
                groups=total,
                long_before=base,
                upper=base + gain,
                admitted=0,
                conditional_gain=gain,
                new_frames=direct,
                carried=carried,
                upper_s=(base + gain) * dt,
                conditional_gain_s=gain * dt,
                uniform=r,
                individual=naive,
            )
        )
    return records, queue


def stencils(name, t, estimate, pool):
    """All ≥2s windows are scored on the original timeline, without padding."""
    n = len(t.keep)
    rows = []
    alerts = []
    com = estimate["nominal"]
    for arm, keep in pool.items():
        inside = long_mask(keep, t.cuts, t.f["dt"])
        ident = np.full(n, -1)
        left = np.full(n, -1)
        right = np.full(n, -1)
        for k, (a, b) in enumerate(ranges(inside, cut_edges=t.cuts)):
            ident[a:b] = k
            left[a:b] = a
            right[a:b] = b
        for method, e in estimate.items():
            internal = (left <= np.arange(n) - e["steps"]) & (right > np.arange(n) + e["right"]) & inside
            for mm in (1, 2, 3, 4, 5, 6):
                limit = mm * 0.001
                active = e["common"] > limit
                loc = active & inside
                rows.append(
                    dict(
                        take=name,
                        arm=arm,
                        method=method,
                        mm=mm,
                        all_kept=int(keep.sum()),
                        long=int(inside.sum()),
                        measured=int((np.isfinite(e["common"]) & keep).sum()),
                        total=int((active & keep).sum()),
                        long_marked=int(loc.sum()),
                        clips=len(np.unique(ident[loc])),
                        fresh=int((loc & ~pool["original"]).sum()),
                        internal=int((loc & internal).sum()),
                        external=int((loc & ~internal).sum()),
                        one_step=int((inside & (e["one_step"] > limit)).sum()),
                        single_model=int((inside & (e["reference"] > limit)).sum()),
                        nearest=int((inside & (e["nearest"] > limit)).sum()),
                        vertical=int((inside & (e["vertical"] > limit)).sum()),
                        affine=int((inside & (e["box"] > limit)).sum()),
                    )
                )
        if arm not in ("negative", "bounded"):
            continue
        for i in np.flatnonzero(inside & (com["common"] > 0.003)):
            k = int(com["steps"][i])
            alerts.append(
                dict(
                    arm=arm,
                    take=name,
                    index=int(i),
                    start=int(left[i]),
                    end=int(right[i]),
                    stencil_start=int(i) - k,
                    stencil_end=int(i) + k + 1,
                    interior=int(i - k >= left[i] and i + k < right[i]),
                    original=int(pool["original"][i]),
                    contact=int(t.contact[i]),
                    foot_mm=1000 * t.low[i] if np.isfinite(t.low[i]) else None,
                    **{
                        key + "_mm": com[key][i] * 1000
                        for key in ("common", "reference", "nearest", "box", "one_step", "vertical")
                    },
                    mu90_mm=estimate["high_mu"]["common"][i] * 1000,
                    unequal_mm=estimate["unequal"]["common"][i] * 1000,
                )
            )
    return rows, alerts


def study(archive, root, dest, workers=1):
    if workers != 1 or dest.exists():
        raise ValueError("new directory and serial review required")
    parent = root / "run-gait-bounds-raw-r1"
    meta = signed(parent)
    bank, _, todo = verified(archive, root, "raw")
    if not meta.get("common_bounds") or meta["bank"] != digest(bank / "checksums.json"):
        raise ValueError("different evidence")
    names = members(archive)
    changes = read_csv(parent, "changes.csv")
    pieces = defaultdict(list)
    reasons = {}
    reference = {}
    tables = defaultdict(list)
    step = None
    for entry in todo:
        rec = entry["info"][0]
        if rec["family"] != "run":
            continue
        name = rec["take"]
        m, _ = load(archive, names[name])
        if m.sha256 != rec["sha256"] or name in reference:
            raise ValueError("different source")
        views, d, _ = evidence(archive, bank, "raw", entry)
        t, s, w, _, data = views
        classify(t, s, w, d, data["tracks"])
        dt = float(t.f["dt"])
        if step is not None and dt != step:
            raise ValueError("different clocks")
        step = dt
        reference[name] = d.masks["original"]
        for arm in ("negative", "common5", "bounded", "check_model", "check_force"):
            replay = reference[name].copy()
            for row in changes:
                if row["arm"] == arm and row["take"] == name:
                    replay[int(row["start"]) : int(row["end"])] = row["action"] == "gain"
            np.testing.assert_array_equal(d.masks[arm], replay)
        # The fitted origin is never shifted. These are mathematical checks
        # of how strongly the nominal chronology disagrees with support.
        x = features(m, t)
        estimates = {
            key: envelope(t, data["tracks"], mu, basis=x.basis, asymmetric=unequal)
            for key, mu, unequal in (
                ("nominal", 0.60, False),
                ("high_mu", 0.90, False),
                ("unequal", 0.60, True),
            )
        }
        np.testing.assert_allclose(
            estimates["nominal"]["common"], d.scores["bound"]["common"], atol=1e-12
        )
        rows, alerts = stencils(
            name,
            t,
            estimates,
            {
                arm: d.masks[arm]
                for arm in (
                    "original",
                    "selected",
                    "negative",
                    "common5",
                    "bounded",
                    "restricted",
                    "tight",
                )
            },
        )
        tables["by_source"].extend(rows)
        tables["marked"].extend(alerts)
        for row in report(t, s, d, "bounded")[0]:
            reasons[(name, row["start"], row["end"])] = row
        for ver in ("check_model", "check_force"):
            pieces[ver].extend(sections(name, d.masks["bounded"], d.masks[ver], t.cuts))
        for arm in ("original", "common5", "bounded", "restricted"):
            mask = d.masks[arm]
            for a, b in ranges(mask, cut_edges=t.cuts):
                new = ~reference[name][a:b]
                tables["clips"].append(
                    dict(
                        take=name,
                        sha256=m.sha256,
                        arm=arm,
                        start=a,
                        end=b,
                        frames=b - a,
                        old=int((~new).sum()),
                        gain=int(new.sum()),
                        long=int((b - a) * dt >= 2 - 1e-9),
                        start_id=int(m.frames[a]),
                        last_id=int(m.frames[b - 1]),
                        dt_s=dt,
                        vertical_m=-float(t.f["plane"][a]),
                        authority="diagnostic",
                    )
                )
                if not np.allclose(t.f["plane"][a:b], t.f["plane"][a], rtol=0, atol=1e-9):
                    raise ArithmeticError("crossed support planes")
    if len(reference) != 4:
        raise ValueError("missing run")
    minimum = int(np.ceil((2 - 1e-9) / step))
    tables["summary"] = grouped(tables["by_source"], ("arm", "method", "mm"), skip=("take",))
    for k, p in pieces.items():
        rows, queue = audit_budget(p, reference, reasons, minimum, step, k)
        tables["capacity"].extend(rows)
        tables["queue"].extend(queue)
    save(
        dest,
        tables,
        dict(
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            parent=digest(parent / "checksums.json"),
            panel="witnesses",
            dt_s=step,
            minimum=minimum,
            environment=environment(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=1)
    study(**vars(p.parse_args()))
