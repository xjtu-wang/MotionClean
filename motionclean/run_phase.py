"""Full factorial Run replay. R is rolling contact, P is phase-local COM, E evaluates one whole transfer.

All proposals are additive research masks relative to the frozen heel bridge.
No production support, source interval or training setting is changed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import summarize, validate
from .core import digest, ranges, write
from .dynamics import G
from .inventory import environment, load_arrays
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_probes import force_distance
from .lafan_report import grouped, table
from .run_flight import LIMIT, finite, trace
from .run_mechanics import (
    DEFAULT,
    diagnostics,
    force_projection,
    landmarks,
    phase_profile,
    roll_profile,
    shape_error,
)
from .run_sensitivity import joins

ARMS = ("base", "R", "P", "RP", "E", "RE", "PE", "RPE")


@dataclass(frozen=True)
class Transfer:
    a: int
    b: int
    previous: int
    following: int
    left: int
    right: int
    flanked: bool


def intervals(t, params=DEFAULT):
    """A connected, bounded opposite-foot exchange, before either intervention."""
    dt = float(t.f["dt"])
    n = len(t.keep)
    for a, b in ranges(~t.contact, cut_edges=t.cuts):
        if not a or b == n or t.cuts[a] or t.cuts[b]:
            continue
        u, v = int(t.side[a - 1]), int(t.side[b])
        if (u, v) not in ((1, 2), (2, 1)) or (b - a) * dt > params.transfer_s + 1e-9:
            continue
        if not (t.schedule.gate[a:b].all() and t.x["eligible"][a:b].all()):
            continue
        if not (np.isfinite(t.com[a - 1 : b + 1]).all() and np.isfinite(t.z[a - 1 : b + 1]).all()):
            continue
        if not (t.schedule.gate[a - 1] and t.schedule.gate[b]):
            continue
        i, j = a - 1, b + 1
        limit = max(3, round(0.13333 / dt))
        while (
            i > 0 and a - i < limit and not t.cuts[i] and t.side[i - 1] == u and t.schedule.gate[i - 1]
        ):
            i -= 1
        while j < n and j - b < limit and not t.cuts[j] and t.side[j] == v and t.schedule.gate[j]:
            j += 1
        yield Transfer(a, b, u - 1, v - 1, i, j, bool(t.keep[a - 1] and t.keep[b]))


def roll(t, feet, e, params):
    a, b = e.a, e.b
    dt = float(t.f["dt"])
    left, lp = roll_profile(feet[a - 1 : b, e.previous], dt, params)
    right, rp = roll_profile(feet[a : b + 1, e.following][::-1], dt, params)
    # An overlap gives both feet a plausible location. One of them suffices
    # for the common-normal test. Fit both stance ends from their own sides.
    d = np.arange(b - a)
    earlier = d <= (b - a - 1) / 2
    side = np.select([left & (~right[::-1] | earlier), right[::-1]], [-1, 1], default=0)
    fractions = np.where(side < 0, lp, np.where(side > 0, rp[::-1], np.nan))
    return side, fractions


def capacity(feet, e, phase, params):
    """A transition cell can straddle the end of support.

    A three-sample second difference averages acceleration with a triangular
    kernel. At most half its area precedes the centre. Attach at most that
    fraction of a load to the adjoining side, and only with geometry nearby.
    It is an impulse allowance, not a declaration of contact.
    """
    full = params.load_cap
    cap = np.where(phase != 0, full, 0.0)
    air = np.flatnonzero(phase == 0)
    if not len(air):
        return cap
    for k, step, side in ((air[0], -1, e.previous), (air[-1], 1, e.following)):
        i = e.a + k
        x, y = feet[i, side], feet[i + step, side]
        near = (np.abs(x[:, 2]) <= params.transition_height) & (
            np.abs(y[:, 2]) <= params.transition_height
        )
        travel = np.linalg.norm(x[:, :2] - y[:, :2], axis=1)
        if np.any(near & (travel <= params.transition_travel)):
            cap[k] += 0.5 * full
    return cap


def event_check(t, feet, e, phase, acc, params, core):
    a, b = e.a, e.b
    dt = float(t.f["dt"])
    cap = capacity(feet, e, phase, params)
    known = np.isfinite(acc).all(1)
    # Under-determined short phases carry no new acceleration information.
    # For an integral, use the unchanged reference at those samples only.
    req = np.where(known[:, None], acc, t.f["acc"][a:b]) / G + [0, 0, 1]
    projected = force_projection(req, cap, params.mu)
    rms, peak = shape_error(t.com[a - 1 : b + 1], projected, dt)
    impulse = float(np.linalg.norm((req - projected).mean(0)))
    no_load = cap == 0
    height = bool(t.low[a:b].min() >= params.roll_lower)
    # Reject apparent zero-velocity "transfers" and stationary changes
    # of reference height. The test does not assume a particular heading.
    drift = np.linalg.norm(t.com[b, :2] - t.com[a - 1, :2]) / ((b - a + 1) * dt)
    active = bool(drift >= 0.6)
    curved = bool(not core[0] or core[1] <= LIMIT)
    oscillating = bool(core[0] and core[2] > 0.45)
    same = bool(e.flanked and height and active)
    shape = bool(rms <= params.shape_m and peak <= 2.5 * params.shape_m)
    balance = bool(impulse <= params.impulse)
    compatible = same and shape and balance
    screened = compatible and curved and not oscillating
    return dict(
        rms_mm=finite(rms, 1000),
        peak_mm=finite(peak, 1000),
        impulse=finite(impulse),
        body_speed=finite(drift),
        transition=int(((cap > 0) & (phase == 0)).sum()),
        free=int(no_load.sum()),
        supported=int((phase != 0).sum()),
        estimated=int(known.sum()),
        height=int(height),
        moving=int(active),
        shape=int(shape),
        balanced=int(balance),
        compatible=int(compatible),
        curved=int(curved),
        oscillating=int(oscillating),
        accept=int(screened),
    )


def solve(m, t, params=DEFAULT, *, detail=True, region=None):
    if len(t.keep) != len(m.frames) or not np.isclose(float(t.f["dt"]), m.dt, rtol=1e-10, atol=1e-12):
        raise ValueError("source clock")
    feet = landmarks(t)
    masks = {name: t.keep.copy() for name in ARMS}
    broad = {name: t.keep.copy() for name in ARMS if "E" in name}
    high = {key: t.distance > LIMIT for key in ("R", "P", "RP")}
    windows = np.zeros_like(t.keep)
    table_rows = []
    for e in intervals(t, params):
        a, b = e.a, e.b
        if region is not None and (a >= region[1] or b <= region[0]):
            continue
        sl = slice(a, b)
        windows[sl] = True
        roll_side, frac = roll(t, feet, e, params)
        core = diagnostics(t.com[sl], m.dt, t.low[sl] > params.core_height)
        rec = dict(
            start=a,
            end=b,
            frames=b - a,
            previous=e.previous,
            following=e.following,
            baseline=int(t.keep[sl].sum()),
            flanked=int(e.flanked),
            low_mm=finite(t.low[sl].min(), 1000),
            high_mm=finite(t.low[sl].max(), 1000),
            core=core[0],
            curvature=finite(core[1]),
            alternation=finite(core[2]),
            departure=int((roll_side < 0).sum()),
            landing=int((roll_side > 0).sum()),
            interior=int(((frac > 0) & (frac < 1)).sum()),
        )
        for roll_code, phase in (("", np.zeros(b - a, int)), ("R", roll_side)):
            piece = phase_profile(t.com[e.left : e.right], m.dt, a - e.left, b - a, phase)
            for phase_code, d in (("", t.f["acc"][sl]), ("P", piece)):
                key = roll_code + phase_code
                if key:
                    measured = force_distance(d, phase != 0, params.mu)
                    known = np.isfinite(measured)
                    fallback = force_distance(t.f["acc"][sl], phase != 0, params.mu)
                    high[key][sl] = np.where(known, measured, fallback) > LIMIT
                arm = key + "E"
                result = event_check(t, feet, e, phase, d, params, core)
                if result["accept"]:
                    masks[arm][sl] = True
                if result["compatible"]:
                    broad[arm][sl] = True
                if detail:
                    rec.update({arm + "_" + k: v for k, v in result.items()})
        if detail:
            table_rows.append(rec)
    for arm, conflicts in high.items():
        # Keep the original schedule and conflict propagation. Every additional
        # frame was already solved as an empty sample. No changes outside events.
        masks[arm] |= windows & t.schedule.decision(conflicts) & ~conflicts
    for arm, mask in list(masks.items()) + list(broad.items()):
        added = mask & ~t.keep
        if np.any(t.keep & ~mask) or np.any(
            added & (~windows | t.contact | ~t.schedule.gate | ~t.x["eligible"])
        ):
            raise ArithmeticError("changed another gate or source phase")
    for row in table_rows:
        for arm, mask in masks.items():
            row[arm + "_kept"] = int(mask[row["start"] : row["end"]].sum())
    return masks, table_rows, broad


def plan(m, t, params=DEFAULT):
    masks, details, _ = solve(m, t, params)
    return masks, details


def score(t, masks, rows):
    for method, y in masks.items():
        stats = joins(t.keep, y, t.cuts)
        if method.endswith("E") and stats["islands"]:
            raise ArithmeticError("whole event generated an isolated component")
        additional = y & ~t.keep
        yield dict(
            method=method,
            **summarize(y, t.cuts),
            **stats,
            events=len(rows),
            new_full=sum(
                r["baseline"] < r["frames"] and bool(y[r["start"] : r["end"]].all()) for r in rows
            ),
            added_near=int((additional & (t.low <= 0.020)).sum()),
            added_clear=int((additional & (t.low > 0.020)).sum()),
            added_9=int((additional & (t.low_min > 0.020)).sum()),
        )


def study(archive, root, dest):
    if dest.exists():
        raise FileExistsError(dest)
    env = environment()
    tic = perf_counter()
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("source inventory")
    by_take = []
    long = []
    extra = []
    for r in records.values():
        if r["family"] != "run":
            continue
        m, _ = load(archive, r["member"])
        if m.sha256 != r["sha256"] or m.take != r["take"]:
            raise ValueError("changed member")
        frozen = load_arrays(root / "bridge-r1/masks" / (m.take + ".npz"))
        t = trace(m, frozen)
        masks, details, broad = solve(m, t)
        variants = {**masks, **{"unfiltered_" + k: v for k, v in broad.items()}}
        for row in score(t, variants, details):
            by_take.append(dict(take=m.take, **row))
        long.extend(dict(take=m.take, **r) for r in details)
        for k, y in variants.items():
            for i, j in ranges(y & ~t.keep, cut_edges=t.cuts):
                extra.append(dict(take=m.take, method=k, start=i, end=j, frames=j - i))
        print(m.take, len(details), int(masks["RPE"].sum()), flush=True)
    total = grouped(by_take, ("method",), skip=("take",))
    if total[0]["frames"] != 28960 or total[0]["kept"] != 20795 or total[0]["clips"] != 1902:
        raise ValueError("changed Run cohort")
    dest.mkdir(parents=True, exist_ok=False)
    table(dest, "by_take", by_take)
    table(dest, "summary", total)
    table(dest, "events", long)
    table(dest, "extra", extra)
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="run_phase_review",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            definition=asdict(DEFAULT),
            arms=ARMS,
            events=len(long),
            wall_s=round(perf_counter() - tic, 3),
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    study(args.archive, args.root, args.dest)
