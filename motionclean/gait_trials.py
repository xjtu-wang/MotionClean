"""Paired real-trajectory perturbations with fixed stride boundary conditions.

An intervention is made on the BVH root. Every alternative rebuilds FK,
quality, ground, contacts, mass tracks and all decisions. Cycle selection
is frozen before any such intervention. Only the assessor knows the edit.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .gait_controls import wave
from .gait_dynamics import norm, required
from .gait_study import COMPACT, PARENT, acquire, compare, frozen
from .inventory import load_arrays, parallel
from .lafan import load
from .lafan_report import grouped
from .run_flight import finite, trace
from .run_gait import plan
from .run_intervention import rooted
from .run_joint_trials import prescribed
from .run_level_study import read_csv

FIELDS = ("start", "lift", "other", "other_lift", "end", "last_end")
MODES = (
    "source",
    "gravity",
    "linear",
    "lat20",
    "lat30",
    "cancel275",
    "cancel45",
    "wave",
    "air22",
    "flat22",
    "flat41",
    "wave22",
    "abrupt22",
    "shift30",
    "shift-30",
    "shift40",
    "shift-40",
    "shift60",
    "shift-60",
    "shift80",
    "shift-80",
    "shift170",
    "shift-170",
)


@dataclass(frozen=True)
class Trial:
    group: str
    index: int
    a: int
    b: int
    j: int
    toeoff: int
    v: int
    w: int


def choose(root, r, count=15):
    rows = read_csv(root / PARENT, "cycles.csv")
    name = r["take"]
    length = r["frames"]
    before = frozen(root, name, length, "base")
    after = frozen(root, name, length, "MPE")
    pool = [tuple(int(row[k]) for k in FIELDS) for row in rows if row["take"] == name]
    eligible = [x for x in pool if x[2] - x[1] >= 3 and x[4] - x[3] >= 2 and x[1] - x[0] >= 3]
    rng = np.random.default_rng(4391 + sum(map(ord, name)))
    result = []
    reserved = np.zeros(length, bool)
    # A targeted stratum examines the restored gaps. A second stratum
    # explicitly excludes the first. They are not prevalence estimates.
    for group in ("restored", "other"):
        n = 0
        for i in rng.permutation(len(eligible)):
            a, b, j, toeoff, v, w = eligible[i]
            gained = after[b:j].all() and not before[b:j].all()
            if gained != (group == "restored") or reserved[a - 1 : w].any():
                continue
            result.append(Trial(group, n, a, b, j, toeoff, v, w))
            reserved[max(0, a - 12) : w + 12] = True
            n += 1
            if n == count:
                break
    return result


def change(t, item, mode):
    a, b, j, toeoff, v = (item.a, item.b, item.j, item.toeoff, item.v)
    delta = np.zeros((v - a + 1, 3))
    dt = float(t.f["dt"])
    ix = np.arange(a, v + 1)
    if mode == "source":
        return delta
    if mode.startswith("shift"):
        dz = 0.001 * int(mode[5:])
        up = wave((ix - b + 1) / (j - b + 1))
        down = wave((ix - toeoff + 1) / (v - toeoff))
        delta[:, 2] = dz * (up - down)
    elif mode == "abrupt22":
        p = t.com[b:j]
        z = np.linspace(p[0], p[-1], j - b) - p
        z[:, 2] += 0.022 - (t.low_min[b:j] + z[:, 2]).min()
        delta[b - a : j - a] = z
    else:
        p = t.com[b - 1 : j + 1]
        operation = {
            "wave": "gravity",
            "air22": "gravity",
            "flat22": "linear",
            "flat41": "linear",
            "wave22": "gravity",
        }.get(mode, mode)
        desired, _ = prescribed(p, dt, operation)
        if mode.startswith("wave"):
            desired[1:-1, 0] += 0.004 * np.sin(2 * np.pi * np.arange(1, j - b + 1) / (j - b + 1)) ** 3
        delta[b - a : j - a] = desired[1:-1] - p[1:-1]
        if mode in ("air22", "flat22", "flat41", "wave22"):
            lo = (t.low_min[b:j] + delta[b - a : j - a, 2]).min()
            raised = max(0.0, int(mode[-2:]) * 0.001 - lo)
            delta[:, 2] += raised * (wave((ix - a) / (b - 1 - a)) - wave((ix - j) / (v - 1 - j)))
    if not np.isfinite(delta).all() or np.any(delta[[0, -2, -1]]):
        raise ValueError("changed endpoint")
    return delta


def perturb(m, t, items, mode):
    if mode not in MODES or not items:
        raise ValueError("unknown perturbation")
    if mode == "source":
        return m
    delta = np.zeros_like(t.com)
    locked = np.zeros(len(delta), bool)
    for item in items:
        sl = slice(item.a, item.v + 1)
        if locked[sl].any() or t.cuts[item.a : item.v + 1].any():
            raise ValueError("crossed a boundary")
        delta[sl] = change(t, item, mode)
        locked[sl] = True
    return rooted(m, 0, len(delta), delta)


def measure(m, t, s, flags, masks, old, item, mode):
    a, b, j, toeoff, v = item.a, item.b, item.j, item.toeoff, item.v
    phase = slice(a - 1, v + 1)
    q = required(t.com[phase], m.dt)
    q0 = required(old.com[phase], m.dt)
    # Uniform time and the four pinned endpoints imply these identities.
    # This comparison is an auditor-only algebraic identity. A new A cut
    # inside the period still invalidates the detector's whole-cycle fit.
    diff = q - q0
    zero = float(norm(diff.sum(0)))
    first = float(norm(np.arange(len(diff)) @ diff))
    if max(zero, first) > 1e-9:
        raise ArithmeticError("aggregate moments changed")
    stair = mode.startswith("shift")
    start = b + (mode == "abrupt22")
    end = v - 1 if stair else j - (mode == "abrupt22")
    core = (np.arange(len(t.keep)) >= start) & (np.arange(len(t.keep)) < end)
    u = slice(start, end)
    original = old.low_min[u] + (t.com[u] - old.com[u])[:, 2]
    new = t.low_min[u]
    usable = bool(np.isfinite(new).all())
    peak = norm(q[start - a : end - a])
    row = dict(
        take=m.take,
        group=item.group,
        index=item.index,
        mode=mode,
        start=start,
        end=end,
        onset=a,
        lift=b,
        other=j,
        other_lift=toeoff,
        next_onset=v,
        frames=end - start,
        quality=int((t.f["quality"][u] != 0).sum()),
        cuts=int(t.cuts[a : v + 1].sum()),
        observed=int(usable),
        contact=int(t.contact[u].sum()),
        terrain=int((t.f["terrain"][u] != 1).sum()),
        H=int(s.parent.flags["all"][u].sum()),
        level=int(flags["geometry"][u].sum()),
        guard=int(flags["force"][u].sum()),
        peaks=int(flags["audit_pulses"][u].sum()),
        isolated=int(flags["isolated"][u].sum()),
        tested_block=int(flags["strict"][u].sum()),
        cycle=int(s.flags["seen"][u].sum()),
        peak=finite(peak.max()),
        demand=int((peak > 0.5).sum()),
        min_before_mm=finite(original.min(), 1e3),
        min_after_mm=finite(new.min(), 1e3),
        all_above_10=int(usable and np.all(new > 0.010)),
        zeroth=zero,
        first=first,
    )
    row.update(compare(m, t, masks, core))
    for key in COMPACT:
        # An event can intersect inherited transition frames even when its
        # actual elevated stance is fully excluded.
        row[key + "_support"] = int(masks[key][j:toeoff].sum()) if stair else 0
        row[key + "_support_gain"] = (
            int((masks[key][j:toeoff] & ~masks["base"][j:toeoff]).sum()) if stair else 0
        )
    return row


@lru_cache(maxsize=2)
def get(archive, root, member, name, sha):
    m, _ = load(archive, member)
    if m.take != name or sha != m.sha256:
        raise ValueError("changed member")
    return m, trace(m, load_arrays(root / "bridge-r1" / "masks" / (name + ".npz")))


def work(job):
    archive, root, r, key, items = job
    m, t = get(archive, root, r["member"], r["take"], r["sha256"])
    new = perturb(m, t, items, key)
    scan = t if key == "source" else trace(new)
    s = plan(new, scan)
    masks, flags, _ = acquire(scan, s)
    if key == "source":
        for arm in ("base", "P", "MPE"):
            np.testing.assert_array_equal(masks[arm], frozen(root, m.take, len(t.side), arm))
    return [measure(new, scan, s, flags, masks, t, i, key) for i in items]


def jobs(archive, root, items, panel):
    for r in items.values():
        if r["family"] != "run":
            continue
        choices = choose(root, r)
        if not choices:
            raise ValueError("no valid cycle")
        for key in MODES:
            if panel == "batch" or key == "source":
                yield archive, root, r, key, choices
            elif panel == "single":
                for i in choices:
                    yield archive, root, r, key, [i]
            else:
                raise ValueError(panel)


def study(archive, root, items, workers, panel):
    rows = []
    tasks = list(jobs(archive, root, items, panel))
    for i, part in enumerate(parallel(work, tasks, workers), 1):
        rows.extend(part)
        if i % 20 == 0 or i == len(tasks):
            print(i, len(tasks), len(rows), flush=True)

    def summarize(r):
        keys = (
            "group",
            "mode",
            "frames",
            "quality",
            "cuts",
            "observed",
            "contact",
            "terrain",
            "H",
            "level",
            "guard",
            "cycle",
            "demand",
            "all_above_10",
        )
        return dict(
            trials=1,
            **{k: v for k, v in r.items() if k in keys or any(k.startswith(a + "_") for a in COMPACT)},
        )

    grid = [summarize(r) for r in rows]
    return dict(
        trials=rows,
        summary=grouped(grid, ("group", "mode")),
        pooled=grouped(grid, ("mode",), skip=("group",)),
    )
