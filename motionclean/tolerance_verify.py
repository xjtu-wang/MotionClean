"""Independent replay of the proposed bridges on native trajectories.

The merged test asks for one reference-model translational force solution
over every complete joined segment. The old decisions do not need to pass
this new test. Phase and target information are read only for scoring.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .core import ranges
from .gait_feasibility import material
from .gait_moments import solve
from .gait_resolution import combined
from .gait_timing import brackets, phase_windows
from .gait_tolerance import Review, persist, variants
from .lafan import load, members
from .run_flight import trace
from .tolerance_controls import cases, control, replay
from .tolerance_study import event, rates, stat, validate


def solution(t, active, old, *, budget=5.0):
    """Require a padded check at each addition and a single solution from end to end.

    Recompute only from the fixed observations, including the one-step foot
    evidence. No call updates the foot calendar or a source position.
    """
    if old.dtype != bool or active.dtype != bool or (old & ~active).any():
        raise ValueError("expected an additive, boolean mask")
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("invalid error bound")
    n = len(old)
    dt = float(t.f["dt"])
    radius = round(0.10 / dt)
    support = t.contact | material(t)
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(t.f["plane"]) & np.isfinite(t.com).all(1)

    def fits(a, b):
        if not (b - a >= 3 and valid[a:b].all() and not t.cuts[a + 1 : b].any()):
            return False
        if np.ptp(t.f["plane"][a:b]) > 1.0e-9:
            return False
        cap = brackets(support[a:b], 1.0)
        bound = solve(t.com[None, a:b], dt, cap, refine=2, facets=8)
        return np.ceil(bound.upper * 1e9) / 1e6 <= budget

    accepted = old.copy()
    for i, j in ranges(active & ~old, cut_edges=t.cuts):
        if not (i and j < n and old[i - 1] and old[j] and not (t.cuts[i] or t.cuts[j])):
            raise ValueError("an addition must join two old pieces")
        if fits(max(0, i - radius), min(n, j + radius)):
            accepted[i:j] = True
    for i, j in ranges(accepted, cut_edges=t.cuts):
        if not old[i:j].all() and not fits(i, j):
            accepted[i:j] = old[i:j]
    return accepted


def stationary(review):
    """Limit the spill of one low-motion warning over quiet foot-supported samples.

    Preserve every other veto and look only at previously admitted CJH frames.
    A quarter second of the same foot point close to its plane is required.
    No release of the flight, its edge, or a non-foot contact is implied.
    """
    t = review.t
    ok = np.zeros(review.n, bool)
    count = max(2, int(np.ceil(0.25 / review.dt - 1.0e-9)))
    for j in range(4):
        observed = ((t.side & (1 << (j % 2))) != 0) & t.contact
        quiet = (abs(t.z[:, j]) <= 0.003 + 1e-9) & (t.speed[:, j] <= 0.05)
        ok |= persist(quiet & observed & review.safety, t.cuts, count)
    challenged = review.pre["constant"] & ~combined(review.pre, review.n, {"constant", "unanchored"})
    return challenged & review.cjh & ok


def pressure_check(t, field, *, minimum=0.003):
    """Sensitivity check on positive vertical loads with ambiguous contacts.

    At least three consecutive samples and 50 ms, regardless of sample rate.
    A continuous low-to-high change can still be a legitimate transition.
    This auxiliary flag only withholds new gaps and never alters the reference.
    """
    qz = field.q[:, 2]
    count = max(3, int(np.ceil(0.04999 / t.f["dt"])))
    edges = np.r_[True, field.ids[1:] != field.ids[:-1]]
    watch = (qz > 0.14 + 1e-9) & (t.low > minimum + 1.0e-9)
    deny = np.zeros_like(watch)
    for i, j in ranges(watch, cut_edges=edges):
        if j - i >= count and (qz[i:j] > 0.45 + 1e-9).any() and (~t.contact[i:j]).any():
            deny[i:j] = True
    return deny


def compare(m, *, check=True):
    t, d = replay(m)
    r = Review(t, d)
    base = variants(r)
    masks = {k: base[k] for k in ("incomplete", "practical", "guard")}
    proposed = masks["practical"]
    if check and (proposed & ~r.current).any():
        original = trace(m)
        for k in ("contact", "side", "cuts", "com"):
            np.testing.assert_array_equal(getattr(t, k), getattr(original, k))
        solved = solution(original, proposed, r.current)
    else:
        solved = proposed
    if check:
        masks["practical_solved5"] = solved
    masks["steady"] = r.current | stationary(r)
    if check:
        for name, minimum in (("pressure3", 0.003), ("pressure0", 0.0)):
            veto = pressure_check(t, r.field(10), minimum=minimum)
            masks[name] = r.connect(np.zeros(r.n, bool), ~solved | veto)
    validate(t, masks)
    return t, masks


def bits(y):
    return np.packbits(y).tobytes().hex()


def verify(job):
    spec, index = job
    if spec[0] == "raw":
        _, take, path = spec
        m, _ = load(path, members(path)[take])
        t, ys = compare(m, check=take.startswith("run"))
        return dict(
            panel="raw",
            take=take,
            index=index,
            n=len(m.frames),
            sha256=m.sha256,
            masks={k: bits(y) for k, y in ys.items()},
            cuts=bits(t.cuts),
        )
    m, target, meta = control(spec)
    t, ys = compare(m)
    views = rates(ys, t.cuts, m.dt)
    out = dict(
        panel=spec[0],
        index=index,
        kind=spec[1],
        hz=spec[2],
        n=len(target),
        frames=int(target.sum()),
        score=event(target, views),
        stats={
            k: stat(y, t.cuts, m.dt, np.zeros_like(y), ys["incomplete"], closed=True)
            for k, y in ys.items()
        },
        **meta,
    )
    if spec[0] == "forces":
        for label, pos in (("admit", 0), ("long", 1)):
            out[label] = {k: bits(z[pos][target]) for k, z in views.items()}
        # The independent exact contact calendar is never used by compare().
        k = spec[2] / 30
        timing = phase_windows(len(target), 12 * k, (12 - meta["airtime"]) * k, meta["phase"])
        a, b = np.flatnonzero(target)[[0, -1]]
        i, j = a - 3, b + 4
        c = solve(t.com[None, i:j], m.dt, timing[i : j - 1], facets=16, refine=6)
        out.update(ideal_lower_mm=c.lower * 1000, ideal_upper_mm=c.upper * 1000)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    listing = [
        ("raw", k, args.archive)
        for k in sorted(members(args.archive))
        if k.startswith(("run", "obstacles"))
    ]
    if len(listing) != 21:
        raise ValueError("unexpected source list")
    jobs = [(x, i) for i, x in enumerate(listing)] + [(x, i) for i, x in enumerate(cases())]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(verify, jobs):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
