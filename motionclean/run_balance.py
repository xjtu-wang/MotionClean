"""Post-hoc transfer witnesses. Exploratory comparisons only, separate from the eight frozen arms."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .bridge_report import validate
from .core import digest, ranges, write
from .dynamics import G
from .inventory import environment, load_arrays
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_probes import force_distance
from .lafan_report import grouped, table
from .run_flight import LIMIT, finite, trace
from .run_mechanics import DEFAULT, diagnostics, force_projection, landmarks, phase_profile, shape_error
from .run_phase import capacity, event_check, intervals, roll, score, solve

# No implicit capacity on a free sample in the restricted arms.
FITTERS = ("fit_edges", "fit10", "fit_support", "fit_observed", "fit_local", "fit_air", "fit_restricted")
ORIGINAL = ("ref", "air_only", "stance_only", "phase", "step", "no_edge", "endpoint_roll")
WIDTHS = (1, 2, 3, 4, 5, 6)
AUDIT = "run-phase-r1"


@lru_cache(maxsize=128)
def kernel(n, dt):
    """Map n normalized accelerations to n+2 positions with affine freedom removed."""
    if n < 1 or dt <= 0 or not np.isfinite(dt):
        raise ValueError("invalid integration grid")
    t = np.arange(n + 2, dtype=float)
    h = np.maximum(0.0, t[:, None] - t[1:-1]) * G * dt**2
    t -= t.mean()
    return h - h.mean(0) - t[:, None] * (t @ h) / (t @ t)


def batch_witness(c, prior, caps, dt, *, params=DEFAULT, steps=80):
    """Seek a feasible *witness*, not a proof of impossibility.

    Minimize the sum of normalized position and mean impulse errors over
    contact-constrained forces. Uniform dt. Every returned sequence has to
    pass direct forward integration and the impulse test independently.
    """
    c, prior, caps = map(lambda v: np.asarray(v, float), (c, prior, caps))
    if prior.ndim != 3 or steps < 1 or min(params.shape_m, params.impulse) <= 0:
        raise ValueError("invalid fit")
    total, n, k = prior.shape
    if c.shape != (total, n + 2, 3) or k != 3 or caps.shape != (total, n) or not np.isfinite(c).all():
        raise ValueError("invalid force grid")
    if not np.isfinite(prior).all() or not np.isfinite(caps).all() or (caps < 0).any():
        raise ValueError("missing or negative capacity")
    h = kernel(n, float(dt))
    observed = np.diff(c, n=2, axis=1) / (G * dt**2) + [0, 0, 1]
    shape = h.T @ h / (params.shape_m**2 * (n + 2))
    rate = np.ones((n, n)) / (n * params.impulse) ** 2
    Q = shape + rate
    w = shape @ observed + rate @ prior
    step = 1.0 / np.linalg.eigvalsh(Q)[-1]

    def bound(f):
        return force_projection(f.reshape(-1, 3), caps.ravel(), params.mu).reshape(total, n, 3)

    x = bound(prior)
    y = x.copy()
    for i in range(steps):
        trial = bound(y - step * (Q @ y - w))
        y = trial + i / (i + 3) * (trial - x)
        x = trial
    # Verify the actual witness. The solver is not a source of truth.
    if (
        (x[:, :, 2] < 0).any()
        or (x[:, :, 2] > caps).any()
        or (np.linalg.norm(x[:, :, :2], axis=2) > params.mu * x[:, :, 2] + 1e-10).any()
    ):
        raise ArithmeticError("force outside physical assumptions")
    dev = h @ (x - observed)
    loss = np.linalg.norm(dev, axis=2)
    impulse = np.linalg.norm((prior - x).mean(1), axis=1)
    rms = np.sqrt((loss**2).mean(1))
    peak = loss.max(1)
    return x, rms, peak, impulse


def trust_core(points, dt, t, sl, limit):
    """Additional vetoes on unmeasured contact, separate from a bounded fit."""
    n, bias, hf = diagnostics(points[1:-1], dt, t.low[sl] > DEFAULT.core_height)
    airborne = np.flatnonzero(t.low[sl] > limit)
    raw = np.diff(points, n=2, axis=0) / (G * dt**2) + [0, 0, 1]
    mean = np.linalg.norm(raw[airborne].mean(0)) if airborne.size else 0.0
    return (not n or (bias <= LIMIT and hf <= 0.45)), mean


def connected(base, accepted, local, cuts):
    """Allow edge extensions only. No isolated additions or extra completed gaps."""
    candidate = local & ~accepted
    result = accepted.copy()
    for a, b in ranges(candidate, cut_edges=cuts):
        left = a > 0 and accepted[a - 1] and not cuts[a]
        right = b < len(base) and accepted[b] and not cuts[b]
        if left ^ right:
            result[a:b] = True
    if np.any(base & ~accepted):
        raise ValueError("baseline changed")
    return result


def profiles(t, feet, e, phase, params):
    a, b = e.a, e.b
    dt = float(t.f["dt"])
    section = slice(a, b)
    raw = t.f["acc"][section]
    piece = phase_profile(t.com[e.left : e.right], dt, a - e.left, b - a, phase)
    part = np.where(np.isfinite(piece), piece, raw)
    step = np.diff(t.com[a - 1 : b + 1], n=2, axis=0) / dt**2
    return dict(
        ref=raw,
        air_only=np.where(phase[:, None] == 0, part, raw),
        stance_only=np.where(phase[:, None] != 0, part, raw),
        phase=part,
        step=step,
        no_edge=raw,
        endpoint_roll=raw,
    )


def refine(m, t, *, region=None, full=True, audit=False):
    """Reapply the same temporal, geometric and source restrictions to every arm."""
    params = DEFAULT
    feet = landmarks(t)
    dt = float(t.f["dt"])
    names = (
        (*FITTERS, "rolling")
        if not full
        else (*FITTERS, "rolling", *ORIGINAL, *("shape" + str(i) for i in WIDTHS))
    )
    masks = {k: t.keep.copy() for k in names}
    queue = {}
    events = []
    for e in intervals(t):
        a, b = e.a, e.b
        if region is not None and (a >= region[1] or b <= region[0]):
            continue
        sl = slice(a, b)
        c = t.com[a - 1 : b + 1]
        side, _ = roll(t, feet, e, params)
        full_roll = (side != 0) * params.load_cap
        original = profiles(t, feet, e, side, params)
        contact = side != 0
        extra = contact & (force_distance(original["ref"], True) <= LIMIT)
        masks["rolling"][sl] |= extra
        core = diagnostics(c[1:-1], dt, t.low[sl] > params.core_height)
        same, mean = trust_core(c, dt, t, sl, 0.010)
        compatible = (
            e.flanked
            and t.low[sl].min() >= params.roll_lower
            and np.linalg.norm(c[-1, :2] - c[0, :2]) >= 0.6 * (b - a + 1) * dt
        )
        rec = dict(
            start=a,
            end=b,
            frames=b - a,
            baseline=int(t.keep[sl].sum()),
            flanked=int(e.flanked),
            prior=int(compatible),
            core_safe=int(same),
            air_force=finite(mean),
            air_ok=int(mean <= LIMIT),
            roll=int(contact.sum()),
        )
        events.append(rec)
        if full:
            for method, acc in original.items():
                cfg = (
                    replace(params, transition_travel=0.0, transition_height=0.0)
                    if method == "no_edge"
                    else params
                )
                which = (
                    roll(t, feet, e, replace(params, material_points=2))[0]
                    if method == "endpoint_roll"
                    else side
                )
                result = event_check(t, feet, e, which, acc, cfg, core)
                rec[method + "_rms"] = result["rms_mm"]
                rec[method + "_impulse"] = result["impulse"]
                rec[method + "_shape"] = result["shape"]
                if result["accept"]:
                    masks[method][sl] = True
                if method == "ref":
                    for i in WIDTHS:
                        ok = result["rms_mm"] <= i and result["peak_mm"] <= 2.5 * i
                        if compatible and same and ok and result["balanced"]:
                            masks["shape" + str(i)][sl] = True
        configs = [
            capacity(feet, e, side, params),
            capacity(feet, e, side, replace(params, transition_height=0.010)),
            full_roll,
            full_roll,
            full_roll,
            full_roll,
            full_roll,
        ]
        priors = ["ref", "ref", "ref", "step", "phase", "air_only", "ref"]
        for method, cap, key in zip(FITTERS, configs, priors, strict=True):
            queue.setdefault(b - a, []).append((rec, method, c, cap, original[key] / G + [0, 0, 1]))
    for batch in queue.values():
        records, methods, com, limits, forces = zip(*batch)
        x, rms, peak, imp = batch_witness(com, forces, limits, dt)
        for i, (r, method) in enumerate(zip(records, methods)):
            sl = slice(r["start"], r["end"])
            ok = (
                r["prior"]
                and r["core_safe"]
                and rms[i] <= params.shape_m
                and peak[i] <= 2.5 * params.shape_m
                and imp[i] <= params.impulse
            )
            if method == "fit_restricted":
                ok = ok and r["air_ok"]
            if ok:
                r0, r1 = shape_error(com[i], x[i], dt)
                if abs(r0 - rms[i]) > 1e-10 or abs(r1 - peak[i]) > 1e-10:
                    raise ArithmeticError("witness mismatch")
                masks[method][sl] = True
            r[method + "_rms"] = finite(rms[i], 1000)
            if audit and method == "fit_support":
                r["support_peak_m"] = float(peak[i])
                r["support_rms_m"] = float(rms[i])
                r["support_impulse"] = float(imp[i])
            r[method + "_impulse"] = finite(imp[i])
            r[method + "_passed"] = int(ok)
    masks["fit_attach"] = connected(t.keep, masks["fit_support"], masks["rolling"], t.cuts)
    masks["strict_attach"] = connected(t.keep, masks["fit_restricted"], masks["rolling"], t.cuts)
    if full:
        masks["ref_attach"] = connected(t.keep, masks["ref"], masks["rolling"], t.cuts)
    return masks, events


def study(archive, root, dest):
    if dest.exists():
        raise FileExistsError(dest)
    env = environment()
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("inventory")
    by_take, events, extra = [], [], []
    for r in records.values():
        if r["family"] != "run":
            continue
        m, _ = load(archive, r["member"])
        if m.take != r["take"] or m.sha256 != r["sha256"]:
            raise ValueError("changed member")
        frozen = load_arrays(root / "bridge-r1/masks" / (m.take + ".npz"))
        t = trace(m, frozen)
        previous, stages, _ = solve(m, t)
        arms, details = refine(m, t)
        if len(stages) != len(details):
            raise ValueError("cohort changed")
        for method, key in (("ref", "RE"), ("phase", "RPE")):
            np.testing.assert_array_equal(arms[method], previous[key])
        for k, y in arms.items():
            if (t.keep & ~y).any() or (
                (y & ~t.keep) & (t.contact | ~t.schedule.gate | ~t.x["eligible"])
            ).any():
                raise ValueError("changed scope")
            for a, b in ranges(y & ~t.keep, cut_edges=t.cuts):
                extra.append(dict(take=m.take, method=k, start=a, end=b, frames=b - a))
        for row in score(t, arms, details):
            if row["method"] != "rolling" and row["islands"]:
                raise ValueError("unattached component")
            by_take.append(dict(take=m.take, **row))
        events.extend(dict(take=m.take, **r) for r in details)
        print(m.take, len(details), flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    table(dest, "by_take", by_take)
    table(dest, "summary", grouped(by_take, ("method",), skip=("take",)))
    table(dest, "events", events)
    table(dest, "extra", extra)
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="event_hypotheses_only",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            parent=digest(root / AUDIT / "checksums.json"),
            events=len(events),
            steps=80,
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    study(args.archive, args.root, args.dest)
