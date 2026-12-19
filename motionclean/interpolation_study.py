"""Paired timing signatures on native Euler and SLERP fills, plus unmodified controls.

This is an evaluation-only intervention. Even an exact signature need not
indicate erased frames, and the key never reaches the signal extractor.
"""

from __future__ import annotations

import argparse
import warnings
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from .benchmark_a import desc
from .build_views import Windows
from .compare import strata
from .core import digest, interval, lines, ranges, stable_seed, write
from .counterfactual import from_raw
from .evaluate import center_cost
from .ingest import basis
from .inventory import environment, frozen, load_source, parallel
from .kinematics import landmark_ids, norm
from .quality_controls import CASES, EXTRA, _template, continuous
from .quality_scan import rotation_increment
from .scene_controls import _motion
from .tempo_study import SKIPS, noisy, rotation_columns, sample

SEED = 7927
SIGMAS = (0.0, 0.0001, 0.001, 0.05)
METHODS = ("slerp", "euler")
ARMS = (
    "reference",
    "loose",
    "very_loose",
    "root",
    "contrast",
    "contrast_root",
    "channel",
    "union",
    "union_root",
    "dual",
    "dual_root",
    "asymmetric",
    "asymmetric_root",
)
TOLERANCES = (1.05e-6, 2e-5, 5e-5, 2e-4)


def layout(m):
    groups = []
    offset = 0
    for node in m.nodes:
        ids = [offset + i for i, ch in enumerate(node.channels) if ch.endswith("rotation")]
        axes = "".join(ch[0] for ch in node.channels if ch.endswith("rotation"))
        if len(ids) not in (0, 3):
            raise ValueError("unsupported Euler layout")
        groups.append((ids, axes))
        offset += len(node.channels)
    if m.raw is not None and offset != m.raw.shape[1]:
        raise ValueError("need synchronized native channels")
    return groups


def wrap(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


def fill(m, method, j, n):
    """Only human channels are edited. No prop or noise is used to infer the endpoints."""
    if method not in METHODS or j < 1 or n <= 0 or j + n >= len(m.time):
        raise ValueError("invalid intervention")
    x = m.raw.copy()
    u = (np.arange(n) + 1) / (n + 1)
    cols = layout(m)
    k = 0
    human = set(m.human)
    for i, node in enumerate(m.nodes):
        s = k
        k += len(node.channels)
        if i not in human or k == s:
            continue
        a, b = x[[j - 1, j + n], s:k]
        x[j : j + n, s:k] = a + (b - a) * u[:, None]
        idx, axes = cols[i]
        if not idx:
            continue
        a, b = x[[j - 1, j + n]][:, idx]
        if method == "euler":
            x[j : j + n, idx] = a + u[:, None] * wrap(b - a)
        else:
            left, right = Rotation.from_euler(axes, [a, b], degrees=True)
            logs = (left.inv() * right).as_rotvec()
            x[j : j + n, idx] = (left * Rotation.from_rotvec(logs * u[:, None])).as_euler(
                axes, degrees=True
            )
        x[j : j + n, s:k] = x[j : j + n, s:k].round(5)
    return from_raw(m, x)


def _candidates(dq, root, dt, unit, tol):
    delta = norm(np.diff(dq, axis=0))
    active = norm(dq) > np.deg2rad(0.005)
    usable = ((active[1:] & active[:-1]).sum(1) >= 7) & (delta.max(1) <= tol)
    if not usable.any():
        return
    curve = np.abs(np.diff(root, n=2, axis=0)).max(1)
    for lo, hi in ranges(usable):
        if not lo or hi == len(delta):
            continue
        boundary = np.partition(delta[[lo - 1, hi]], -3, axis=1)[:, -3].min()
        if boundary <= 1e-5:
            continue
        strong = bool(boundary >= max(4 * tol, 8 * float(delta[lo:hi].max())))
        supported = bool(
            curve[lo:hi].max() <= 2 * unit + 1e-12
            and min(curve[lo - 1], curve[hi]) > 2 * unit
            and norm(root[hi + 1] - root[lo]) > max(5 * unit, 0.0005)
            and (hi - lo) * dt < 0.15
        )
        yield (lo + 1, hi + 1), strong, supported


def signatures(m, details=None):
    """Use only the motion observation, on a single continuous clock."""
    if (
        not m.valid.all()
        or not m.clock_valid.all()
        or not np.allclose(np.diff(m.time), m.dt, atol=0, rtol=1e-4)
    ):
        raise ValueError("needs contiguous uniformly sampled data")
    groups = layout(m)
    ids = landmark_ids(m)
    rotation = rotation_increment(m.local[:, ids])
    # Decode declared Euler order from the very same quaternion observations.
    # No access to the pre-encoding or injected raw columns is required.
    raw = np.zeros_like(rotation)
    singular = np.zeros(len(m.time), bool)
    orders = [groups[i][1] for i in ids]
    for order in sorted(set(orders) - {""}):
        cols = np.flatnonzero(np.array(orders) == order)
        if len(set(order)) != 3:
            raise ValueError("require three distinct BVH rotation axes")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
            angles = Rotation.from_quat(m.local[:, ids[cols]].reshape(-1, 4)).as_euler(
                order, degrees=True
            )
        singular |= (np.abs(angles[:, 1].reshape(len(m.time), -1)) >= 90.0 - 1e-4).any(1)
        raw[:, cols] = np.deg2rad(wrap(np.diff(angles.reshape(len(m.time), len(cols), 3), axis=0)))
    root = m.xyz[:, m.root]
    p = m.nodes[m.root].parent
    if p >= 0:
        root = np.einsum("nji,nj->ni", m.world[:, p], root - m.xyz[:, p])
    else:
        root = root @ basis(m.up)

    if details is not None:
        details["singular_frames"] = int(singular.sum())

    def events(dq, epsilon):
        proposals = _candidates(dq, root, m.dt, 1e-5 * m.scale, epsilon)
        # The Euler decomposition is not unique near gimbal lock. The two
        # boundary curvatures use samples [start-2, end+1] inclusively.
        return [
            (ab, c, s)
            for ab, c, s in proposals
            if dq is not raw or not singular[ab[0] - 2 : ab[1] + 2].any()
        ]

    tight, loose, wide, high = [events(rotation, theta) for theta in TOLERANCES]
    euler = events(raw, TOLERANCES[1])
    dual_so3 = loose + high
    dual_euler = euler + events(raw, TOLERANCES[3])
    dual = dual_so3 + dual_euler

    def asymmetric(dq, items):
        out = []
        for (j, b), strong, supported in items:
            # A smooth inflection can straddle a single apparently linear sample.
            # Compare flanking curvatures in the same coordinates as the proposal.
            if b == j + 1:
                left = dq[j - 1] - dq[j - 2]
                right = dq[b] - dq[b - 1]
                denom = np.linalg.norm(left) + np.linalg.norm(right)
                if np.linalg.norm(left + right) < 0.25 * denom:
                    continue
            out.append(((j, b), strong, supported))
        return out

    no_inflections = asymmetric(rotation, dual_so3) + asymmetric(raw, dual_euler)
    idx = {
        "reference": {x for x, _, _ in tight},
        "loose": {x for x, _, _ in loose},
        "very_loose": {x for x, _, _ in wide},
        "root": {x for x, _, s in loose if s},
        "contrast": {x for x, c, _ in loose if c},
        "contrast_root": {x for x, c, s in loose if c and s},
        "channel": {x for x, c, _ in euler if c},
        "union": {x for x, c, _ in loose + euler if c},
        "union_root": {x for x, c, s in loose + euler if c and s},
        "dual": {x for x, c, _ in dual if c},
        "dual_root": {x for x, c, s in dual if c and s},
        "asymmetric": {x for x, c, _ in no_inflections if c},
        "asymmetric_root": {x for x, c, s in no_inflections if c and s},
    }
    return idx


def score(m, truth, signals, prior=None):
    w = Windows.from_seconds(m.dt)
    limits = interval(m.frames, 0, len(m.time))

    def as_intervals(locations):
        return [dict(zip(("start", "end"), interval(m.frames, a, b))) for a, b in sorted(locations)]

    for key in ARMS:
        estimates = signals[key]
        counts = center_cost(
            as_intervals([truth]) if truth else [],
            as_intervals(estimates),
            limits,
            (w.future + w.derivative, w.history + w.derivative),
        )
        yield dict(
            arm=key,
            events=len(estimates),
            positive=bool(estimates),
            exact=truth is not None and truth in estimates,
            existing=bool(prior and truth in prior[key]),
            dt=m.dt,
            intervals=as_intervals(estimates),
            **counts,
        )


def paired(m, uid, seed=SEED):
    clip = sample(m, uid, seed)
    rng = np.random.default_rng(stable_seed(uid, seed))
    # Independent phase draw after reproducing the start offset draw.
    rng.integers(0, len(m.time) - len(clip.time) + 1)
    j = int(rng.integers(round(0.34 * len(clip.time)), round(0.64 * len(clip.time))))
    cols = rotation_columns(clip)
    controls = {}
    origin = interval(clip.frames, 0, len(clip.time))
    for sigma in SIGMAS:
        obs = noisy(clip, cols, sigma, uid, seed)
        controls[sigma] = signatures(obs)
        for r in score(obs, None, controls[sigma]):
            yield dict(method="uncut", count=0, sigma=sigma, window=origin, **r)
    for method in METHODS:
        for n in SKIPS:
            filled = fill(clip, method, j, n)
            peak = float(norm((filled.xyz - clip.xyz)[j : j + n, clip.human]).max())
            for sigma in SIGMAS:
                obs = noisy(filled, cols, sigma, uid, seed)
                for r in score(obs, (j, j + n), signatures(obs), controls[sigma]):
                    yield dict(
                        method=method,
                        count=n,
                        sigma=sigma,
                        window=origin,
                        truth=interval(clip.frames, j, j + n),
                        peak_m=peak,
                        **r,
                    )


def _job(job):
    meta, root, out = job
    if meta["split"] not in ("development", "calibration"):
        raise ValueError("test input")
    result = desc(meta)
    if meta["status"] != "ready":
        return dict(**result, status="missing_data")
    m = load_source(root, meta)
    try:
        signals = signatures(m, result)
        items = [dict(method="original", count=0, sigma=0.0, **r) for r in score(m, None, signals)]
        items += list(paired(m, meta["id"]))
    except ValueError as e:
        return dict(**result, status="failed", reason=str(e))
    lines(out / "takes" / (meta["id"] + ".jsonl"), items)
    return dict(**result, status="passed", items=items)


def sinusoid(fps):
    """A smooth coordinated action with isolated, exactly linear midpoints."""
    m = continuous("rest", fps)
    x = m.raw.copy()
    wave = np.sin(2 * np.pi * m.time)
    x[:, 1] = 0.065 * wave
    x[:, rotation_columns(m)] = 12.0 * wave[:, None]
    return _motion(m, m.nodes, x.round(5), fps)


def controls():
    for case, fps in [(case, fps) for case in CASES + EXTRA + ("sinusoid",) for fps in (30, 60, 120)] + [
        ("demo_clean", 120)
    ]:
        if case == "demo_clean":
            base = _template()
            x = base.raw.copy()
            x[145, 1] = 0.0
            m = from_raw(base, x)
        elif case == "sinusoid":
            m = sinusoid(fps)
        else:
            m = continuous(case, fps)
        details = {}
        for r in score(m, None, signatures(m, details)):
            yield dict(case=case, fps=fps, **details, **r)


def aggregate(records):
    for g, block in strata(
        [x for x in records if x["status"] == "passed"], fields=("rate", "difficulty", "family")
    ):
        for column in zip(*(r["items"] for r in block), strict=True):
            ident = {k: column[0][k] for k in ("method", "arm", "sigma", "count")}
            if any(r[k] != v for r in column for k, v in ident.items()):
                raise ValueError("method mismatch")
            peaks = [r["peak_m"] for r in column if r["count"]]
            yield dict(
                **g,
                **ident,
                takes=len(block),
                positive=sum(r["positive"] for r in column),
                events=sum(r["events"] for r in column),
                exact=sum(r["exact"] for r in column),
                prior=sum(r["existing"] for r in column),
                added=sum(r["exact"] and not r["existing"] for r in column),
                unsafe_takes=sum(bool(r["unsafe_centers"]) for r in column),
                at_least_cm=sum(r.get("peak_m", 0.0) >= 0.01 for r in column),
                unsafe_at_least_cm=sum(
                    bool(r["unsafe_centers"]) and r.get("peak_m", 0.0) >= 0.01 for r in column
                ),
                peak_median_m=np.median(peaks) if peaks else None,
                peak_p95_m=np.quantile(peaks, 0.95) if peaks else None,
                **{
                    k + "_s": sum(r[k] * r["dt"] for r in column)
                    for k in (
                        "base_centers",
                        "required_blocked",
                        "unsafe_centers",
                        "excess_lost_centers",
                        "usable_centers",
                    )
                },
            )


def experiment(run, root, out, workers=1):
    t = perf_counter()
    data = [r for r in frozen(run) if r["split"] in ("development", "calibration")]
    out.mkdir(parents=True, exist_ok=False)
    (out / "takes").mkdir()
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            source_freeze=digest(run / "freeze.json"),
            seed=SEED,
            workers=workers,
            selection="one 4 s uniform subclip, interior, same position for all interventions",
            versions=ARMS,
            methods=METHODS,
            counts=SKIPS,
            tolerances_rad=TOLERANCES,
            sigma_deg=SIGMAS,
            euler="shortest per-axis interpolation on original channels",
            slerp="SO(3) shortest arc for each joint with linear root translation",
            encoding="five decimals then shared noise over entire non-estimated human Euler clip",
            contrast="third largest change on both boundaries >= max(4 * tolerance, 8 * largest interior change)",
            root="parent-frame linear translation, curved flanks, non-stationary, <150 ms",
            controls="unmodified whole take, matched noisy subclip, and synthetic continuous source controls",
            caution="standalone diagnostic not conditional on other A events; exact timing does not prove erased data",
            asymmetric="single-frame events suppressed if norm(L + R) < 0.25 (norm(L) + norm(R)) in the proposing representation",
            authority="record_only",
        ),
    )
    controls_rows = list(controls())
    lines(out / "controls.jsonl", controls_rows)
    records = list(parallel(_job, [(r, root, out) for r in data], workers))
    lines(out / "strata.jsonl", aggregate(records))
    lines(out / "results.jsonl", ({k: v for k, v in r.items() if k != "items"} for r in records))
    counts = Counter(r["status"] for r in records)
    summary = dict(
        status=counts, control_cases=len(controls_rows) // len(ARMS), wall_s=perf_counter() - t
    )
    write(out / "summary.json", summary)
    write(
        out / "checksums.json",
        {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )
    print(summary, flush=True)
    return counts["passed"] == len(records) and len(records) > 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "root", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=1)
    a = parser.parse_args()
    raise SystemExit(int(not experiment(a.run, a.root, a.out, a.workers)))
