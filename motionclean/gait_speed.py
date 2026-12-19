"""Speed is an independent readout. It is never an admission condition.

Estimate displacement on intact source segments before reading any B mask.
Also recompute within candidate clips to quantify support at the edges of a
local speed window. Publish bands and source intervals, no body trajectories.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .core import ranges
from .gait_certificate import available
from .gait_dynamics import norm
from .gait_pivot import compare
from .gait_replay import evidence
from .gait_rim import axes, evaluate
from .gait_tilt import review
from .inventory import load_arrays
from .lafan import load, members
from .lafan_report import grouped
from .run_flight import gap_runs, trace
from .run_gait import plan
from .run_gait_report import attempts, long_mask

BASE = ("base", "M", "P", "MP", "E", "ME", "PE", "MPE", "net", "MPE_with_review")
LATER = (
    "original",
    "phase",
    "selected",
    "bounded",
    "air",
    "anchor16",
    "rim_guard",
    "relative",
    "moving",
    "moving_strict",
)
ARMS = ("source", *BASE, *LATER[1:])
WINDOWS = {"short": (0.1, False), "main": (0.2, False), "wide": (0.3, False), "path": (0.2, True)}
SPEEDS = (1.5, 2.0, 2.5, 3.0)
EVIDENCE = ("unknown", "unanchored", "inferred", "contact", "high", "strong", "air_conflict")


def speed(hips, valid, cuts, dt, half=0.2, path=False):
    if (
        not 0 < dt < np.inf
        or not 0 < half < np.inf
        or hips.shape != (len(valid), 2)
        or len(cuts) != len(valid)
    ):
        raise ValueError("source-aligned horizontal hips required")
    shift = max(1, round(half / dt))
    result = np.full(len(valid), np.nan)
    for a, b in ranges(valid & np.isfinite(hips).all(1), cut_edges=cuts):
        if b - a < 2:
            continue
        p = hips[a:b]
        i = np.arange(b - a)
        left, right = np.maximum(i - shift, 0), np.minimum(i + shift, b - a - 1)
        if path:
            cumulative = np.r_[0, np.cumsum(norm(np.diff(p, axis=0)))]
            distance = cumulative[right] - cumulative[left]
        else:
            distance = norm(p[right] - p[left])
        result[a:b] = distance / ((right - left) * dt)
    return result


def statistics(x, band, cuts, dt, baseline):
    """Separate samples inside a long clip from continuously fast runs."""
    active = x & band
    spans = list(ranges(active, cut_edges=cuts))
    long = long_mask(x, cuts, dt)
    continuous = long_mask(active, cuts, dt)
    old = long_mask(baseline & band, cuts, dt)
    high_source = long_mask(band, cuts, dt)
    before = band & long_mask(baseline, cuts, dt)
    v = long & band
    if (continuous & ~v).any() or (continuous & ~high_source).any():
        raise AssertionError("speed accounting")
    return dict(
        takes=1,
        samples=int(band.sum()),
        total_long=int(long.sum()),
        source_continuous=int(high_source.sum()),
        segments=len(spans),
        short=sum((b - a) * dt < 1 for a, b in spans),
        inside=int(active.sum()),
        in_long=int(v.sum()),
        into_long=int((v & ~before).sum()),
        out_long=int((before & ~v).sum()),
        surviving=int((high_source & x).sum()),
        continuous=int(continuous.sum()),
        old_continuous=int(old.sum()),
        continuous_clips=sum((b - a) * dt >= 2 for a, b in spans),
        added=int((continuous & ~old).sum()),
        displaced=int((old & ~continuous).sum()),
        new_samples=int((continuous & ~baseline).sum()),
        from_short=int((continuous & ~old & baseline).sum()),
    )


def readings(t, d):
    valid = t.f["valid"] & (t.f["quality"] == 0)
    q = d.scores["q"]
    uncertain = ~np.isfinite(t.z).all(1) | ~np.isfinite(q).all(1)
    high = ~t.contact & (t.low_min > 0.010) & ~uncertain
    return dict(
        unknown=uncertain,
        unanchored=~t.contact,
        inferred=(~t.contact) & (t.low <= 0.010),
        contact=t.contact,
        high=high,
        strong=high & (norm(q) > 0.45),
        air_conflict=high & (norm(q) > 0.14),
    ), valid


def run(job):
    archive, root, folder, row = job
    name = row["info"][0]["take"]
    m, _ = load(archive, members(archive)[name])
    parts, d, _ = evidence(archive, folder, "raw", row)
    t, s, w, _, _ = parts
    tracks = available(parts, archive, name)
    obs = axes(m)
    evaluate(t, s, w, d, tracks, obs)
    review(t, s, d, obs)
    compare(t, s, d, obs)
    source = trace(m, load_arrays(root / "bridge-r1" / "masks" / (name + ".npz")))
    raw = plan(m, source)
    cuts = t.cuts
    np.testing.assert_array_equal(source.cuts, cuts)
    np.testing.assert_array_equal(raw.masks["base"], d.masks["original"])
    f, valid = readings(t, d)
    x = m.xyz[:, m.names.index("Hips"), :2]
    dt = m.dt
    y = dict(attempts(raw))
    masks = {"source": valid, **{k: y[k] for k in BASE}, **{k: d.masks[k] for k in LATER[1:]}}
    base = masks["base"]
    out = defaultdict(list)
    out["sources"].append(dict(take=name, source=m.sha256, frames=len(x), dt=dt))
    for method, args in WINDOWS.items():
        v = speed(x, valid, cuts, dt, *args)
        code = np.searchsorted(SPEEDS, v, side="right")
        code[~np.isfinite(v)] = -1
        boundary = cuts | np.r_[True, code[:-1] != code[1:]]
        for a, b in ranges(np.ones(len(code), bool), cut_edges=boundary):
            out["bands"].append(dict(take=name, method=method, start=a, end=b, band=int(code[a])))
        for k, y in masks.items():
            within = speed(x, valid & y, cuts, dt, *args)
            for rate in SPEEDS:
                header = dict(take=name, method=method, arm=k, minimum=rate)
                band = v >= rate
                data = statistics(y, band, cuts, dt, base)
                data["within_only"] = int(long_mask((within >= rate) & y, cuts, dt).sum())
                out["by_take"].append(dict(**header, **data))
                if (
                    method != "main"
                    or rate != 2.0
                    or k not in ("moving", "moving_strict", "base", "P", "MPE", "source")
                ):
                    continue
                fast = long_mask(band, cuts, dt)
                retained = y & fast
                pieces = long_mask(retained, cuts, dt)
                for a, b in ranges(pieces, cut_edges=cuts):
                    out["sustained"].append(dict(take=name, arm=k, start=a, end=b, frames=b - a))
                for a, b in ranges(fast, cut_edges=cuts):
                    sub = retained[a:b]
                    out["bouts"].append(
                        dict(
                            take=name,
                            arm=k,
                            start=a,
                            end=b,
                            frames=b - a,
                            kept=int(sub.sum()),
                            segments=len(list(ranges(sub))),
                            continuous=int(pieces[a:b].sum()),
                        )
                    )
                if k not in ("moving", "moving_strict"):
                    continue
                pre, post = d.diagnostic[k]
                for a, b in ranges(fast, cut_edges=cuts):
                    for left, u, z, right, cut in gap_runs(y[a:b], cuts[a:b]):
                        j, later = a + u, a + z
                        if j >= later:
                            continue
                        sl = slice(j, later)
                        counts = {key: int(val[sl].sum()) for key, val in f.items()}
                        tags = [key for key, val in pre.items() if val[sl].any()]
                        tags.extend(key for key, val in post.items() if (val[sl] & ~base[sl]).any())
                        out["gaps"].append(
                            dict(
                                take=name,
                                arm=k,
                                start=j,
                                end=later,
                                frames=z - u,
                                left=u - left,
                                right=right - z,
                                cut=int(cut),
                                tags="+".join(tags),
                                **counts,
                            )
                        )
    return dict(out)


def summarize(pack):
    tables = {k: v for k, v in pack.items()}
    if len(tables["sources"]) != 4 or len(tables["by_take"]) != 4 * len(ARMS) * len(SPEEDS) * len(
        WINDOWS
    ):
        raise ValueError("missing actors or speed settings")
    tables["summary"] = grouped(tables["by_take"], ("method", "arm", "minimum"), skip=("take",))
    for r in tables["by_take"]:
        if (
            r["continuous"] != r["old_continuous"] + r["added"] - r["displaced"]
            or r["added"] != r["from_short"] + r["new_samples"]
        ):
            raise ArithmeticError("continuous speed accounting failed")
    stats = []
    for arm in ("moving", "moving_strict"):
        gaps = [r for r in tables["gaps"] if r["arm"] == arm]
        for label in EVIDENCE:
            q = [r for r in gaps if r[label]]
            stats.append(
                dict(
                    arm=arm,
                    issue=label,
                    total=len(gaps),
                    touched=len(q),
                    all_samples=sum(r["frames"] == r[label] for r in q),
                    samples=sum(r[label] for r in q),
                )
            )
    tables["evidence"] = stats
    return tables
