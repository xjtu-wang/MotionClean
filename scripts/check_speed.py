"""Independently replay speed and continuity from the public source intervals.

Supply --archive for actual displacement, candidate-local window sensitivity
and the hash of each BVH. The portable proof needs only the recorded bands.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__:
    from . import check_gait as cg
else:
    import check_gait as cg

NAME = "run-gait-speed"
RATES = (1.5, 2.0, 2.5, 3.0)
SHIFTS = {"short": 3, "main": 6, "wide": 9, "path": 6}


def intervals(x, cuts):
    # Count both ends where two true samples touch at a discontinuity.
    left = x & ~np.r_[False, x[:-1]]
    right = x & ~np.r_[x[1:], False]
    for i in cuts:
        if i:
            left[i] = x[i]
            right[i - 1] = x[i - 1]
    return list(zip(np.flatnonzero(left).tolist(), (np.flatnonzero(right) + 1).tolist(), strict=True))


def long(x, cuts, dt=0.033333):
    out = np.zeros_like(x)
    for a, b in intervals(x, cuts):
        if (b - a) * dt >= 2:
            out[a:b] = True
    return out


def masks(joint, panels=None):
    if panels is None:
        panels = {}
    inputs = cg.table("run/spans")
    arms = {name: {} for name in cg.TAKES}
    for name in cg.TAKES:
        n = len(joint[name][0]["CJH"])
        valid = np.zeros(n, bool)
        for r in cg.matching(inputs, take=name):
            if r["reason"] != "quality":
                valid[int(r["start"]) : int(r["end"])] = True
        arms[name]["source"] = valid
    for suffix, keys in (
        ("", ("base", "M", "P", "MP", "E", "ME", "PE", "MPE", "net", "MPE_with_review")),
        ("-series", ("phase",)),
        ("-local", ("selected",)),
        ("-bounds", ("bounded",)),
        ("-air", ("air",)),
        ("-edge", ("anchor16",)),
        ("-rim", ("rim_guard",)),
        ("-tilt", ("relative",)),
        ("-pivot", ("moving", "moving_strict")),
    ):
        folder = cg.GAIT + suffix
        if folder not in panels:
            panels[folder] = cg.decode_panel(folder, joint)
        for name in cg.TAKES:
            for k in keys:
                arms[name][k] = np.frombuffer(panels[folder][name][k], dtype=np.uint8) > 0
    return arms


def band_map(joint):
    groups = {}
    rows = cg.table(NAME + "/bands")
    for name in cg.TAKES:
        for method in SHIFTS:
            bands = np.full(len(joint[name][0]["CJH"]), -2, int)
            for r in cg.matching(rows, take=name, method=method):
                a, b = int(r["start"]), int(r["end"])
                i = int(r["band"])
                cg.need(
                    -1 <= i <= 4 and 0 <= a < b <= len(bands) and (bands[a:b] == -2).all(),
                    "invalid band",
                )
                bands[a:b] = i
            cg.need((bands >= -1).all(), "missing band")
            groups[name, method] = bands
    return groups


def from_xy(p, active, cuts, dt, method):
    out = np.full(len(active), -1, int)
    radius = SHIFTS[method]
    for a, b in intervals(active, cuts):
        if b - a < 2:
            continue
        begin = np.maximum(np.arange(a, b) - radius, a)
        end = np.minimum(np.arange(a, b) + radius, b - 1)
        if method == "path":
            step = np.r_[0, np.hypot(*np.diff(p[a:b], axis=0).T)]
            s = np.cumsum(step)
            length = s[end - a] - s[begin - a]
        else:
            length = np.hypot(*(p[end] - p[begin]).T)
        speed = length / ((end - begin) * dt)
        out[a:b] = sum((speed >= v).astype(int) for v in RATES)
    return out


def verify(archive=None, joint=None, panels=None):
    meta = cg.provenance(NAME)
    if joint is None:
        joint = cg.decode()
    views = masks(joint, panels)
    bands = band_map(joint)
    specs = cg.table(NAME + "/by_take")
    cg.check_sums(specs, cg.table(NAME + "/summary"), ("method", "arm", "minimum"))
    lookup = cg.distinct(specs, ("take", "arm", "method", "minimum"))
    cg.need(len(lookup) == len(meta["arms"]) * 64, "incomplete speed matrix")
    bounds = []
    bouts = []
    gaps = []
    sources = cg.distinct(cg.table(NAME + "/sources"), ("take",))
    if archive:
        sys.path.insert(0, str(cg.ROOT.parents[1]))
        from motionclean.lafan import load, members

        cg.need(cg.digest(archive) == meta["archive_sha256"], "wrong archive")
        ix = members(archive)
    checked = 0
    for name in cg.TAKES:
        cuts = joint[name][1]
        source = sources[name,]
        valid = views[name]["source"]
        base = views[name]["base"]
        dt = float(source["dt"])
        cg.need(len(valid) == int(source["frames"]) and dt == 0.033333, "source span")
        if archive:
            m, _ = load(archive, ix[name])
            cg.need(m.sha256 == source["source"] and m.dt == dt, "changed take")
            p = m.xyz[:, m.names.index("Hips"), :2]
        old = long(base, cuts)
        for method in SHIFTS:
            band = bands[name, method]
            if archive:
                np.testing.assert_array_equal(from_xy(p, valid, cuts, dt, method), band)
            for k, x in views[name].items():
                mixed = long(x, cuts)
                if archive:
                    local = from_xy(p, x & valid, cuts, dt, method)
                for j, v in enumerate(RATES, 1):
                    fast = band >= j
                    y = x & fast
                    pieces = intervals(y, cuts)
                    eligible = long(fast, cuts)
                    before = long(base & fast, cuts)
                    after = long(y, cuts)
                    expected = lookup[name, k, method, str(v)]
                    values = dict(
                        inside=y.sum(),
                        samples=fast.sum(),
                        segments=len(pieces),
                        short=sum((b - a) * dt < 1 for a, b in pieces),
                        total_long=mixed.sum(),
                        in_long=(mixed & fast).sum(),
                        into_long=(fast & mixed & ~old).sum(),
                        out_long=(fast & old & ~mixed).sum(),
                        source_continuous=eligible.sum(),
                        surviving=(x & eligible).sum(),
                        continuous=after.sum(),
                        old_continuous=before.sum(),
                        continuous_clips=len(intervals(after, cuts)),
                        added=(after & ~before).sum(),
                        displaced=(before & ~after).sum(),
                        from_short=(after & ~before & base).sum(),
                        new_samples=(after & ~base).sum(),
                    )
                    if archive:
                        values["within_only"] = long(local >= j, cuts).sum()
                    for field, value in values.items():
                        cg.need(
                            int(expected[field]) == value, " ".join([name, k, method, str(v), field])
                        )
                    checked += 1
                    if (
                        method != "main"
                        or v != 2
                        or k not in {"source", "base", "P", "MPE", "moving", "moving_strict"}
                    ):
                        continue
                    for a, b in intervals(after, cuts):
                        bounds.append((name, k, a, b, b - a))
                    for a, b in intervals(eligible, cuts):
                        inside = [(u, z) for u, z in pieces if u >= a and z <= b]
                        bouts.append(
                            (name, k, a, b, b - a, int(x[a:b].sum()), len(inside), int(after[a:b].sum()))
                        )
                        if k in ("moving", "moving_strict"):
                            for (i, u), (z, h) in zip(inside, inside[1:]):
                                if z > u:
                                    gaps.append((name, k, u, z, z - u, u - i, h - z))
    for dataset, records, fields in (
        ("sustained", bounds, ()),
        ("bouts", bouts, ("kept", "segments", "continuous")),
        ("gaps", gaps, ("left", "right")),
    ):
        rows = cg.table(NAME + "/" + dataset)
        result = [
            (r["take"], r["arm"], *(int(r[f]) for f in ("start", "end", "frames", *fields)))
            for r in rows
        ]
        cg.need(sorted(result) == sorted(records), "mismatched " + dataset)
    for r in cg.table(NAME + "/evidence"):
        issues = [(int(x[r["issue"]]), int(x["frames"])) for x in rows if x["arm"] == r["arm"]]
        values = [
            len(issues),
            sum(a > 0 for a, b in issues),
            sum(a == b for a, b in issues),
            sum(a for a, b in issues),
        ]
        cg.need(
            values == [int(r[k]) for k in ("total", "touched", "all_samples", "samples")],
            "speed evidence",
        )
    return dict(
        tables=checked,
        displacement_recomputed=bool(archive),
        internal_gaps=len(gaps),
        bouts=len(bouts),
        long_spans=len(bounds),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.archive), indent=2))
