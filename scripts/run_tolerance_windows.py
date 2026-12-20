"""Bound the COM correction on complete, pre-scheduled G1 tracking windows.

This solver never selects clean frames. A source cut or a quality review inside a
window is a reason to skip the whole-window inference, not a contact sample.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from motionclean.gait_bank import check
from motionclean.gait_certificate import available
from motionclean.gait_feasibility import calendars
from motionclean.gait_moments import solve
from motionclean.gait_replay import evidence
from motionclean.gait_timing import brackets
from motionclean.inventory import load_arrays
from motionclean.lafan import load, members
from motionclean.run_flight import trace

HISTORY = ((1378, 1620), (2181, 3083), (3447, 3688), (5515, 5757))


def compute(item):
    item, tracks, dt, state = item
    subdiv = 4 if item["panel"] == "history" else 2
    c = solve(
        tracks,
        dt,
        brackets(state, 1.0),
        facets=8 if subdiv == 2 else 16,
        refine=subdiv,
        fixed_lower=True,
    )
    return {
        **item,
        "mix_mm": np.floor(c.lower * 1e9) / 1e6,
        "ref_mm": np.floor(c.reference * 1e9) / 1e6,
        "upper_mm": np.ceil(c.upper * 1e9) / 1e6,
        "residual": c.residual,
    }


def proposals(path, folder, row, tracks, cuts, dt):
    from motionclean.core import ranges
    from motionclean.gait_replay import reconstruct
    from motionclean.gait_tolerance import Review, variants
    from motionclean.run_gait_report import long_mask

    t, _, d, _, _ = reconstruct((path, folder, "raw", row, "end"))
    review = Review(t, d)
    masks = variants(review)
    np.testing.assert_array_equal(cuts, t.cuts)
    np.testing.assert_allclose(t.com, tracks[0], atol=1e-9, rtol=0)
    reach = round(0.1 / dt)
    for lo, hi in ranges(masks["ceiling"] & ~review.current, cut_edges=cuts):
        # A common, symmetric context, even where a change concerns only a single pose.
        # No equation can cross a source cut, another plane or an invalid pose.
        a, b = max(0, lo - reach), min(len(t.keep), hi + reach)
        yield dict(panel="gap", start=a, end=b, lo=lo, hi=hi)
    spans = {}
    for key in ("incomplete", "guard", "direction", "practical", "none"):
        if key not in masks:
            continue
        for a, b in ranges(long_mask(masks[key], cuts, dt), cut_edges=cuts):
            spans.setdefault((a, b), []).append(key)
    for (a, b), arms in spans.items():
        yield dict(panel="clip", start=a, end=b, arms=arms)


def inputs(path, root, gaps=False, groups=None):
    matched = set()
    folder = root / "run-gait-bank-raw-r1"
    for row in check(folder)[1]:
        meta = row["info"][0]
        if meta["family"] != "run":
            continue
        name = meta["take"]
        m, _ = load(path, members(path)[name])
        if m.sha256 != meta["sha256"]:
            raise ValueError(name)
        parts, _, _ = evidence(path, folder, "raw", row)
        t = parts[0]
        tracks = available(parts, path, name)
        full = trace(m, load_arrays(root / "bridge-r1" / "masks" / (name + ".npz")))
        for key in ("contact", "cuts", "side"):
            np.testing.assert_array_equal(getattr(t, key), getattr(full, key))
        options = calendars(full)
        if groups is not None:
            rec = groups[name]
            matched.add(name)
            if rec["sha256"] != m.sha256 or rec["n"] != len(m.frames):
                raise ValueError("request does not match the source")
            schedule = []
            for a, b in rec["intervals"]:
                if not 0 <= a < b <= len(m.frames) or b - a < 3:
                    raise ValueError((a, b))
                schedule.append(dict(panel="merged", start=a, end=b))
        elif gaps:
            schedule = proposals(path, folder, row, tracks, t.cuts, m.dt)
        else:
            schedule = [
                dict(panel="benchmark", start=a, end=a + 121) for a in range(0, len(m.frames) - 120, 120)
            ]
            if name == "run1_subject2":
                schedule.extend(dict(panel="history", start=a, end=b) for a, b in HISTORY)
        for sample in schedule:
            a, b = sample["start"], sample["end"]
            x = tracks[:, a:b]
            flags = dict(
                cut=int(t.cuts[a + 1 : b].sum()),
                blocked=int(((t.f["quality"][a:b] != 0) | ~t.f["valid"][a:b]).sum()),
                unknown=int((~np.isfinite(t.f["plane"][a:b]) | ~np.isfinite(x).all((0, 2))).sum()),
            )
            rec = dict(**sample, take=name, **flags)
            if any(flags.values()):
                print(json.dumps({**rec, "model": "excluded"}), flush=True)
                continue
            for key in ("material",) if groups is not None else ("point_neighbor", "material", "near"):
                state = options[key][0][a:b]
                yield {**rec, "model": key, "possible": int(state.sum())}, x, m.dt, state
    if groups is not None and matched != set(groups):
        raise ValueError("unmatched recording")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--gaps", action="store_true")
    mode.add_argument("--groups", type=Path, help="output of motionclean.tolerance_segments")
    args = p.parse_args()
    groups = json.loads(args.groups.read_text()) if args.groups is not None else None
    items = list(inputs(args.archive, args.root, args.gaps, groups))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(compute, items):
            print(json.dumps(r, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
