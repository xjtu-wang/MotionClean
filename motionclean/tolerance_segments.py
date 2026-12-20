"""Evaluate a fixed gap proposal against a common force solution for each merged segment.

The input intervals are evaluation records. All positions are original-frame
indices, including intervals shorter than any training context. A failed
experiment can only withdraw the proposed addition, never an old sample.
"""

import json
from pathlib import Path

import numpy as np

from .core import ranges
from .gait_tolerance import ANCHOR

PARENTS = ("guard", "practical", "practical_relaxed", "practical_wide", "none")
BUDGETS = (3, 4, 5, 6, 8, 10)


def read(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def cuts(row):
    out = np.zeros(row["n"], bool)
    out[row["cuts"]] = True
    return out


def mask(row, name):
    out = np.zeros(row["n"], bool)
    edge = cuts(row)
    for i, j, *_ in row["spans"][name] if name in row["spans"] else row[name]:
        if not (0 <= i < j <= len(out)) or out[i:j].any():
            raise ValueError(f"invalid interval {name} {i}..{j}")
        if name in row["spans"] and edge[i + 1 : j].any():
            raise ValueError(f"cut inside {name} {i}..{j}")
        out[i:j] = True
    return out


def witnesses(results, panel, model="material"):
    """Build an exact interval lookup. Excluded cases never count as solutions."""
    out = {}
    fields = ("lo", "hi") if panel == "gap" else ("start", "end")
    for item in results:
        if item["panel"] != panel or item["model"] not in ("excluded", model):
            continue
        i, j = (item[k] for k in fields)
        key = item["take"], i, j
        if key in out:
            raise ValueError(f"duplicate force result {key}")
        if item["model"] == "excluded":
            out[key] = np.inf
            continue
        lo, ref, upper = (item[k] for k in ("mix_mm", "ref_mm", "upper_mm"))
        if not (0 <= lo <= ref + 1.0e-5 and ref <= upper + 1.0e-5 and np.isfinite(upper)):
            raise ValueError(f"invalid bounds {key}")
        out[key] = upper
    return out


def tests(row, parent, budget, local, whole=None):
    """A complete, common witness is required for every newly joined block.

    In the first pass (whole=None), return the padded gap decisions only.
    Access missing keys strictly so a partial run cannot silently qualify.
    """
    original, proposal = mask(row, ANCHOR), mask(row, parent)
    edge = cuts(row)
    if (original & ~proposal).any() or not np.isfinite(budget) or budget < 0:
        raise ValueError("non-additive candidate or invalid budget")
    out = original.copy()
    for i, j in ranges(proposal & ~original, cut_edges=edge):
        if i == 0 or j == len(out) or edge[i] or edge[j] or not (original[i - 1] and original[j]):
            raise ValueError(f"partial proposal {i}..{j}")
        if 0 <= local[row["take"], i, j] <= budget:
            out[i:j] = True
    if whole is not None:
        for i, j in ranges(out, cut_edges=edge):
            if not original[i:j].all() and not 0 <= whole[row["take"], i, j] <= budget:
                out[i:j] = original[i:j]
    return out


def requests(raw, gap_results):
    """Unique physical spans to solve. Duration and speed never affect selection."""
    local = witnesses(gap_results, "gap")
    requests = {}
    for r in raw:
        if r["family"] != "run":
            continue
        old = mask(r, ANCHOR)
        edge = cuts(r)
        spans = set()
        for layer in PARENTS:
            for budget in BUDGETS:
                candidate = tests(r, layer, budget, local)
                for a, b in ranges(candidate, cut_edges=edge):
                    if not old[a:b].all():
                        spans.add((int(a), int(b)))
        if r["take"] in requests:
            raise ValueError("duplicate recording")
        requests[r["take"]] = dict(sha256=r["sha256"], n=r["n"], intervals=sorted(spans))
    return requests


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("gaps", type=Path)
    args = p.parse_args()
    print(json.dumps(requests(read(args.raw), read(args.gaps))))


def bridge_windows(raw):
    """Fixed two-second windows centered at proposed joins, or at old long clips."""
    from collections import defaultdict

    seen = defaultdict(list)
    for r in raw:
        if r["family"] != "run":
            continue
        base, edge = mask(r, ANCHOR), cuts(r)
        for parent in (ANCHOR, "guard", "practical", "practical_relaxed", "practical_wide"):
            for lo, hi, _ in r["spans"][parent]:
                if hi - lo < 61:
                    continue
                gaps = ranges(~base[lo:hi], cut_edges=edge[lo:hi])
                points = [(lo + hi) // 2] if parent == ANCHOR else [lo + (i + j) // 2 for i, j in gaps]
                for center in points:
                    a = int(min(max(center - 30, lo), hi - 61))
                    seen[(r["take"], a)].append(parent)
    return seen


def strict_mask(r, strict):
    edge = cuts(r)
    out = np.zeros(r["n"], bool)
    for item in strict:
        if item["scope"] != "mixed" or item["take"] != r["take"]:
            continue
        i, j = int(item["start"]), int(item["end"])
        if (
            item["sha256"] != r["sha256"]
            or item["arm"] != "cycle_all"
            or not 0 <= i < j <= len(out)
            or out[i:j].any()
            or edge[i + 1 : j].any()
        ):
            raise ValueError("unexpected strict reference")
        out[i:j] = True
    if (out & ~mask(r, ANCHOR)).any():
        raise ValueError("source decisions differ")
    return out


def complete_clips(raw, strict, gaps, merged):
    """All maximal intervals meeting either length report. Deduplicate across arms."""
    from collections import defaultdict

    seen = defaultdict(list)
    local = witnesses(gaps, "gap")
    whole = witnesses(merged, "merged")
    for r in raw:
        if r["family"] != "run":
            continue
        edge, band = cuts(r), mask(r, "fast")
        choices = dict(cycle_all=strict_mask(r, strict))
        for parent in ("original", ANCHOR, *PARENTS[:-1]):
            choices[parent] = mask(r, parent)
            if parent in PARENTS:
                choices[parent + "_solved5"] = tests(r, parent, 5, local, whole)
        for label, y in choices.items():
            for scope, active in (("mixed", y), ("sustained", y & band)):
                for i, j in ranges(active, cut_edges=edge):
                    if (j - i) * r["dt"] >= 2 - 1.0e-9:
                        seen[r["take"], int(i), int(j)].append((scope, label))
    return seen


def selection(keys):
    out = {}
    for k in sorted(keys):
        out.setdefault(k[0], []).append(k[1] if len(k) == 2 else list(k[1:]))
    return out


if __name__ == "__main__":
    main()
