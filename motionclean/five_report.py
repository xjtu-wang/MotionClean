"""Generate original-frame candidate intervals. python -m motionclean.five_report lafan1.zip new_directory"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .core import ranges
from .five_rules import classify, sample
from .lafan import identity, load, members


def analyze(inputs, sha):
    d, e, f, old, c = inputs
    y, edges, hard = classify(d, e, f)
    hints = {
        **f,
        "low_knee": d["low_knee"],
        "low_pelvis": d["low_pelvis"],
        "nonfoot": d["side"] == 4,
        "unknown": ~np.isfinite(d["plane"]) | (d["terrain"] == 0),
        "scene": d["v4_review"],
        "asset": d["asset_review"],
    }
    return dict(
        old=old,
        c=c,
        y=y,
        edges=edges,
        dt=d["dt"],
        sha=sha,
        **hard,
        **{"hint_" + name: mask & y for name, mask in hints.items()},
    )


def process(job):
    archive, key, member = job
    m = load(archive, member)[0]
    return key, analyze(sample(m), m.sha256)


def save(path, name, header, rows):
    with (path / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as h:
        w = csv.writer(h)
        w.writerow(header.split())
        w.writerows(rows)


def report(out, records):
    from .five_rules import RULES

    windows = []
    scores = []
    tags = []
    events = []
    for key, r in records.items():
        dt = float(r["dt"])
        if not np.array_equal(~r["y"], np.logical_or.reduce([r[n] for n in RULES])):
            raise ValueError(key)
        for a, b in ranges(r["y"], cut_edges=r["edges"]):
            windows.append([key, a, b, (b - a) * dt, int((~r["old"][a:b]).sum()), r["sha"]])
        for n in [*RULES, "edges"] + [n for n in r if n.startswith("hint_")]:
            tags.extend([key, n, a, b] for a, b in ranges(r[n], cut_edges=r["edges"]))
        for n, mask in [("added", r["y"] & ~r["old"]), ("lost", r["old"] & ~r["y"])]:
            for a, b in ranges(mask, cut_edges=r["edges"]):
                reasons = [
                    t
                    for t in r
                    if (t.startswith("hint_") if n == "added" else t in RULES) and r[t][a:b].any()
                ]
                events.append([key, n, a, b, b - a, " ".join(reasons)])
    for group in ["all"] + sorted({identity(k)[0] for k in records}):
        data = [v for k, v in records.items() if group == "all" or identity(k)[0] == group]
        total = sum(len(v["y"]) for v in data)
        for label, y, edge, other in [("650", "old", "c", "y"), ("five", "y", "edges", "old")]:
            sizes = np.array(
                [(b - a) * float(v["dt"]) for v in data for a, b in ranges(v[y], cut_edges=v[edge])]
            )
            kept = sum(v[y].sum() for v in data)
            scores.append(
                [
                    group,
                    label,
                    len(data),
                    total,
                    kept,
                    round(100 * kept / total, 3),
                    len(sizes),
                    sum(sizes < 1),
                    sum(sizes >= 2),
                    *[
                        round(z, 3)
                        for z in [
                            sizes.sum(),
                            sizes[sizes >= 2].sum(),
                            sizes[sizes >= 10].sum(),
                            sizes.mean(),
                            np.median(sizes),
                            sizes.max(),
                        ]
                    ],
                    sum((v[y] & ~v[other]).sum() for v in data),
                    sum(v[y].all() and not v[edge][1:].any() for v in data),
                ]
            )
    save(
        out,
        "family",
        "类别 版本 录制 原始帧 保留帧 保留率% 片段 不足1秒 至少2秒 保留秒 长片秒 至少10秒总秒数 均长秒 中位秒 最长秒 本版独有帧 整条通过",
        scores,
    )
    save(out, "intervals", "take start end_exclusive seconds added source_sha256", windows)
    save(out, "changes", "take change start end_exclusive frames flags", events)
    save(out, "flags", "take flag start end_exclusive", tags)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(a.workers) as pool:
        records = dict(pool.map(process, [(a.archive, k, m) for k, m in members(a.archive).items()]))
    report(a.out, records)


if __name__ == "__main__":
    main()
