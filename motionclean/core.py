"""Half-open indexes. Array offsets never substitute for source frame numbers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def native(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


def encode(obj, pretty=False):
    return json.dumps(
        obj,
        default=native,
        ensure_ascii=False,
        indent=2 if pretty else None,
        sort_keys=True,
        allow_nan=False,
    )


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = encode(obj, True)
    with path.open("x", encoding="utf8") as f:
        f.write(payload + "\n")


def lines(path, records):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as f:
        for row in records:
            f.write(encode(row) + "\n")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def rows(path):
    with Path(path).open(encoding="utf8") as f:
        yield from (json.loads(line) for line in f if line.strip())


def edge_mask(frames, cut_edges):
    """Convert source IDs to a boolean vector. True at j means break BEFORE sample j."""
    if cut_edges is None:
        return np.zeros(len(frames), bool)
    ids = np.asarray(cut_edges)
    if ids.dtype.kind == "b":
        if ids.shape != (len(frames),):
            raise ValueError("wrong edge mask length")
        return ids
    if ids.ndim != 1 or (len(ids) and ids.dtype.kind not in "iu"):
        raise ValueError("cut edges must be integer source IDs")
    out = np.isin(frames, ids)
    if out.sum() != len(np.unique(ids)):
        raise ValueError("edge is outside the source timeline")
    return out


def ranges(mask, frames=None, time=None, dt=None, cut_edges=None):
    """Array slices split on missing IDs, clock gaps or explicit source boundaries."""
    mask = np.asarray(mask, dtype=bool)
    if not len(mask):
        return
    cuts = mask[1:] != mask[:-1]
    if frames is not None:
        cuts |= np.diff(frames) != 1
    if cut_edges is not None:
        index = np.arange(len(mask)) if frames is None else frames
        cuts |= edge_mask(index, cut_edges)[1:]
    if time is not None:
        diff = np.diff(time)
        cuts |= (diff <= 0) | ~np.isfinite(diff) | (diff > 1.5 * dt)
    edges = np.r_[0, np.flatnonzero(cuts) + 1, len(mask)]
    for a, b in zip(edges[:-1], edges[1:]):
        if mask[a]:
            yield int(a), int(b)


def interval(frames, a, b):
    return int(frames[a]), int(frames[b - 1]) + 1


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if b < a:
            raise ValueError("negative duration")
        if a == b:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def count(intervals):
    return sum(b - a for a, b in union(intervals))


def summary(x, time=None):
    x = np.asarray(x, float)
    valid = np.isfinite(x)
    if not valid.any():
        return dict(n=0, median=None, p95=None, worst=None, worst_s=None)
    best = np.unravel_index(np.argmax(np.where(valid, x, -np.inf)), x.shape)
    med, p95 = np.quantile(x[valid], [0.5, 0.95])
    return dict(
        n=int(valid.sum()),
        median=float(med),
        p95=float(p95),
        worst=float(x[best]),
        worst_s=None if time is None else float(time[best[0]]),
    )


def stable_seed(key, seed=0):
    return int(hashlib.sha256(f"{seed}/{key}".encode()).hexdigest()[:12], 16)
