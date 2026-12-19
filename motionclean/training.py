"""Optional training diagnostics. Each half-open source span is a separate clip.

No clean interval or status is changed by these downstream views. A row with no
eligible start still goes into the output so that its cost can be audited.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .build_views import _level_ranges
from .core import count, digest, lines, ranges, rows, write

SAMPLED = frozenset(("minimum", "quality_pool", "b_only", "flat_candidate"))
MODES = ("strict", "past", "clamp", "return", "two_steps")


@dataclass(frozen=True)
class Windows:
    history: int = 30
    future: int = 60
    derivative: int = 12

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in (self.history, self.future, self.derivative)):
            raise ValueError("invalid or negative dependency")

    @classmethod
    def from_seconds(cls, dt, history=0.25, future=0.50, derivative=0.12):
        if (
            not np.isfinite(dt)
            or dt <= 0
            or any(not np.isfinite(x) or x < 0 for x in (history, future, derivative))
        ):
            raise ValueError("invalid seconds")
        return cls(*(int(np.ceil(v / dt - 1e-9)) for v in (history, future, derivative)))

    def centers(self, a, b):
        left = a + self.history + self.derivative
        right = b - self.future - self.derivative
        return (left, right) if left < right else None


def starts(a, b, windows, mode="strict"):
    """Unique accessible source indices, not a model of bin probabilities or training success."""
    if b <= a or mode not in MODES:
        raise ValueError("invalid clip or mode")
    if mode == "strict":
        return windows.centers(a, b)
    if mode == "past":
        return Windows(windows.history, 0, windows.derivative).centers(a, b)
    if mode == "clamp":
        return a, b
    if mode == "return":
        # A tiny clip has only its start after max(clip_start, min(i, clip_last-2)).
        return a, max(a + 1, b - 2)
    return (a, b - 2) if b - a >= 3 else None


def source_reads(a, b, i, windows, mode="strict", *, reset_at=None):
    """Source dependency IDs within this clip. Indices include the current sample.

    The strict test requires a derivative halo. The clip modes assume derivatives
    were evaluated inside the clip and backfill history from the same episode.
    """
    allowed = starts(a, b, windows, mode)
    if not allowed or not allowed[0] <= i < allowed[1]:
        raise ValueError("ineligible sample")
    if mode in ("strict", "past"):
        if reset_at is not None:
            raise ValueError("strict replay requires full history")
        d = windows.derivative
        f = windows.future if mode == "strict" else 0
        return np.arange(i - windows.history - d, i + f + d + 1)
    reset_at = a if reset_at is None else reset_at
    if not a <= reset_at <= i:
        raise ValueError("reset outside this clip or after this frame")
    return np.clip(np.arange(i - windows.history, i + windows.future + 1), reset_at, b - 1)


def center_mask(f, selected, windows=None, *, constant_plane=False, mode="strict"):
    """Source-aligned unique sample centers for an arbitrary frame mask."""
    dt = float(f["dt"])
    windows = windows or Windows.from_seconds(dt)
    out = np.zeros(len(f["frame"]), bool)
    pieces = (
        _level_ranges(selected, f)
        if constant_plane
        else ranges(selected, f["frame"], f["time"], dt, f.get("cut_edges"))
    )
    for a, b in pieces:
        ids = starts(a, b, windows, mode)
        if ids:
            out[slice(*ids)] = True
    return out


def adapt(views, windows=None, *, mode="strict"):
    """Project the requested sampler onto existing source intervals without joining clips."""
    if mode not in MODES:
        raise ValueError("unknown sampling mode")
    for row in views:
        w = windows or Windows.from_seconds(row["dt"])
        a, b = row["start"], row["end"]
        c = starts(a, b, w, mode) if row["view"] in SAMPLED else None
        yield dict(
            row,
            windows=asdict(w),
            center_start=c[0] if c else None,
            center_end=c[1] if c else None,
            sampling_mode=mode,
            shorter_than_three=(b - a < 3),
        )


def archival_views(views):
    """Only for exact comparison to checksummed v3 snapshots with inline strict windows."""
    for r in adapt(views):
        r.pop("sampling_mode")
        r.pop("shorter_than_three")
        r["guard"] = [r["windows"]["derivative"]] * 2
        if r["view"] in SAMPLED and r["center_start"] is None:
            r["status"] = "context_only"
        yield r


def center_seconds(records):
    by_take = defaultdict(list)
    for r in records:
        if r["center_start"] is not None:
            by_take[(r["source"], r["parent_take"], r["dt"])].append(
                (r["center_start"], r["center_end"])
            )
    return sum(count(spans) * dt for (_, _, dt), spans in by_take.items())


def export(source, out, mode="strict", history=0.25, future=0.50, derivative=0.12):
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=False)
    records = defaultdict(list)

    def generate():
        for row in rows(source):
            win = Windows.from_seconds(row["dt"], history, future, derivative)
            entry = next(adapt([row], win, mode=mode))
            if entry["view"] in SAMPLED:
                records[entry["view"]].append(entry)
            yield entry

    lines(dest / "starts.jsonl", generate())
    stat = {
        k: dict(
            intervals=len(group),
            without_start=sum(r["center_start"] is None for r in group),
            center_s=center_seconds(group),
            shorter_than_three=sum(r["shorter_than_three"] for r in group),
        )
        for k, group in records.items()
    }
    result = dict(
        source_sha256=digest(source),
        starts_sha256=digest(dest / "starts.jsonl"),
        mode=mode,
        requested_s=dict(history=history, future=future, derivative=derivative),
        views=stat,
        authority="diagnostic_only",
    )
    write(dest / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="clean views.jsonl")
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=MODES, default="strict")
    for key, value in [("history", 0.25), ("future", 0.5), ("derivative", 0.12)]:
        parser.add_argument("--" + key, type=float, default=value, help="seconds")
    print(export(**vars(parser.parse_args())))
