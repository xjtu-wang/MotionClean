"""Reversible, half-open source indexes. No file in this module writes a trajectory."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from .core import count, interval, ranges


@dataclass(frozen=True)
class Windows:
    history: int = 30
    future: int = 60
    derivative: int = 12

    def __post_init__(self):
        if min(self.history, self.future, self.derivative) < 0:
            raise ValueError("negative dependency")

    @classmethod
    def from_seconds(cls, dt, history=0.25, future=0.50, derivative=0.12):
        return cls(*(int(np.ceil(v / dt - 1e-9)) for v in (history, future, derivative)))

    def centers(self, a, b):
        left = a + self.history + self.derivative
        right = b - self.future - self.derivative
        return (left, right) if left < right else None


def _level_ranges(mask, f):
    for a, b in ranges(mask, f["frame"], f["time"], float(f["dt"])):
        z = f["plane"][a:b]
        cuts = np.flatnonzero(~np.isclose(z[1:], z[:-1], equal_nan=True, rtol=0, atol=1e-9)) + 1
        edges = np.r_[a, a + cuts, b]
        for i, j in zip(edges, edges[1:]):
            yield int(i), int(j)


def build_views(meta, f, windows=None, context_s=2.0, b_only=None):
    """Candidates allow unmeasured loads only as a documented review dependency."""
    dt = float(f["dt"])
    windows = windows or Windows.from_seconds(dt)
    result = []

    def emit(view, a, b, *, offset=0.0, core=None, reason=None, trainable_center=True):
        start, end = interval(f["frame"], a, b)
        centers = windows.centers(start, end) if trainable_center else None
        result.append(
            dict(
                source=meta["source"],
                take=meta["take"],
                parent_take=meta["parent_take"],
                actor=meta["actor"],
                split=meta["split"],
                family=meta["family"],
                difficulty=meta["difficulty"],
                sha256=meta["sha256"],
                dt=dt,
                view=view,
                start=start,
                end=end,
                t_start_s=float(f["time"][a]),
                t_end_s=float(f["time"][b - 1] + dt),
                center_start=None if not centers else centers[0],
                center_end=None if not centers else centers[1],
                windows=asdict(windows),
                guard=[windows.derivative, windows.derivative],
                core=core,
                translation_z_m=offset,
                inverse_z_m=-offset,
                status="candidate" if centers or not trainable_center else "context_only",
                authority="review",
                reason=reason,
            )
        )

    valid = f["valid"]
    reliable = valid & (f["quality"] == 0)
    flat = (
        (f["support"] == 2)
        & (f["terrain"] == 1)
        & (f["interaction_bits"] == 0)
        & np.isfinite(f["plane"])
    )
    control = b_only if b_only is not None else f
    if not np.array_equal(control["frame"], f["frame"]):
        raise ValueError("unpaired B-only denominator")
    bflat = (
        (control["support"] == 2)
        & (control["terrain"] == 1)
        & (control["interaction_bits"] == 0)
        & np.isfinite(control["plane"])
    )
    for label, selected in [("minimum", valid), ("quality_pool", reliable)]:
        for a, b in ranges(selected, f["frame"], f["time"], dt):
            emit(label, a, b)
    for label, selected, cache in [
        ("flat_candidate", reliable & flat, f),
        ("b_only", valid & bflat, control),
    ]:
        for a, b in _level_ranges(selected, cache):
            emit(label, a, b, offset=-float(cache["plane"][a]), reason="unverified_contact_and_load")
    radius = int(np.ceil(context_s / dt))
    for label, signal in (
        ("hoi_candidate", f["interaction_bits"] != 0),
        ("terrain_candidate", np.isin(f["terrain"], [2, 3])),
    ):
        # Keep complete transitions. Diagnostic context may include A-uncertain samples,
        # never a corrupt frame or gap. Supply the core separately.
        for a, b in ranges(valid & (f["quality"] != 2), f["frame"], f["time"], dt):
            hits = np.flatnonzero(signal[a:b]) + a
            if not len(hits):
                continue
            left, right = int(hits[0]), int(hits[-1] + 1)
            emit(
                label,
                max(a, left - radius),
                min(b, right + radius),
                core=interval(f["frame"], left, right),
                reason="scene_assets_required",
                trainable_center=False,
            )
    review = valid & ((f["quality"] == 1) | (f["support"] == 1) | f["conflict"])
    for a, b in ranges(review, f["frame"], f["time"], dt):
        emit("review", a, b, reason="ambiguous_evidence", trainable_center=False)
    return result


def unique_seconds(records, centers=False):
    by_take = defaultdict(list)
    for r in records:
        a, b = (r["center_start"], r["center_end"]) if centers else (r["start"], r["end"])
        if a is not None:
            by_take[(r["source"], r["parent_take"], r["dt"])].append((a, b))
    return sum(count(x) * dt for (_, _, dt), x in by_take.items())


def validate_indexes(records, inventory):
    groups = {}
    lookup = {(m["source"], m["take"]): m for m in inventory}
    for m in inventory:
        parent = (m["source"], m["parent_take"])
        if groups.setdefault(parent, m["split"]) != m["split"]:
            raise ValueError("split leakage")
    for r in records:
        m = lookup[(r["source"], r["take"])]
        if any(m[k] != r[k] for k in ("sha256", "split", "parent_take", "dt")):
            raise ValueError("stale reference")
        lo, hi = m["frame_range"]
        if not lo <= r["start"] < r["end"] <= hi:
            raise ValueError("out of bounds")
        w = Windows(**r["windows"])
        if r["center_start"] is not None and (r["center_start"], r["center_end"]) != w.centers(
            r["start"], r["end"]
        ):
            raise ValueError("dependency window crosses a cut")
        if r["inverse_z_m"] != -r["translation_z_m"] or r["authority"] != "review":
            raise ValueError("irreversible or unapproved")
    return True
