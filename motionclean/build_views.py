"""Reversible, half-open source indexes. No file in this module writes a trajectory."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from .core import count, edge_mask, interval, ranges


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
    for a, b in ranges(mask, f["frame"], f["time"], float(f["dt"]), f.get("cut_edges")):
        z = f["plane"][a:b]
        cuts = np.flatnonzero(~np.isclose(z[1:], z[:-1], equal_nan=True, rtol=0, atol=1e-9)) + 1
        edges = np.r_[a, a + cuts, b]
        for i, j in zip(edges, edges[1:]):
            yield int(i), int(j)


def flat_mask(f):
    """Explicitly screen asset conflicts. Low-risk unknowns remain review-only candidates."""
    return (
        (f["support"] == 2)
        & (f["terrain"] == 1)
        & np.isfinite(f["plane"])
        & (f["interaction_bits"] == 0)
        & ~np.asarray(f.get("asset_review", False), bool)
        & ~np.asarray(f.get("policy_review", False), bool)
    )


def center_mask(f, selected, windows=None, *, constant_plane=False):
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
        ids = windows.centers(a, b)
        if ids:
            out[slice(*ids)] = True
    return out


def build_views(meta, f, windows=None, context_s=2.0, b_only=None):
    """Candidates allow unmeasured loads only as a documented review dependency."""
    dt = float(f["dt"])
    windows = windows or Windows.from_seconds(dt)
    result = []

    def emit(view, a, b, *, offset=0.0, core=None, reason=None, trainable_center=True, cache=None):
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
                source_span=[start, end],
                interaction_unknown_frames=None
                if cache is None or "interaction_observed" not in cache
                else int(
                    (~cache["interaction_observed"][a:b] & (cache["interaction_bits"][a:b] == 0)).sum()
                ),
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
    flat = flat_mask(f)
    cuts = edge_mask(f["frame"], f.get("cut_edges"))
    control = b_only if b_only is not None else f
    if not np.array_equal(control["frame"], f["frame"]) or not np.array_equal(
        control["time"], f["time"]
    ):
        raise ValueError("unpaired B-only denominator")
    bflat = flat_mask(control)
    if b_only is None and (cuts.any() or (f["quality"] == 2).any()):
        # A segmented result cannot reconstruct a B-only control. The pipeline reruns it.
        bflat[:] = False
    for label, selected in [("minimum", valid), ("quality_pool", reliable)]:
        for a, b in ranges(selected, f["frame"], f["time"], dt, cuts if label != "minimum" else None):
            emit(label, a, b)
    for label, selected, cache in [
        ("flat_candidate", reliable & flat, f),
        ("b_only", valid & bflat, control),
    ]:
        for a, b in _level_ranges(selected, cache):
            emit(
                label,
                a,
                b,
                offset=-float(cache["plane"][a]),
                reason="unverified_contact_and_load",
                cache=cache,
            )
    radius = int(np.ceil(context_s / dt))
    for label, signal in (
        ("hoi_candidate", (f["interaction_bits"] != 0) | f.get("hoi_proposal", False)),
        ("terrain_candidate", np.isin(f["terrain"], [2, 3]) | f.get("terrain_proposal", False)),
    ):
        # Keep complete transitions. Diagnostic context may include A-uncertain samples,
        # never a corrupt frame or gap. Supply the core separately.
        for a, b in ranges(valid & (f["quality"] != 2), f["frame"], f["time"], dt, cuts):
            for i, j in ranges(signal[a:b]):
                left, right = a + i, a + j
                emit(
                    label,
                    max(a, left - radius),
                    min(b, right + radius),
                    core=interval(f["frame"], left, right),
                    reason="scene_assets_required",
                    trainable_center=False,
                    cache=f,
                )
    review = (
        valid
        & (f["quality"] != 2)
        & (
            (f["quality"] == 1)
            | (f["support"] == 1)
            | f["conflict"]
            | f.get("asset_review", False)
            | f.get("policy_review", False)
        )
    )
    for a, b in ranges(review, f["frame"], f["time"], dt, cuts):
        emit("review", a, b, reason="ambiguous_evidence", trainable_center=False)
    validate_indexes(result, [meta], f, control)
    return result


def unique_seconds(records, centers=False):
    by_take = defaultdict(list)
    for r in records:
        a, b = (r["center_start"], r["center_end"]) if centers else (r["start"], r["end"])
        if a is not None:
            by_take[(r["source"], r["parent_take"], r["dt"])].append((a, b))
    return sum(count(x) * dt for (_, _, dt), x in by_take.items())


def validate_indexes(records, inventory, cache=None, b_only=None):
    groups = {}
    lookup = {(m["source"], m["take"]): m for m in inventory}
    for m in inventory:
        parent = (m["source"], m["parent_take"])
        if groups.setdefault(parent, m["split"]) != m["split"]:
            raise ValueError("split leakage")
    if cache is not None:
        if len(inventory) != 1:
            raise ValueError("validate one source mask at a time")
        q = cache["quality"]
        valid = cache["valid"]
        allowed = {
            "quality_pool": valid & (q == 0),
            "minimum": valid,
            "flat_candidate": valid & (q == 0) & flat_mask(cache),
            "b_only": valid & flat_mask(b_only if b_only is not None else cache),
        }
        frames = cache["frame"]
        cuts = edge_mask(frames, cache.get("cut_edges"))
        bcuts = edge_mask(frames, b_only.get("cut_edges")) if b_only is not None else cuts
        gaps = (
            (np.diff(frames) != 1)
            | (np.diff(cache["time"]) <= 0)
            | (np.diff(cache["time"]) > 1.5 * float(cache["dt"]))
        )
    for r in records:
        m = lookup[(r["source"], r["take"])]
        if any(m[k] != r[k] for k in ("sha256", "split", "parent_take", "dt")):
            raise ValueError("stale reference")
        lo, hi = m["frame_range"]
        if not lo <= r["start"] < r["end"] <= hi:
            raise ValueError("out of bounds")
        left, right = r.get("source_span", (lo, hi))
        if not left <= r["start"] < r["end"] <= right or (
            r["core"] is not None and not r["start"] <= r["core"][0] < r["core"][1] <= r["end"]
        ):
            raise ValueError("invalid source span or core")
        if cache is not None:
            a, b = np.searchsorted(frames, [r["start"], r["end"]])
            mask = allowed.get(r["view"])
            if mask is None:
                mask = valid & (q != 2)
            if (
                b - a != r["end"] - r["start"]
                or not mask[a:b].all()
                or gaps[a : b - 1].any()
                or (r["view"] not in ("minimum", "b_only") and cuts[a + 1 : b].any())
                or (r["view"] == "b_only" and bcuts[a + 1 : b].any())
            ):
                raise ValueError("crosses a cut, gap or ineligible frame")
            if r["view"] in {"flat_candidate", "b_only"}:
                src = b_only if r["view"] == "b_only" and b_only is not None else cache
                if not np.allclose(src["plane"][a:b], -r["translation_z_m"], rtol=0, atol=1e-9):
                    raise ValueError("not a constant source level")
        w = Windows(**r["windows"])
        center = (
            w.centers(r["start"], r["end"])
            if r["view"] in ("minimum", "quality_pool", "flat_candidate", "b_only")
            else None
        )
        if (r["center_start"], r["center_end"]) != (center or (None, None)):
            raise ValueError("dependency window crosses a cut")
        if r["inverse_z_m"] != -r["translation_z_m"] or r["authority"] != "review":
            raise ValueError("irreversible or unapproved")
    return True
