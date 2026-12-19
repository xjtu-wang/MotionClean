"""Fixed development-grid coverage and whole-clip sampling diagnostics.

This is a reconstruction of the documented measurements. No historical corpus,
exclusion manifest, optimizer weights, retargeting scores or blind outcomes enter
these functions. Every duration uses a source sample's nominal frame period.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .core import edge_mask, interval, ranges
from .ingest import basis

PARTS = ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
PAIR = {"wrists": (0, 1), "ankles": (2, 3)}
SCHEMA = "coverage-1"
UNKNOWN = {"", "unknown", "unspecified", "missing", "unlabeled"}


def _mask(values, n):
    mask = np.asarray(values)
    if mask.shape != (n,) or mask.dtype.kind != "b":
        raise ValueError("expected one boolean mask value per source frame")
    return mask


def _positions(m):
    """Anatomical forward/left/up, with the origin at the instantaneous hip midpoint."""
    human = {m.names[i]: i for i in m.human}

    def first(side, aliases):
        return next((human[side + s] for s in aliases if side + s in human), None)

    sides = ("Left", "Right")
    hips = [first(s, ("UpLeg", "Hip")) for s in sides]
    if None in hips:
        raise ValueError("missing hip landmarks")

    def offset(i):
        p = np.zeros(3)
        while i != m.root:
            p += m.nodes[i].offset
            i = m.nodes[i].parent
        return p

    up = basis(m.up)[2]
    left = offset(hips[0]) - offset(hips[1])
    left -= np.dot(left, up) * up
    width = np.linalg.norm(left)
    if width < 1e-8:
        raise ValueError("degenerate pelvis basis")
    left /= width
    axes = np.column_stack((np.cross(left, up), left, up))
    ids = [first(s, names) for names in (("Hand", "Wrist"), ("Foot", "Ankle")) for s in sides]
    pelvis = m.xyz[:, hips].mean(1)
    sites = np.full((len(pelvis), 4, 3), np.nan)
    for j, k in enumerate(ids):
        if k is not None:
            sites[:, j] = m.xyz[:, k]
    # Rows store world vectors. Multiplication on the right by R implements R^T v.
    return ((sites - pelvis[:, None]) @ m.world[:, m.root]) @ axes, axes


def extract(m, b):
    """Per-frame arrays suitable for np.savez_compressed(..., **extract(m,b)).

    Position is in metres, relative velocities and accelerations are derivatives
    in the co-rotating pelvis frame. Central, unequal-time stencils use exactly
    three original frames. Raw positions survive A exclusions for accounting.
    """
    n = len(m.frames)
    if (
        not np.array_equal(m.frames, b["frame"])
        or not np.array_equal(m.time, b["time"])
        or m.dt != float(b["dt"])
        or not np.array_equal(m.valid, b["valid"])
    ):
        raise ValueError("scene and original timelines disagree")
    span = np.asarray(b["span"])
    if span.shape != (n,):
        raise ValueError("invalid source span")
    cuts = edge_mask(m.frames, b["cut_edges"]) | ~m.clock_valid
    cuts[1:] |= span[1:] != span[:-1]
    pos, axes = _positions(m)
    pos[~m.valid] = np.nan
    eligible = m.valid & (span >= 0) & (b["quality"] != 2)
    edge = eligible[1:] & eligible[:-1] & ~cuts[1:]
    center = np.flatnonzero(edge[1:] & edge[:-1]) + 1
    v, a = np.full_like(pos, np.nan), np.full_like(pos, np.nan)
    before = (m.time[center] - m.time[center - 1])[:, None, None]
    after = (m.time[center + 1] - m.time[center])[:, None, None]
    lo = (pos[center] - pos[center - 1]) / before
    hi = (pos[center + 1] - pos[center]) / after
    v[center] = (after * lo + before * hi) / (before + after)
    a[center] = 2 * (hi - lo) / (before + after)
    # Do not allocate spurious cells to floating-point noise in stationary tests.
    for values in (pos, v, a):
        np.round(values, 9, out=values)

    feet = b["kinds"] == "foot"
    phase = np.full(n, -1, np.int8)
    sites = [feet & (b["sides"] == s) for s in ("Left", "Right")]
    if all(s.any() for s in sites):
        known = eligible & b["proposal_guard"] & np.isfinite(b["plane"]) & (b["terrain"] == 1)
        left, right = (b["grounded"][:, s].any(1) for s in sites)
        phase[known] = (left.astype(np.int8) + 2 * right)[known]
    transition = np.full(n, -1, np.int8)
    pair = np.r_[False, edge & (phase[:-1] >= 0) & (phase[1:] >= 0)]
    changed = np.flatnonzero(pair & np.r_[False, phase[1:] != phase[:-1]])
    transition[changed] = 4 * phase[changed - 1] + phase[changed]
    return dict(
        frame=m.frames.copy(),
        time=m.time.copy(),
        dt=np.array(m.dt),
        valid=m.valid.copy(),
        sha256=np.array(m.sha256),
        span=span.copy(),
        cut_edges=cuts,
        position=pos,
        velocity=v,
        acceleration=a,
        phase=phase,
        transition=transition,
        transition_observed=pair,
        parts=np.array(PARTS),
        axes=axes,
        schema=np.array(SCHEMA),
    )


def _check(meta, x, development_only=False):
    split = meta["split"]
    if split not in ("development", "calibration") or (development_only and split != "development"):
        raise ValueError(
            "expected development inputs" if development_only else "blind split is excluded"
        )
    if str(x["schema"]) != SCHEMA or str(x["sha256"]) != meta["sha256"]:
        raise ValueError("stale coverage cache")
    if not (np.isfinite(x["dt"]) and float(x["dt"]) > 0):
        raise ValueError("invalid frame time")
    if len(x["frame"]) != meta.get("samples", len(x["frame"])) or float(x["dt"]) != meta.get(
        "dt", float(x["dt"])
    ):
        raise ValueError("coverage timeline changed")


def _selected(x, mask=None):
    return x["valid"] if mask is None else x["valid"] & _mask(mask, len(x["frame"]))


def _gates(selected, cuts):
    """Last axis is source time. An added view cut suppresses both adjacent stencils."""
    edges = selected[..., 1:] & selected[..., :-1] & ~cuts[..., 1:]
    derivative = np.zeros_like(selected)
    derivative[..., 1:-1] = edges[..., 1:] & edges[..., :-1]
    adjacent = np.zeros_like(selected)
    adjacent[..., 1:] = edges
    return derivative, adjacent


def _group(meta):
    return meta["source"], meta["parent_take"]


def _family(meta):
    return str(meta.get("family") or "unspecified")


def _signature(meta, x, mask):
    h = hashlib.sha256()
    for key in (
        "frame",
        "time",
        "dt",
        "valid",
        "cut_edges",
        "span",
        "position",
        "velocity",
        "acceleration",
        "phase",
        "transition",
        "transition_observed",
        "parts",
        "axes",
    ):
        h.update(np.ascontiguousarray(x[key]).tobytes())
    h.update(mask.tobytes())
    return (meta["id"], meta["sha256"], _group(meta), _family(meta), h.hexdigest())


def _magnitudes(x):
    return {
        metric: np.linalg.norm(x[field], axis=-1)
        for metric, field in (
            ("speed", "velocity"),
            ("acceleration", "acceleration"),
        )
    }


def fit_grid(records):
    """Freeze shared wrist/ankle bounds and rare groups from development only.

    records yields (inventory row, extracted arrays, reference mask). The unseen
    calibration split uses these exact bounds and reports overflow separately.
    """
    bounds = {
        key: dict(low=np.full(3, np.inf), high=np.full(3, -np.inf), speed=None, acceleration=None)
        for key in PAIR
    }
    families = defaultdict(set)
    ids = set()
    signatures = []
    parents = set()
    duration = 0.0
    for meta, x, reference in records:
        _check(meta, x, True)
        if meta["id"] in ids:
            raise ValueError("duplicate reference take")
        ids.add(meta["id"])
        parents.add(_group(meta))
        mask = _selected(x, reference)
        signatures.append(_signature(meta, x, mask))
        duration += float(x["dt"]) * int(mask.sum())
        family = _family(meta)
        if family not in UNKNOWN and mask.any():
            families[family].add(_group(meta))
        keep, _ = _gates(mask, x["cut_edges"])
        magnitudes = _magnitudes(x)
        for part, idx in PAIR.items():
            limit = bounds[part]
            p = x["position"][mask][:, idx].reshape(-1, 3)
            p = p[np.isfinite(p).all(1)]
            if len(p):
                limit["low"] = np.minimum(limit["low"], p.min(0))
                limit["high"] = np.maximum(limit["high"], p.max(0))
            for key, arr in magnitudes.items():
                values = arr[keep][:, idx]
                finite = values[np.isfinite(values)]
                if finite.size:
                    limit[key] = max(limit[key] or 0.0, float(finite.max()))
    if duration <= 0:
        raise ValueError("empty development reference")
    for entry in bounds.values():
        for k in ("low", "high"):
            entry[k] = entry[k].tolist() if np.isfinite(entry[k]).all() else None
    counts = {k: len(families[k]) for k in sorted(families)}
    low = None
    if len(set(counts.values())) > 1:
        low = int(np.quantile(list(counts.values()), 0.25, method="lower"))
    return dict(
        schema=SCHEMA,
        bounds=bounds,
        parts=list(PARTS),
        reference_split="development",
        reference_takes=len(ids),
        reference_s=duration,
        reference_sha256=hashlib.sha256(repr(sorted(signatures)).encode()).hexdigest(),
        development_parents=[list(group) for group in sorted(parents)],
        development_files=sorted({entry[1] for entry in signatures}),
        family_parents=counts,
        tail_max_parents=low,
        tail_families=[k for k, n in counts.items() if low is not None and n <= low],
        position_levels=[64, 32, 16, 8],
        magnitude_bins=32,
        units=dict(position="m", speed="m/s", acceleration="m/s^2"),
        axes="forward_left_up_hip_midpoint",
        derivative="central_three_original_pelvis_relative",
        contact="inferred_feet_bitmask_left1_right2",
        transition="changed_pairs_previous_times_4_plus_current",
        weighting="nominal_seconds_and_equal_frames",
        magnitude_scale="log1p",
        tail_rule="lower quartile of development parent counts, no tail under complete ties",
    )


def _cells(values, lo, hi, bins):
    """Closed reference bounds, including the upper face. -2 missing, -1 outside."""
    shape = values.shape[:-1]
    out = np.full(shape, -2, np.int32)
    finite = np.isfinite(values).all(-1)
    out[finite] = -1
    if lo is None or hi is None:
        return out
    lo, hi = np.atleast_1d(lo), np.atleast_1d(hi)
    inside = finite & ((values >= lo) & (values <= hi)).all(-1)
    interval = np.where(hi > lo, hi - lo, 1.0)
    scaled = np.floor((values[inside] - lo) / interval * bins).astype(np.int32)
    step = bins ** np.arange(values.shape[-1], dtype=np.int32)
    out[inside] = np.minimum(scaled, bins - 1) @ step
    return out


def _codes(grid, x):
    for part, idx in PAIR.items():
        bounds = grid["bounds"][part]
        p = x["position"][:, idx]
        for bins in grid["position_levels"]:
            code = _cells(p, bounds["low"], bounds["high"], bins)
            if bins >= 32:
                yield ("position", part, bins), code
            else:
                for j, k in enumerate(idx):
                    yield ("position", PARTS[k], bins), code[:, j : j + 1]
    for metric, values in _magnitudes(x).items():
        for part, idx in PAIR.items():
            maximum = grid["bounds"][part][metric]
            hi = np.log1p(maximum) if maximum is not None else None
            bins = grid["magnitude_bins"]
            yield (metric, part, bins), _cells(np.log1p(values[:, idx, None]), 0.0, hi, bins)
    yield ("phase", "feet", 4), np.where(x["phase"][:, None] < 0, -2, x["phase"][:, None])
    # -3 is an observed pair without a phase change. It contributes exposure
    # but is not a transition event. -2 means the pair could not be assessed.
    transition = np.where(
        x["transition"] >= 0, x["transition"], np.where(x["transition_observed"], -3, -2)
    )
    yield ("transition", "feet", 16), transition[:, None]


WEIGHTS = ("seconds", "frames")


def _ratio(a, b):
    return float(a / b) if b > 0 else None


def _score(ref, sample, ref_out=0.0, sample_out=0.0):
    """The three documented scores, conditional on observations inside the grid."""
    nr = int(np.count_nonzero(ref))
    ns = int(np.count_nonzero(sample))
    hit = sample > 0
    both = int(np.count_nonzero((ref > 0) & hit))
    r, s = float(ref.sum()), float(sample.sum())
    mass = min(r, float(ref[hit].sum()))

    def overlap(a, b):
        if not a or not b:
            return None
        return min(1.0, float(np.minimum(ref / a, sample / b).sum()))

    return dict(
        status="no_reference" if not nr else ("no_sample" if not ns else "observed"),
        reference_cells=nr,
        selected_cells=ns,
        shared_cells=both,
        spatial_coverage=_ratio(both, nr),
        mass_coverage=_ratio(mass, r),
        overlap=overlap(r, s),
        mass_lower_bound=_ratio(mass, r + ref_out),
        overlap_lower_bound=overlap(r + ref_out, s + sample_out),
        reference_weight=r,
        selected_weight=s,
        reference_outside=float(ref_out),
        selected_outside=float(sample_out),
    )


class _Histogram:
    """One split-wide sparse table. The only dense grid is a cell-to-slot index."""

    def __init__(self, size, width):
        self.lookup = np.full(size, -1, np.int32)
        self.data = np.empty((0, width, 2))
        self.used = 0
        self.outside, self.missing, self.steady, self.guard = (np.zeros((width, 2)) for _ in range(4))

    def _slots(self, keys):
        new = keys[self.lookup[keys] < 0]
        end = self.used + len(new)
        if end > len(self.data):
            limit = min(len(self.lookup), max(32, 2 * len(self.data), end))
            grown = np.zeros((limit, *self.data.shape[1:]))
            grown[: self.used] = self.data[: self.used]
            self.data = grown
        self.lookup[new] = np.arange(self.used, end)
        self.used = end
        return self.lookup[keys]

    def update(self, code, gate, counts, dt):
        ids, inv = np.unique(code.ravel(), return_inverse=True)
        flat = inv.reshape(code.shape)
        # Sum only the compressed per-take IDs. No 64^3 allocation per view/take.
        freq = np.stack([np.bincount(flat[mask].ravel(), minlength=len(ids)) for mask in gate], axis=1)
        kept = ids >= 0
        slots = self._slots(ids[kept])
        self.data[slots, :, 0] += freq[kept] * dt
        self.data[slots, :, 1] += freq[kept]
        w = np.array([dt, 1.0])
        self.guard += (counts * code.shape[1] - freq.sum(0))[:, None] * w
        for i, dst in ((-1, self.outside), (-2, self.missing), (-3, self.steady)):
            if (ids == i).any():
                dst += freq[ids == i].T * w

    def rows(self, key, views):
        metric, part, bins = key
        for j, weight in enumerate(WEIGHTS):
            vectors = self.data[: self.used, :, j]
            for i, view in enumerate(views, 1):
                yield dict(
                    view=view,
                    weight=weight,
                    metric=metric,
                    part=part,
                    bins=bins,
                    **_score(vectors[:, 0], vectors[:, i], self.outside[0, j], self.outside[i, j]),
                    reference_missing=float(self.missing[0, j]),
                    selected_missing=float(self.missing[i, j]),
                    reference_guard=float(self.guard[0, j]),
                    selected_guard=float(self.guard[i, j]),
                    reference_steady=float(self.steady[0, j]),
                    selected_steady=float(self.steady[i, j]),
                    reference_not_applicable=0.0,
                    selected_not_applicable=0.0,
                )


class _Split:
    def __init__(self, views):
        self.views = tuple(sorted(views))
        self.width = len(views) + 1
        self.hist = {}
        self.totals = np.zeros((self.width, 2))
        self.measures = defaultdict(lambda: np.zeros((self.width, 2)))
        self.parents = defaultdict(lambda: [set() for _ in range(self.width)])

    def add(self, grid, meta, x, views, reference, cuts):
        if set(views) != set(self.views) or not set(cuts).issubset(views):
            raise ValueError("unequal view keys or unknown cuts")
        selected = np.stack(
            [_selected(x, reference)] + [_selected(x, views[name]) for name in self.views]
        )
        boundaries = np.broadcast_to(x["cut_edges"], selected.shape).copy()
        for i, name in enumerate(self.views, 1):
            if name in cuts:
                boundaries[i] |= edge_mask(x["frame"], cuts[name])
        derivative, adjacent = _gates(selected, boundaries)
        counts = selected.sum(1)
        dt = float(x["dt"])
        for key, code in _codes(grid, x):
            metric, _, bins = key
            if key not in self.hist:
                self.hist[key] = _Histogram(bins**3 if metric == "position" else bins, self.width)
            gate = (
                derivative
                if metric in ("speed", "acceleration")
                else adjacent
                if metric == "transition"
                else selected
            )
            self.hist[key].update(code, gate, counts, dt)
        group = (meta["source"], _family(meta))
        w = counts[:, None] * np.array([dt, 1.0])
        self.totals += w
        self.measures[group] += w
        for i in np.flatnonzero(counts):
            self.parents[group][i].add(_group(meta))

    def rows(self, grid):
        for key in sorted(self.hist):
            yield from self.hist[key].rows(key, self.views)
        tail = set(grid["tail_families"])
        for metric in ("source", "family", "tail_family"):
            merged = defaultdict(lambda: np.zeros((self.width, 2)))
            missing = np.zeros_like(self.totals)
            not_applicable = np.zeros_like(self.totals)
            for (source, family), amount in self.measures.items():
                if metric == "source":
                    merged[source] += amount
                elif family in UNKNOWN:
                    missing += amount
                elif metric == "tail_family" and family not in tail:
                    not_applicable += amount
                else:
                    merged[family] += amount
            matrix = np.asarray(list(merged.values())).reshape((-1, self.width, 2))
            for j, weight in enumerate(WEIGHTS):
                for i, view in enumerate(self.views, 1):
                    yield dict(
                        view=view,
                        weight=weight,
                        metric=metric,
                        part="all",
                        bins=len(merged),
                        **_score(matrix[:, 0, j], matrix[:, i, j]),
                        reference_missing=float(missing[0, j]),
                        selected_missing=float(missing[i, j]),
                        reference_not_applicable=float(not_applicable[0, j]),
                        selected_not_applicable=float(not_applicable[i, j]),
                        reference_guard=0.0,
                        selected_guard=0.0,
                        reference_steady=0.0,
                        selected_steady=0.0,
                    )

    def family_rows(self, grid):
        for key in sorted(self.measures):
            source, family = key
            mass = self.measures[key]
            parents = self.parents[key]
            for i, name in enumerate(self.views, 1):
                yield dict(
                    view=name,
                    source=source,
                    family=family,
                    tail=family in grid["tail_families"],
                    known=family not in UNKNOWN,
                    seen_in_development=family in grid["family_parents"],
                    reference_parents=len(parents[0]),
                    selected_parents=len(parents[i]),
                    parent_coverage=_ratio(len(parents[i] & parents[0]), len(parents[0])),
                    reference_s=float(mass[0, 0]),
                    selected_s=float(mass[i, 0]),
                    reference_frames=int(mass[0, 1]),
                    selected_frames=int(mass[i, 1]),
                    retained_s_fraction=_ratio(mass[i, 0], mass[0, 0]),
                    retained_frame_fraction=_ratio(mass[i, 1], mass[0, 1]),
                )


class Coverage:
    """Stream many boolean views on identical reference takes, grouped by split."""

    def __init__(self, grid):
        if grid["schema"] != SCHEMA or grid["reference_split"] != "development":
            raise ValueError("incompatible development grid")
        self.grid = grid
        self._tables = {}
        self._ids = set()
        self._development = {tuple(p) for p in grid["development_parents"]}

    def add(self, meta, x, views, *, reference=None, cuts=None):
        _check(meta, x)
        split = meta["split"]
        if split == "calibration" and (
            _group(meta) in self._development or meta["sha256"] in self.grid["development_files"]
        ):
            raise ValueError("parent or copy appears in development and calibration")
        if meta["id"] in self._ids:
            raise ValueError("duplicate input take")
        if not views:
            raise ValueError("no views provided")
        if split not in self._tables:
            self._tables[split] = _Split(views)
        self._tables[split].add(self.grid, meta, x, views, reference, cuts or {})
        self._ids.add(meta["id"])

    def rows(self):
        rows = []
        for split, table in sorted(self._tables.items()):
            totals = {v: i for i, v in enumerate(table.views, 1)}
            for row in table.rows(self.grid):
                i = totals[row["view"]]
                rows.append(
                    dict(
                        split=split,
                        reference_s=float(table.totals[0, 0]),
                        selected_s=float(table.totals[i, 0]),
                        reference_frames=int(table.totals[0, 1]),
                        selected_frames=int(table.totals[i, 1]),
                        **row,
                    )
                )
        return rows

    def family_rows(self):
        return [
            dict(split=split, **r)
            for split, table in sorted(self._tables.items())
            for r in table.family_rows(self.grid)
        ]


# The document specifies measurements and search moves but not loss weights.
# Keep these explicit and separate from the acceptance/quality detectors.
OBJECTIVES = {
    "document": dict(position=0.90, source=0.10),
    "extended": dict(
        position=0.50,
        source=0.10,
        speed=0.10,
        acceleration=0.10,
        phase=0.05,
        transition=0.05,
        family=0.05,
        tail_family=0.05,
    ),
}
TEMPERATURE = (0.04, 0.0005)
MOVE_PROBABILITIES = {"add": 0.2, "drop": 0.2, "swap": 0.6}
DURATION_PENALTY = 2.0


@dataclass
class _Clip:
    info: dict
    parent: tuple
    cells: list = field(default_factory=list)


def _sparse(code):
    ids, n = np.unique(code[code >= 0], return_counts=True)
    return ids, n


def _pool(grid, records, exclude):
    """Consume development records once, using only whole eligible source runs."""
    clips = []
    ref = {}
    groups = {}
    hashes = {}
    excluded = set()
    labels = defaultdict(dict)
    categories = defaultdict(lambda: defaultdict(float))
    seen = set()
    signature = []
    total_s = 0.0

    def root(group):
        while group != groups[group]:
            groups[group] = groups[groups[group]]
            group = groups[group]
        return group

    for meta, x, allowed, added_cuts in records:
        _check(meta, x, True)
        uid = meta["id"]
        if uid in seen:
            raise ValueError("duplicate sampling record")
        seen.add(uid)
        group = _group(meta)
        groups.setdefault(group, group)
        # The transitive closure of same-parent and exact-copy relationships
        # also propagates exclusions, even when a copy has no eligible runs.
        sha = meta["sha256"]
        if sha in hashes:
            groups[root(group)] = root(hashes[sha])
        hashes[sha] = group
        if {uid, sha, meta["take"], meta["parent_take"], group} & exclude:
            excluded.add(group)
        dt = float(x["dt"])
        mask = _selected(x, allowed) & (x["span"] >= 0)
        cuts = x["cut_edges"] | edge_mask(x["frame"], added_cuts)
        spans = list(ranges(mask, x["frame"], x["time"], dt, cuts))
        part = []
        for a, b in spans:
            start, end = interval(x["frame"], a, b)
            info = dict(
                id=uid,
                source=meta["source"],
                take=meta["take"],
                parent_take=meta["parent_take"],
                sha256=sha,
                start=start,
                end=end,
                dt=dt,
                seconds=(b - a) * dt,
                family=_family(meta),
            )
            part.append(_Clip(info, group))
        clips.extend(part)
        raw = x["valid"]
        seconds = float(raw.sum()) * dt
        total_s += seconds
        signature.append(_signature(meta, x, raw))
        for key, code in _codes(grid, x):
            metric, _, bins = key
            if key not in ref:
                ref[key] = np.zeros(bins**3 if metric == "position" else bins)
            ids, count = _sparse(code[raw])
            ref[key][ids] += count * dt
            lo = 1 if metric in ("speed", "acceleration", "transition") else 0
            hi = 1 if metric in ("speed", "acceleration") else 0
            for clip, (a, b) in zip(part, spans):
                ids, count = _sparse(code[a + lo : b - hi])
                if len(ids):
                    clip.cells.append((key, ids, count * dt))
        for metric, name in (
            ("source", meta["source"]),
            ("family", _family(meta)),
            ("tail_family", _family(meta)),
        ):
            if metric != "source" and name in UNKNOWN:
                continue
            if metric == "tail_family" and name not in grid["tail_families"]:
                continue
            idx = labels[metric].setdefault(name, len(labels[metric]))
            categories[metric][idx] += seconds
            for clip in part:
                clip.cells.append(
                    ((metric, "all", 0), np.array([idx]), np.array([clip.info["seconds"]]))
                )
    for metric, values in categories.items():
        ref[metric, "all", 0] = np.array([values[i] for i in range(len(values))])
    blocked = {root(group) for group in excluded}
    for clip in clips:
        clip.parent = root(clip.parent)
    kept = [c for c in clips if c.parent not in blocked]
    kept.sort(key=lambda c: (c.info["id"], c.info["start"]))
    fingerprint = hashlib.sha256(repr(sorted(signature)).encode()).hexdigest()
    return (
        kept,
        ref,
        dict(
            reference_s=total_s,
            reference_takes=len(seen),
            reference_sha256=fingerprint,
            same_reference_as_grid=fingerprint == grid["reference_sha256"],
            excluded_groups=len(blocked),
            excluded_segments=len(clips) - len(kept),
        ),
    )


class _Selection:
    """Evaluate exact per-channel scores from a single compressed histogram."""

    def __init__(self, clips, reference):
        self.clips = clips
        self.duration = np.array([clip.info["seconds"] for clip in clips])
        self.groups = np.empty(len(clips), dtype=np.int32)
        index = {}
        for i, clip in enumerate(clips):
            self.groups[i] = index.setdefault(clip.parent, len(index))
        self.group_count = len(index)
        largest = np.zeros(self.group_count)
        np.maximum.at(largest, self.groups, self.duration)
        self.max_seconds = float(largest.sum())
        self.keys = [k for k in sorted(reference) if reference[k].sum() > 0]
        mapping = {}
        channels = []
        probabilities = []
        count = 0
        for j, key in enumerate(self.keys):
            r = reference[key]
            nz = r > 0
            mapping[key] = np.full(len(r), -1, np.int32)
            mapping[key][nz] = np.arange(count, count + nz.sum())
            channels.append(np.full(nz.sum(), j, np.int32))
            probabilities.append(r[nz] / r.sum())
            count += int(nz.sum())
        self.channels = np.concatenate(channels)
        self.probability = np.concatenate(probabilities)
        self.bins = np.bincount(self.channels)
        self.cells = []
        for clip in clips:
            slot = np.concatenate([mapping[key][ids] for key, ids, _ in clip.cells])
            mass = np.concatenate([w for _, _, w in clip.cells])
            if (slot < 0).any():
                raise ValueError("selected cell outside the reference")
            self.cells.append((slot, mass))
            clip.cells.clear()
        self.weights = {}
        for name, objective in OBJECTIVES.items():
            kinds = [key[0] for key in self.keys]
            w = np.array([objective.get(k, 0.0) / kinds.count(k) for k in kinds])
            self.weights[name] = w / w.sum()

    def update(self, state, remove, add):
        for sign, changed in ((-1, remove), (1, add)):
            for idx in sorted(changed):
                ids, weights = self.cells[idx]
                state[ids] += sign * weights

    def scores(self, state):
        active = np.flatnonzero(state > 1e-10)
        channel = self.channels[active]

        def sums(weight=None):
            return np.bincount(channel, weights=weight, minlength=len(self.keys))

        ref = self.probability[active]
        portion = state[active] / sums(state[active])[channel]
        occupied = sums() / self.bins
        mass = sums(ref)
        overlap = sums(np.minimum(ref, portion))
        components = np.minimum(1.0, np.array([occupied, mass, overlap]))
        credit = components.mean(0)
        for i, key in enumerate(self.keys):
            if key[0] == "source":
                credit[i] = components[2, i]
        # Missing sample support earns no optimization credit and has no
        # normalized overlap statistic. Preserve this distinction in output.
        components[2, occupied == 0] = np.nan
        return components, {name: min(1.0, float(w @ credit)) for name, w in self.weights.items()}

    def _repair(self, chosen, rng, target, tolerance):
        """Use durations only. Repair is shared by all three sampling arms."""
        chosen = set(chosen)
        for _ in range(12):
            occupied = np.zeros(self.group_count, bool)
            selected = sorted(chosen)
            occupied[self.groups[selected]] = True
            delta = target - self.duration[selected].sum()
            if chosen and abs(delta) < tolerance:
                break
            free = ~occupied[self.groups]
            best = abs(delta)
            exchange = None
            for old in [None, *selected]:
                available = free.copy()
                remaining = delta
                if old is not None:
                    remaining += self.duration[old]
                    available |= self.groups == self.groups[old]
                    available[old] = False
                    if len(chosen) > 1 and abs(remaining) < best - 1e-9:
                        best = abs(remaining)
                        exchange = (old, None)
                difference = np.where(available, np.abs(self.duration - remaining), np.inf)
                optimum = difference.min()
                if optimum < best - 1e-9:
                    best = optimum
                    exchange = (old, int(rng.choice(np.flatnonzero(difference <= optimum + 1e-9))))
            if exchange is None:
                break
            old, new = exchange
            if old is not None:
                chosen.remove(old)
            if new is not None:
                chosen.add(new)
        return chosen

    def initial(self, rng, target, tolerance):
        chosen = set()
        seconds = 0.0
        for group in rng.permutation(self.group_count):
            i = int(rng.choice(np.flatnonzero(self.groups == group)))
            if seconds + self.duration[i] <= target:
                chosen.add(i)
                seconds += self.duration[i]
        if not chosen:
            chosen.add(int(np.argmin(np.abs(self.duration - target))))
        return self._repair(chosen, rng, target, tolerance)

    def propose(self, chosen, rng):
        move = rng.choice(tuple(MOVE_PROBABILITIES), p=tuple(MOVE_PROBABILITIES.values()))
        proposal = set(chosen)
        if move != "add" and (move == "swap" or len(chosen) > 1):
            proposal.remove(int(rng.choice(sorted(chosen))))
        if move != "drop":
            locked = np.zeros(self.group_count, bool)
            locked[self.groups[sorted(proposal)]] = True
            available = ~locked[self.groups]
            available[sorted(chosen)] = False
            if available.any():
                proposal.add(int(rng.choice(np.flatnonzero(available))))
        return proposal or chosen

    def run(self, method, seed, target, tolerance, iterations):
        rng = np.random.default_rng(seed)
        current = self.initial(rng, target, tolerance)
        hist = np.zeros(len(self.channels))
        self.update(hist, set(), current)
        best = None

        def evaluate(selected):
            nonlocal best
            duration = float(self.duration[sorted(selected)].sum())
            gap = abs(duration - target)
            metrics, credits = self.scores(hist)
            credit = credits.get(method, 0.0)
            # Record the strongest feasible visited solution separately. A
            # nearer miss is only a diagnostic when no feasible subset exists.
            rank = (gap >= tolerance, gap if gap >= tolerance else 0.0, -credit, gap)
            if best is None or rank < best[0]:
                best = (rank, duration, selected.copy(), metrics, credits)
            return 1 - credit + DURATION_PENALTY * gap / target

        loss = evaluate(current)
        temperatures = np.geomspace(*TEMPERATURE, num=iterations) if method != "random" else []
        for i, temp in enumerate(temperatures):
            next_set = self.propose(current, rng)
            if i % 8 == 7:
                next_set = self._repair(next_set, rng, target, tolerance)
            if next_set == current:
                continue
            removed, added = current - next_set, next_set - current
            self.update(hist, removed, added)
            test = evaluate(next_set)
            if test <= loss or rng.random() < np.exp((loss - test) / temp):
                current, loss = next_set, test
            else:
                self.update(hist, added, removed)
        rank, duration, selected, metrics, credits = best
        return dict(
            method=method,
            seed=seed,
            seconds=duration,
            delta_s=duration - target,
            matched=not bool(rank[0]),
            segments=len(selected),
            scores=credits,
            selection=[self.clips[i].info for i in sorted(selected)],
        ), metrics


def sample_comparison(
    grid,
    records,
    *,
    budget_s,
    seed=2026,
    iterations=240,
    searches=6,
    random_trials=20,
    tolerance_s=0.5,
    exclude=(),
):
    """Development-only comparison with identical candidates and budget.

    records yields (meta, extracted arrays, allowed frame mask, extra cuts).
    Pass an explicit exclusion list of IDs, hashes or (source,parent) pairs
    if available. The old private corpus and its exclusion list are absent.
    """
    if (
        not np.isfinite([budget_s, tolerance_s]).all()
        or min(budget_s, tolerance_s) <= 0
        or min(searches, random_trials, iterations) < 1
    ):
        raise ValueError("invalid sampling budget or trial count")
    if grid["schema"] != SCHEMA or grid["reference_split"] != "development":
        raise ValueError("incompatible development grid")
    clips, ref, detail = _pool(grid, records, set(exclude))
    report = dict(
        **detail,
        seed=seed,
        budget_s=float(budget_s),
        tolerance_s=float(tolerance_s),
        searches=searches,
        iterations=iterations,
        random_trials=random_trials,
        objectives=OBJECTIVES,
        candidates=len(clips),
        runs=[],
        comparisons=[],
        best={},
        temperature_start=TEMPERATURE[0],
        temperature_end=TEMPERATURE[1],
        relative_duration_penalty=DURATION_PENALTY,
        move_probabilities=dict(MOVE_PROBABILITIES),
        matched_trials={},
        scope="document_inspired_development_diagnostic",
        weight="seconds",
        assumptions="fixed complete segments, proxy contact, specified weights, no historical exclusion list",
    )
    if not detail["same_reference_as_grid"]:
        return dict(report, status="reference_mismatch")
    if not clips:
        return dict(report, status="empty_candidates")
    pool = _Selection(clips, ref)
    report.update(groups=pool.group_count, maximum_s=pool.max_seconds)
    if pool.max_seconds <= budget_s - tolerance_s:
        return dict(report, status="insufficient_eligible_duration")
    feasible = []
    for method in ("random", *OBJECTIVES):
        matched = []
        for j in range(random_trials if method == "random" else searches):
            run, metrics = pool.run(method, seed + j, budget_s, tolerance_s, iterations)
            report["runs"].append(run)
            if run["matched"]:
                matched.append((run, metrics))
        report["matched_trials"][method] = len(matched)
        feasible.append(len(matched))
        if not matched:
            continue
        if method == "random":
            scores = np.stack([values for _, values in matched])
        else:
            best, values = max(matched, key=lambda pair: pair[0]["scores"][method])
            scores = values[None]
            report["best"][method] = best
        for j, (metric, part, bins) in enumerate(pool.keys):
            values = scores[:, :, j]
            overlaps = values[:, 2][np.isfinite(values[:, 2])]
            if metric in ("source", "family", "tail_family"):
                bins = len(ref[metric, part, 0])
            report["comparisons"].append(
                dict(
                    method="random_median" if method == "random" else method,
                    matched_trials=len(matched),
                    metric=metric,
                    part=part,
                    bins=bins,
                    weight="seconds",
                    spatial_coverage=float(np.median(values[:, 0])),
                    mass_coverage=float(np.median(values[:, 1])),
                    overlap=float(np.median(overlaps)) if len(overlaps) else None,
                    overlap_trials=len(overlaps),
                )
            )
    report["status"] = (
        "passed"
        if feasible == [random_trials, searches, searches]
        else "partial_budget_match"
        if any(feasible)
        else "no_budget_match"
    )
    return report
