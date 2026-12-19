"""Read-only source coordinates, evidence levels and manual review value.

No released intervals or training adapters depend on this module. Additional
checks are valued as a counterfactual only if they settle a whole existing
discontinuity. The retained spans have no resampling or context guards.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .core import ranges
from .gait_certificate import available
from .gait_clearance import evaluate as joint
from .gait_costs import ablate
from .gait_dynamics import norm, required
from .gait_pivot import compare
from .gait_queue import sections
from .gait_replay import evidence
from .gait_resolution import Closures, combined
from .gait_review import audit_budget
from .gait_rigid import evaluate as rigid
from .gait_rim import axes, evaluate
from .gait_speed import SPEEDS, WINDOWS, speed, statistics
from .gait_tilt import review
from .gait_transition import without_anchors
from .inventory import load_arrays
from .lafan import load, members
from .lafan_report import grouped
from .run_flight import gap_runs, trace
from .run_gait import plan
from .run_gait_report import long_mask, paired

PRIMARY = "bounded_foot"
STRICT = ("consensus", "no_dispute", "no_new")
CEILINGS = ("check_fit", "check_contact", "check_load")
ARMS = ("base", PRIMARY, *STRICT, *CEILINGS)
WINDOWS_TO_REVIEW = ("mixed", "sustained")
REVIEW_GROUPS = {
    "model": ("fit", "unassigned"),
    "timing": ("fit", "unassigned", "weight", "single", "risk"),
    "load": (
        "fit",
        "unassigned",
        "weight",
        "single",
        "risk",
        "spin",
        "bias",
        "impulse",
        "phase",
        "coherent",
        "pair",
    ),
}


def routes(t, s, d):
    """Two narrower records and three conditional upper bounds."""
    pre, late = d.diagnostic[PRIMARY]
    base = s.masks["base"]
    keep = d.masks[PRIMARY]
    original, ab = ablate(base, t.cuts, pre, late)
    np.testing.assert_array_equal(keep, original)
    n = len(keep)
    close = Closures(base, t.cuts)
    all_votes = ~(s.flags["disagree"] | s.flags["rejected"])

    def rerun(omit=(), extra=None):
        before = combined(pre, n, omit)
        after = combined(late, n, omit)
        if extra is not None:
            after |= extra
        mask = close(before, after)
        return mask & ~without_anchors(t, mask)

    x = {
        "base": base,
        PRIMARY: keep,
        "no_new": (keep & base) & ~without_anchors(t, keep & base),
        "no_dispute": rerun(extra=~all_votes),
        "consensus": rerun(extra=~all_votes | s.flags["unassigned"]),
    }
    for k, omit in zip(CEILINGS, REVIEW_GROUPS.values(), strict=True):
        x[k] = rerun(omit)
    for a, b in zip(
        ("no_new", "consensus", "no_dispute", PRIMARY, *CEILINGS),
        ("consensus", "no_dispute", PRIMARY, *CEILINGS),
    ):
        if (x[a] & ~x[b]).any():
            raise AssertionError("non-nested evidence levels")
    return x, ab


def interior(t, tracks):
    """No force estimate crosses a missing pose, a cut or a plane boundary."""
    n = len(t.keep)
    ok = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(tracks).all((0, 2))
    q = np.full((len(tracks), n, 3), np.nan)
    for a, b in ranges(ok, cut_edges=t.cuts):
        if b - a >= 3:
            q[:, a + 1 : b - 1] = required(tracks[:, a:b], t.f["dt"])
    mag = norm(q[0])
    direction = q[0] / np.maximum(mag[:, None], 1e-20)
    joint_demand = np.einsum("mij,ij->mi", q, direction).min(axis=0)
    high = (~t.contact) & (t.low_min > 0.010) & ok & np.isfinite(t.z).all(1)
    mid = np.zeros(n, bool)
    for a, b in ranges(high, cut_edges=t.cuts):
        if b - a >= 3:
            mid[a + 1 : b - 1] = True
    free = ~t.contact & (t.low > 0.010) & np.isfinite(mag)
    flags = dict(
        vacant=~t.contact,
        high=high,
        strong=high & (mag > 0.45),
        nominal=free & (mag > 0.45),
        center=mid,
        shared14=mid & (joint_demand > 0.14),
        shared28=mid & (joint_demand > 0.28),
        shared45=mid & (joint_demand > 0.45),
    )
    return flags


def record_clips(t, mask, header, *, source=None, reference=None, band=None):
    dt = t.f["dt"]
    for i, (a, b) in enumerate(ranges(mask, cut_edges=t.cuts)):
        z = t.f["plane"][a:b]
        if not (np.isfinite(z).all() and np.max(abs(z - z[0])) <= 1e-9):
            raise ValueError("changing height in one clip")
        out = dict(
            **header,
            clip=i,
            start=a,
            end=b,
            frames=b - a,
            dt=dt,
            shift_z_m=-float(z[0]),
            long=int((b - a) * dt >= 2),
        )
        if source is not None:
            out.update(
                sha256=source,
                anchor_count=int(t.contact[a:b].sum()),
                new=int((~reference[a:b]).sum()),
                fast=int(band[a:b].sum()),
            )
        yield out


def raw_views(archive, root, folder, row):
    meta = row["info"][0]
    name = meta["take"]
    m, _ = load(archive, members(archive)[name])
    if m.sha256 != meta["sha256"] or not np.array_equal(m.frames, np.arange(len(m.frames))):
        raise ValueError("raw chronology changed")
    parts, d, _ = evidence(archive, folder, "raw", row)
    t, s, w, _, _ = parts
    tracks = available(parts, archive, name)
    obs = axes(m)
    evaluate(t, s, w, d, tracks, obs)
    review(t, s, d, obs)
    compare(t, s, d, obs)
    joint(t, s, d, tracks, joint=True)
    rigid(t, s, d, obs, tracks)
    # Re-derive the eligibility and scene gate independently of the
    # captured report labels. They are hard boundaries for review too.
    source = trace(m, load_arrays(root / "bridge-r1" / "masks" / (name + ".npz")))
    study = plan(m, source)
    np.testing.assert_array_equal(t.cuts, source.cuts)
    np.testing.assert_array_equal(s.masks["base"], study.masks["base"])
    admissible = source.x["eligible"] & source.schedule.gate & ~study.parent.flags["all"]
    return m, t, s, d, tracks, admissible


def run(job):
    m, t, s, d, tracks, admissible = raw_views(*job)
    post, ab = routes(t, s, d)
    name = m.take
    keep = post[PRIMARY]
    n = len(keep)
    out = defaultdict(list)
    valid = t.f["valid"] & (t.f["quality"] == 0)
    hips = m.xyz[:, m.names.index("Hips"), :2]
    dt = m.dt
    fast = speed(hips, valid, t.cuts, dt) >= 2.0
    exercise = long_mask(fast, t.cuts, dt)
    before = post["base"]
    out["source"].append(dict(take=name, sha256=m.sha256, frames=n, dt=dt))
    for k in ARMS:
        mask = post[k]
        if (mask & ~(valid & admissible)).any():
            raise ValueError("gate changed")
        header = dict(take=name, arm=k)
        out["by_take"].append(dict(**header, **paired(before, mask, t.cuts, dt)))
        if k not in CEILINGS:
            out["clips"].extend(
                record_clips(t, mask, header, source=m.sha256, reference=before, band=fast)
            )
        for method, opts in WINDOWS.items():
            velocity = speed(hips, valid, t.cuts, dt, *opts)
            inside = speed(hips, mask & valid, t.cuts, dt, *opts)
            for minimum in SPEEDS:
                within = long_mask((inside >= minimum) & mask, t.cuts, dt)
                out["velocity"].append(
                    dict(
                        **header,
                        method=method,
                        minimum=minimum,
                        within_only=int(within.sum()),
                        **statistics(mask, velocity >= minimum, t.cuts, dt, before),
                    )
                )
    flags = interior(t, tracks)
    # Serialize categorical evidence only. These rows carry no coordinates
    # of individual body points, no solver parameters and no training data.
    collection = dict(
        **post,
        sustained=exercise,
        fast=fast,
        change=t.cuts,
        contact=t.contact,
        assigned=~s.flags["unassigned"],
        seen=s.flags["seen"],
        disputed=s.flags["disagree"],
        rejected=s.flags["rejected"],
        **{k: v for k, v in flags.items() if k != "vacant"},
    )
    for label, mask in collection.items():
        for a, b in ranges(mask, cut_edges=t.cuts):
            out["spans"].append(dict(take=name, key=label, start=a, end=b))
    for category, scope in (("mixed", np.ones(n, bool)), ("sustained", exercise)):
        # A speed restriction can truncate segments. The discontinuity must
        # have an available source frame on each side in the same scope.
        for a, b in ranges(scope, cut_edges=t.cuts):
            for left, u, v, right, cut in gap_runs(keep[a:b], t.cuts[a:b]):
                if u == v or cut:
                    continue
                j, z = a + u, a + v
                tags = [k for k, condition in ab.flags.items() if condition[j:z].any()]
                route = next((k for k in CEILINGS if post[k][j:z].all()), "blocked")
                out["requests"].append(
                    dict(
                        take=name,
                        scope=category,
                        start=j,
                        end=z,
                        frames=z - j,
                        left=u - left,
                        right=right - v,
                        route=route,
                        tags="+".join(tags),
                        **{k: int(mask[j:z].sum()) for k, mask in flags.items()},
                    )
                )
    # True single-removal comparisons, including forced removal of new
    # unanchored fragments. Overlapping explanations are never added up.
    for label, val in ab.tests.items():
        alt = val & ~without_anchors(t, val)
        out["counterfactual"].append(
            dict(
                take=name,
                omitted=label,
                group=int(label in ab.union),
                **paired(keep, alt, t.cuts, dt),
                sustained=int(long_mask(alt & fast, t.cuts, dt).sum()),
            )
        )
    return dict(out)


def budgets(pack):
    pieces = defaultdict(list)
    reference = {}
    reasons = {}
    dt = float(pack["source"][0]["dt"])
    if len(set(r["take"] for r in pack["source"])) != 4:
        raise ValueError("need the four original runs")
    for rec in pack["source"]:
        n = rec["frames"]
        name = rec["take"]
        if rec["dt"] != dt:
            raise ValueError("inconsistent time bases")
        masks = defaultdict(lambda: np.zeros(n, bool))
        for r in pack["spans"]:
            if r["take"] == name:
                mask = masks[r["key"]]
                u, v = r["start"], r["end"]
                if not 0 <= u < v <= n or mask[u:v].any():
                    raise ValueError("invalid source coordinates")
                mask[u:v] = True
        reference[name] = masks["base"]
        for k in CEILINGS:
            for key, active in (("mixed", np.ones(n, bool)), ("sustained", masks["sustained"])):
                pieces[(k, key)].extend(
                    sections(name, masks[PRIMARY] & active, masks[k] & active, masks["change"])
                )
    for r in pack["requests"]:
        idx = (r["take"], r["start"], r["end"])
        if idx in reasons and reasons[idx]["tags"] != r["tags"]:
            raise ValueError("conflicting request")
        reasons[idx] = r
    stats = []
    queue = []
    for (k, key), group in sorted(pieces.items()):
        rows, out = audit_budget(group, reference, reasons, int(np.ceil(2 / dt)), dt, k)
        stats.extend(dict(scope=key, **x) for x in rows)
        queue.extend(dict(scope=key, **x) for x in out)
    return stats, queue


def summarize(pack):
    if len(pack["by_take"]) != len(ARMS) * 4:
        raise ValueError("incomplete estimates")
    budgets_by_policy, queue = budgets(pack)
    res = dict(pack, queue=queue, budgets=budgets_by_policy)
    for name, table, by in (
        ("summary", "by_take", ("arm",)),
        ("speeds", "velocity", ("arm", "method", "minimum")),
        ("omissions", "counterfactual", ("omitted", "group")),
    ):
        res[name] = grouped(pack[table], by, skip=("take",))
    counts = []
    for route in ("all", *CEILINGS, "blocked"):
        for kind in WINDOWS_TO_REVIEW:
            group = [
                r
                for r in pack["requests"]
                if r["scope"] == kind and (r["route"] == route or route == "all")
            ]
            units = ("vacant", "high", "strong", "nominal", "center", "shared14", "shared28", "shared45")
            for k in units:
                counts.append(
                    dict(
                        scope=kind,
                        route=route,
                        reason=k,
                        gaps=len(group),
                        frames=sum(r["frames"] for r in group),
                        any=sum(r[k] > 0 for r in group),
                        all=sum(r[k] == r["frames"] for r in group),
                        affected=sum(r[k] for r in group),
                    )
                )
    res["counts"] = counts
    return res
