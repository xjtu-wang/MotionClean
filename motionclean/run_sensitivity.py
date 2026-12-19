"""Run-only sensitivity analysis. No new training interval is produced."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .bridge_report import summarize, validate
from .core import digest, ranges, write
from .dynamics import G
from .inventory import environment, load_arrays
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped, table
from .run_flight import LIMIT, arc_fit, episode_features, finite, gap_runs, near_ends, replay_arms, trace
from .run_intervention import AUDIT, fitted_demand, verify_audit
from .segment_model import PRIOR_NAMES, prior_inputs, segment_geometry
from .virtual_foot import foot_ids

PRIORS = PRIOR_NAMES[:6]
LIMITS = (0.14, 0.20, 0.30, 0.35)
FILTERS = (
    "same_point",
    "all_heights",
    "all_priors",
    "vertical",
    "curvature",
    "strict_position",
    "all_curvatures",
    "every_step",
)


def joins(base, keep, cuts):
    """An internal gap can shrink without becoming a join. Count both outcomes."""
    if np.any(base & ~keep):
        raise ValueError("additive comparisons only")
    joined = partial = whole_frames = partial_frames = 0
    for i, a, b, j, cut in gap_runs(base, cuts):
        added = int(keep[a:b].sum())
        if added == b - a and not cut:
            joined += 1
            whole_frames += added
        elif added:
            partial += 1
            partial_frames += added
    k = list(ranges(keep, cut_edges=cuts))
    orphan = [j - i for i, j in k if not base[i:j].any()]
    before = sum(1 for _ in ranges(base, cut_edges=cuts))
    if before - joined + len(orphan) != len(k):
        raise ValueError("nonconserving fragment counts")
    gain = int((keep & ~base).sum())
    return dict(
        gain=gain,
        joined=joined,
        partial=partial,
        islands=len(orphan),
        island_frames=sum(orphan),
        join_frames=whole_frames,
        partial_frames=partial_frames,
        outskirts=gain - whole_frames - partial_frames,
    )


def threshold_masks(t):
    """Only vary the reference force threshold with no inferred support."""
    for limit in LIMITS:
        hi = t.distance > np.where(t.contact, LIMIT, limit)
        mask = t.keep | t.schedule.decision(hi)
        if limit == LIMIT:
            np.testing.assert_array_equal(mask, t.keep)
        yield "threshold_" + str(round(limit * 100)), mask
    # Replace the comparison before propagation, still preserving bridge.
    high = np.where(~t.contact & np.isfinite(t.d3), t.d3, t.distance) > LIMIT
    yield "replace_three", t.keep | t.schedule.decision(high)


def compare_priors(m, t, events):
    selected = [e for e in events if e["opposite"] and e["core_n"] >= 4]
    if not selected:
        return []
    # Rebuild segment geometry in each intact span. Never pool locations
    # across damaged frames when fitting the body model.
    raw = {k: np.full_like(t.com, np.nan) for k in PRIORS}
    for a, b in m.pieces(t.f["span"] >= 0, t.f["cut_edges"]):
        if not any(a <= e["core_start"] and e["core_end"] <= b for e in selected):
            continue
        body = segment_geometry(m, slice(a, b))
        for key in PRIORS:
            centers, mass, _ = prior_inputs(body, key)
            raw[key][a:b] = np.einsum("nkj,k->nj", centers, mass / mass.sum())
    points = np.column_stack((t.f["grounded"][:, foot_ids(t.f)], t.x["strict_on"]))
    reports = []
    for e in selected:
        a, b = e["start"], e["end"]
        u, v = e["core_start"], e["core_end"]
        sl = slice(u, v)
        np.testing.assert_allclose(raw["reference"][sl], t.com[sl], atol=1e-11, rtol=0)
        if not np.isfinite(raw["reference"][sl]).all():
            raise ValueError("no phase-local measurements")
        matches = near_ends(t, a, b, u, v, e["prev"], e["next"], boundary_points=points)
        summary = dict(
            start=a,
            end=b,
            core_start=u,
            core_end=v,
            anchored=e["arc_flanks"],
            same_point=int(matches),
            all_heights=e["core_all_models"],
            strict_position=e["strict_arc"],
        )
        votes = {}
        for k, p in raw.items():
            rms, az, rel = arc_fit(p[sl], m.dt)
            acc = fitted_demand(p[sl], m.dt)
            norm = np.linalg.norm(acc)
            votes[k] = int(rms <= 0.002 and rel <= 0.35 and abs(az + G) <= 0.35 * G)
            summary["fit_" + k] = finite(norm)
            if k == "reference":
                peak = np.linalg.norm(
                    np.diff(p[sl], n=2, axis=0) / (m.dt**2 * G) + [0, 0, 1], axis=1
                ).max()
                summary.update(
                    fit_horizontal=finite(np.linalg.norm(acc[:2])),
                    fit_vertical=finite(abs(acc[2])),
                    vertical=int(abs(acc[2]) <= LIMIT),
                    curvature=int(norm <= LIMIT),
                    every_step=int(peak <= LIMIT),
                    peak_mg=finite(peak),
                )
        if votes["reference"] != e["arc_review"]:
            raise ValueError("reference prior mismatch")
        summary.update({"arc_" + k: vote for k, vote in votes.items()})
        summary.update(
            all_priors=int(all(votes.values())),
            all_curvatures=int(
                all(np.linalg.norm(fitted_demand(p[sl], m.dt)) <= LIMIT for p in raw.values())
            ),
        )
        reports.append(summary)
    return reports


def complete_only(base, keep, cuts):
    """Discard partial additions and additions at the boundaries of the take."""
    result = base.copy()
    for _, a, b, _, cut in gap_runs(base, cuts):
        if not cut and keep[a:b].all():
            result[a:b] = True
    return result


def variants(t, events, reports):
    masks = replay_arms(t, events)
    for name in (
        "ignore_empty",
        "ignore_supported",
        "ignore_all_force",
        "ignore_flight",
        "three_point",
        "arc_core",
        "arc_event",
        "arc_anchored",
        "alternating",
    ):
        yield name, masks[name]
    for name, y in threshold_masks(t):
        yield name, y
        if name.startswith("threshold_") and name != "threshold_14":
            yield name + "_whole", complete_only(t.keep, y, t.cuts)
    for option in FILTERS:
        y = t.keep.copy()
        for r in reports:
            if r["anchored"] and r[option]:
                y[r["start"] : r["end"]] = True
        if np.any(y & ~masks["arc_anchored"]):
            raise ValueError("unpaired condition")
        yield "anchor_" + option, y


def one(m, t):
    events = list(episode_features(t))
    reports = compare_priors(m, t, events)
    rows = []
    for name, mask in variants(t, events, reports):
        if (mask & ~t.keep & ~t.schedule.gate).any():
            raise ArithmeticError("changed non-force decision")
        stat = joins(t.keep, mask, t.cuts)
        rows.append(dict(take=m.take, method=name, **summarize(mask, t.cuts), **stat))
    return rows, [dict(take=m.take, **r) for r in reports]


def study(archive, root, dest):
    if dest.exists():
        raise FileExistsError(dest)
    source = verify_audit(root / AUDIT)
    if source["archive_sha256"] != ARCHIVE_SHA256 or source["source"] != digest(
        root / "bridge-r1/checksums.json"
    ):
        raise ValueError("incompatible study")
    env = environment()
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("source inventory")
    rows, priors = [], []
    for r in records.values():
        if r["family"] != "run":
            continue
        m, _ = load(archive, r["member"])
        if m.sha256 != r["sha256"] or m.take != r["take"]:
            raise ValueError("source mismatch")
        original = load_arrays(root / "bridge-r1/masks" / (m.take + ".npz"))
        data, detail = one(m, trace(m, original))
        rows.extend(data)
        priors.extend(detail)
    if len(priors) != 96 or len({r["take"] for r in rows}) != 4:
        raise ValueError("changed study denominator")
    dest.mkdir(parents=True, exist_ok=False)
    table(dest, "by_take", rows)
    table(dest, "summary", grouped(rows, ("method",), skip=("take",)))
    table(dest, "priors", priors)
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="run_sensitivity",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / AUDIT / "checksums.json"),
            priors=list(PRIORS),
            fixed="bridge-r1",
            events=len(priors),
            rows=len(rows),
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    study(args.archive, args.root, args.dest)
