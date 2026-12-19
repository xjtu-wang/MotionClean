"""Repeatable paired probes on one pinned development take. Never changes source BVHs."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from .build_views import build_views, flat_mask
from .core import write
from .dynamics import Contact, G, solve_frame, wrench_matrix, wrench_target
from .geometry import body_sites, prop_geometry
from .ingest import forward
from .inventory import environment, frozen, load_source
from .quality_scan import features, quality_scan
from .scene_scan import classify, scene_scan
from .training import Windows, adapt, center_mask

J1 = "a899d5f41b9fde38954df8361ec219200f1830581152a589b5c093e29c8263c9"


def from_raw(m, raw):
    pos, q, R, valid = forward(m.nodes, raw, m.scale, m.up)
    return replace(m, xyz=pos, local=q, world=R, valid=valid, raw=raw)


def hide_props(m):
    """Remove unrelated object subtrees while preserving all human channels."""
    keep = set(m.human)
    i = m.root
    while i != -1:
        keep.add(i)
        i = m.nodes[i].parent
    idx = sorted(keep)
    record = {i: j for j, i in enumerate(idx)}
    nodes = tuple(replace(m.nodes[i], parent=record.get(m.nodes[i].parent, -1)) for i in idx)
    return replace(
        m, nodes=nodes, xyz=m.xyz[:, idx], world=m.world[:, idx], local=m.local[:, idx], raw=None
    )


def box_edits(m):
    assert m.sha256 == J1 and m.names[m.props[0]] == "Box_Large" and m.up == "Z" and m.scale == 1
    col = sum(len(node.channels) for node in m.nodes[: m.props[0]])
    assert col == 90 and m.nodes[m.props[0]].channels[0] == "Xposition"
    yield "original", m
    yield "hidden", hide_props(m)
    for offset in (0.10, -0.50, 1.5):
        x = m.raw.copy()
        x[:, col] += offset
        yield f"x{offset:+.2f}", from_raw(m, x)
    x = m.raw.copy()
    x[:, col:] = x[np.maximum(0, np.arange(len(x)) - 60), col:]
    yield "lag60", from_raw(m, x)
    x = m.raw.copy()
    x[301, col] = np.nan
    yield "prop_nan301", from_raw(m, x)
    for index in (198, 779, slice(202, 988, 9)):
        x = m.raw.copy()
        x[index, col] = np.nan
        yield ("gaps9" if isinstance(index, slice) else f"prop_nan{index}"), from_raw(m, x)
    sub = m.select(slice(350, 410))
    x = np.repeat(m.raw[350:351], 60, axis=0)
    fixed = from_raw(sub, x)
    points, _, kinds, _ = body_sites(fixed)
    x[:, col] = points[:, kinds == "palm", 0].max(1) + 0.391
    x[:, col + 1] = fixed.xyz[:, fixed.root, 1] + 0.2 * (fixed.time - fixed.time.mean())
    x[:, col + 2] = 0.508
    x[:, col + 3 : col + 6] = 0
    yield "tangential", from_raw(sub, x)


def overlap_control(original, changed, core, unknown, dt):
    """A new center can be outside the original proposal but depend on its interior."""
    w = Windows.from_seconds(dt)
    new = changed & ~original
    j = np.flatnonzero(new)
    a = j - w.history - w.derivative
    b = j + w.future + w.derivative + 1
    if np.any(a < 0) or np.any(b > len(core)):
        raise ValueError("center lacks source context")
    sums = np.r_[0, np.cumsum(core, dtype=int)]
    count = sums[b] - sums[a]
    return dict(
        gained_n=int(new.sum()),
        gained_unknown_n=int((new & unknown).sum()),
        gained_center_in_original_core=int((new & core).sum()),
        gained_window_touches_original_core=int((count > 0).sum()),
        max_overlap_frames=int(count.max(initial=0)),
        gained_window_overlap_s=float((count > 0).sum() * dt),
    )


def _counts(meta, m, f, variant="G+D+V"):
    z = {**f, **classify(f, variant=variant), "valid": m.valid}
    flat = [r for r in adapt(build_views(meta, z)) if r["view"] == "flat_candidate"]
    bits = z["interaction_bits"]
    push = bits & 4 != 0
    d = dict(
        samples=len(bits),
        human_valid=m.valid.sum(),
        quality_pass=(z["quality"] == 0).sum(),
        compatible=(z["support"] == 2).sum(),
        conflict=z["conflict"].sum(),
        interacting=(bits != 0).sum(),
        flat=sum(r["end"] - r["start"] for r in flat),
        centers=sum(r["center_end"] - r["center_start"] for r in flat if r["center_start"] is not None),
        push=push.sum(),
        pull=((bits & 8) != 0).sum(),
        both=(push & (bits & 8 != 0)).sum(),
        asset_review=z.get("asset_review", np.zeros(len(bits), bool)).sum(),
    )
    if len(m.props) == 1 and m.valid.all():
        data = prop_geometry(m, m.props[0], slice(None))
        if data is not None:
            center, rot, _, half = data

            def signed(p):
                q = np.abs((p - center[:, None]) @ rot) - half
                return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)

            hands = signed(f["sites"][:, f["kinds"] == "palm"])
            arms = signed(m.xyz[:, [i for i in m.human if m.names[i].endswith(("Arm", "Shoulder"))]])
            depth = hands.min(1) < -0.10
            remote = np.minimum(arms.min(1), hands.min(1)) > 0.08
            d.update(push_deep=(push & depth).sum(), push_remote=(push & remote).sum())
    return d


def probe(m):
    meta = dict(m.metadata(), split="development", family="control", difficulty="control")
    edits = {}
    baseline = None
    for key, changed in box_edits(m):
        a = quality_scan(features(changed))
        f, _ = scene_scan(changed, a["mask"], cut_edges=a["cut_edges"])
        d = _counts(meta, changed, f)
        if key == "original":
            baseline = f
        if key != "tangential":

            def flat_centers(cache):
                return center_mask(
                    cache,
                    (cache["quality"] == 0) & cache["valid"] & flat_mask(cache),
                    constant_plane=True,
                )

            d["window_comparison"] = overlap_control(
                flat_centers(baseline),
                flat_centers(f),
                baseline["interaction_bits"] != 0,
                ~f["interaction_observed"] & (f["interaction_bits"] == 0),
                m.dt,
            )
            d["human_changed"] = np.sum(
                ~np.isclose(m.xyz[:, m.human], changed.xyz[:, changed.human]).all((1, 2))
            )
            d["dynamic_changed"] = np.sum(~np.isclose(f["dynamic"], baseline["dynamic"], equal_nan=True))
        edits[key] = d
    rot = Rotation.from_euler("z", 30, degrees=True).as_matrix()
    rotated = replace(m, world=rot @ m.world, xyz=m.xyz @ rot.T, raw=None)
    changed, _ = scene_scan(rotated, quality_scan(features(rotated))["mask"])
    flips = {
        arm: (
            classify(baseline, variant=arm)["support"] != classify(changed, variant=arm)["support"]
        ).sum()
        for arm in ["S", "G", "G+D", "G+D+V"]
    }
    offsets = []
    for i in range(10):
        y = m.select(slice(i, None))
        f, _ = scene_scan(y, quality_scan(features(y))["mask"])
        at = 634 - i
        offsets.append(
            dict(
                offset=i,
                status=f["d_status"][at],
                residual=f["dynamic"][at] if np.isfinite(f["dynamic"][at]) else None,
                flagged=bool(classify(f, variant="G+D")["conflict"][at]),
                **_counts(meta, y, f, "G+D"),
            )
        )
    return dict(sha256=m.sha256, object_edits=edits, yaw30_support_flips=flips, dynamics_offsets=offsets)


def solver_controls():
    origin = Contact(np.zeros(3))
    c = np.array([0.0, 0.0, 0.8])
    A, _ = wrench_matrix(c, [origin], 1.7, False)
    rows = []
    for amp in (0.64, 0.70, 0.735):
        values = []
        for angle in np.arange(0, 360, 0.5):
            a = Rotation.from_euler("z", angle, degrees=True).apply([amp * G, 0.0, 0.0])
            b = wrench_target(a, None, 1.7)
            ref = lsq_linear(A, b, bounds=(0, np.inf), method="bvls")
            assert ref.success
            ans = solve_frame(c, a, None, [origin], 1.7)
            values.append([ans["residual"], np.linalg.norm(ref.fun)])
        y = np.asarray(values)
        rows.append(
            dict(
                tangent_g=amp,
                n=len(y),
                min=y.min(0),
                max=y.max(0),
                angle22_5=y[45],
                circular_max_error=float(np.abs(y[:, 0] - (amp - 0.6) / np.hypot(1, 0.6)).max()),
                different_side_of_014=np.sum((y[:, 0] > 0.14) != (y[:, 1] > 0.14)),
                circular=(amp - 0.6) / np.hypot(1, 0.6),
            )
        )
    c = np.array([-0.25, 0.0, 0.8])
    feet = [Contact(np.array([x, 0.0, 0.0])) for x in (-0.1, 0.1)]
    seats = {}
    for key, position in (
        ("feet", None),
        ("rear", [-0.30, 0, 0.45]),
        ("front", [0.30, 0, 0.45]),
        ("high", [-0.30, 0, 1.35]),
    ):
        contacts = feet + ([Contact(np.array(position))] if position else [])
        seats[key] = [
            solve_frame(c, np.zeros(3), ldot, contacts, 1.7)["residual"] for ldot in (None, np.zeros(3))
        ]
    return dict(
        angular_order=["implementation", "optimal_octagon"],
        angular=rows,
        seat_order=["force_only", "known_zero_ldot"],
        seat=seats,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "root", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    meta = next(r for r in frozen(args.run) if r["sha256"] == J1)
    if meta["split"] != "development":
        raise ValueError("J1 must stay in development")
    write(
        args.out,
        dict(
            environment=environment(),
            solver=solver_controls(),
            development=probe(load_source(args.root, meta)),
        ),
    )
