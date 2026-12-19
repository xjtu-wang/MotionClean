"""Deterministic paired FK controls for B, using only the supplied demo skeleton.

Geometric witnesses and exactly static or ballistic constructions have known
properties. The generated scenes have no measured loads, video or human labels.
They cannot establish performance on a source collection.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from .build_views import flat_mask
from .dynamics import Contact, G, human_segments, solve_frame
from .geometry import INTERACTIONS, body_sites
from .ingest import Node, forward, load_bvh
from .scene_scan import B_ABLATIONS, B_VARIANTS, classify, scene_scan
from .training import center_mask

CASES = (
    "rear_seat",
    "squat",
    "squat_reach",
    "single_lift",
    "alternating_lift",
    "stairs",
    "flat_steps",
    "stairs_no_return",
    "jump_up",
    "ballistic",
    "hover",
    "static",
    "slide",
    "ground_hands",
    "table_hands",
    "braking",
    "wall",
    "mime",
    "push",
    "pull",
    "carry",
    "remote",
    "deep",
    "lag",
    "tangential",
)


def _ramp(t, start, width):
    x = np.clip((t - start) / width, 0, 1)
    return x * x * (3 - 2 * x)


@lru_cache(maxsize=1)
def _template():
    path = Path(__file__).resolve().parents[1] / "Motion-Curation-v3" / "synthetic.bvh"
    return load_bvh(path)


def _motion(m, nodes, raw, fps):
    frames = np.arange(len(raw))
    p, q, r, valid = forward(nodes, raw, 1, "Z")
    return replace(
        m,
        nodes=nodes,
        raw=raw,
        time=frames / fps,
        frames=frames,
        xyz=p,
        local=q,
        world=r,
        valid=valid,
        dt=1 / fps,
        sha256=hashlib.sha256(repr((nodes, fps)).encode() + raw.tobytes()).hexdigest(),
        source="synthetic",
        take="C1",
        parent_take="C1",
    )


def with_box(m, center, extent):
    """Attach a separate rigid box without editing any human channel."""
    index = len(m.nodes)
    nodes = list(m.nodes)
    nodes.append(Node(f"Box{index}", 0, (0.0, 0.0, 0.0), ("Xposition", "Yposition", "Zposition")))
    for i, sign in enumerate(product((-1, 1), repeat=3)):
        offset = tuple(np.asarray(extent) * sign)
        nodes.append(Node(f"Corner{index}_{i}_tip", index, offset, ()))
    return _motion(m, tuple(nodes), np.column_stack((m.raw, center)), 1 / m.dt)


def control_motion(case, fps=120):
    """Build from explicit joint angles and two-link leg IK at the requested rate."""
    if case not in CASES:
        raise ValueError(case)
    base = _template()
    nodes = (Node("Z_UP_WORLD_ORIGIN", -1, (0, 0, 0), ()),) + tuple(
        replace(node, name="Hips" if i == 0 else node.name, parent=node.parent + 1)
        for i, node in enumerate(base.nodes)
    )
    duration = (
        9
        if case in {"single_lift", "alternating_lift", "stairs", "flat_steps", "stairs_no_return"}
        else 6
    )
    t = np.arange(round(duration * fps)) / fps
    channels = [(node.name, channel) for node in nodes for channel in node.channels]
    raw = np.zeros((len(t), len(channels)))

    def rotate(joint, angle):
        raw[:, channels.index((joint, "Xrotation"))] = angle

    def leg(side, y, z):
        delta = y - raw[:, 1]
        height = raw[:, 2] - z - 0.08
        reach = np.hypot(delta, height) / 0.86
        if np.max(reach) > 1 + 1e-9:
            raise ValueError("control would stretch the leg")
        theta = np.rad2deg(np.arctan2(delta, height))
        phi = np.rad2deg(np.arccos(np.clip(reach, 0, 1)))
        rotate(side + "Hip", theta + phi)
        rotate(side + "Knee", -2 * phi)
        rotate(side + "Ankle", phi - theta)

    raw[:, 2] = 0.94
    sides = ("Left", "Right")
    if case in ("rear_seat", "squat", "squat_reach"):
        u = _ramp(t, 1.2, 1.15) - _ramp(t, 3.65, 1.15)
        raw[:, 1] = -(0.43 if case == "rear_seat" else 0.18) * u
        raw[:, 2] -= 0.42 * u
        spine = -(44 if case != "rear_seat" else 0) * u
        rotate("Spine", spine)
        for side in sides:
            leg(side, 0, 0)
            reach = u if case == "squat_reach" else 0
            rotate(side + "Shoulder", 28 + 62 * reach - spine)
            rotate(side + "Elbow", 35 * (1 - reach))
    elif case in ("single_lift", "alternating_lift"):
        lift = [_ramp(t, 1.65, 0.40) - _ramp(t, 2.71, 0.40), np.zeros_like(t)]
        if case == "alternating_lift":
            lift[1] = _ramp(t, 6.25, 0.40) - _ramp(t, 7.31, 0.40)
        raw[:, 2] -= 0.01147 * (lift[0] + lift[1])
        for side, u in zip(sides, lift):
            leg(side, 0, 0.199 * u)
    elif case in ("stairs", "stairs_no_return", "flat_steps"):
        ankle_y, ankle_z = [], []
        for i in range(2):
            up = _ramp(t, 1.1 + 0.65 * i, 0.5)
            forward = _ramp(t, 3 + 0.75 * i, 0.60)
            down = _ramp(t, 5.65 + 0.65 * i, 0.50)
            ankle_y.append(0.18 * up + 0.38 * forward + 0.18 * down)
            level = 0 if case == "flat_steps" else 0.18
            ankle_z.append(level * (up - (0 if case == "stairs_no_return" else down)))
        raw[:, 1] = np.mean(ankle_y, axis=0)
        raw[:, 2] = 0.88 + np.minimum(*ankle_z)
        for side, y, z in zip(sides, ankle_y, ankle_z):
            leg(side, y, z)
    elif case in ("ballistic", "jump_up", "hover"):
        tau = np.clip(t - 2, 0, 0.5)
        if case == "hover":
            raw[:, 2] += 0.30 * (_ramp(t, 2, 0.15) - _ramp(t, 2.35, 0.15))
        else:
            raw[:, 2] += 0.5 * G * tau * (0.5 - tau) + (0.24 if case == "jump_up" else 0) * (tau / 0.5)
    elif case in ("slide", "static"):
        omega = 2 * np.pi / 3
        if case == "slide":
            raw[:, 0] = 0.24 / omega * (1 - np.cos(omega * t))
    elif case in ("table_hands", "ground_hands"):
        raw[:, 2] = 0.5384 + (0.30 if case == "table_hands" else 0)
        rotate("Spine", -90)
        for side in sides:
            rotate(side + "Shoulder", 90)
            leg(side, 0, 0)
    else:
        move = _ramp(t, 1.5, 1.0)
        if case == "pull":
            move = 1 - move
        if case == "tangential":
            move *= 0
        if case == "braking":
            move -= _ramp(t, 2.5, 1.0)
        raw[:, 1] = 0.24 * move
        raw[:, 2] = 0.885
        for side in sides:
            rotate(side + "Shoulder", 60)
            rotate(side + "Elbow", 30)
            leg(side, 0, 0)

    m = _motion(base, nodes, raw, fps)
    if case not in (
        "table_hands",
        "push",
        "pull",
        "carry",
        "wall",
        "remote",
        "deep",
        "lag",
        "tangential",
    ):
        return m
    sites, _, kinds, _ = body_sites(m)
    center = sites[:, kinds == "palm"].mean(1)
    if case == "table_hands":
        center[:, 2] = 0.15
        return with_box(m, center, (0.40, 0.18, 0.15))
    center[:, 1] += 0.24
    if case == "carry":
        return with_box(m, center, (0.36, 0.24, 0.25))
    center[:, 2] = 0.75
    if case == "wall":
        center[:] = center[-1]
    elif case == "remote":
        center[:, 1] += 0.10
    elif case == "deep":
        center[:, 1] -= 0.14
    elif case == "lag":
        center = center[np.maximum(0, np.arange(len(t)) - round(0.40 * fps))]
    elif case == "tangential":
        center[:, 0] = 0.2 * (t - 3.0)
    return with_box(m, center, (0.36, 0.24, 0.75))


def static_witness(m):
    """Independent zero-moment test for exactly static known poses only."""
    centers, mass = human_segments(m, slice(None))
    sl = (m.time >= 2.4) & (m.time < 3.6)
    if not sl.any() or np.ptp(centers[sl], axis=0).max() > 1e-9:
        raise ValueError("requires an exactly stationary control")
    idx = int(np.flatnonzero(sl)[0])
    p = centers[idx]
    com = mass @ p / mass.sum()
    factors = np.arange(2 ** len(mass))[:, None] >> np.arange(len(mass)) & 1
    w = mass[None, :] * (0.7 + 0.6 * factors)
    y = (w @ p[:, 1]) / w.sum(1)
    feet = [Contact(np.array([x, y, 0.0])) for x in (-0.125, 0.125) for y in (-0.05, 0.16)]
    hip = m.xyz[idx, m.root]
    seat = Contact(hip - np.array([0.0, 0.0, 0.105]))
    wrong = Contact(seat.point + np.array([0, 0, 1.0]))

    def residual(extra, angular):
        return solve_frame(com, np.zeros(3), angular, feet + extra, 1.7)["residual"]

    return dict(
        com_y_m=float(com[1]),
        mass_variants=len(w),
        com_y_bounds_m=[float(y.min()), float(y.max())],
        feet_force_only=residual([], None),
        seat_force_only=residual([seat], None),
        feet_known_static=residual([], np.zeros(3)),
        seat_known_static=residual([seat], np.zeros(3)),
        wrong_height_without_geometry=residual([wrong], np.zeros(3)),
    )


def control_rows(fps_values=(30, 60, 120), variants=B_VARIANTS + B_ABLATIONS):
    """One paired row per case, sample rate and detector; no empirical rates."""
    results = []
    for fps in fps_values:
        for case in CASES:
            m = control_motion(case, fps)
            # A is held at a clean mask so each arm sees identical source frames.
            f, evidence = scene_scan(m, np.zeros(len(m.frames), np.int8))
            witness = static_witness(m) if case in ("rear_seat", "squat") else None
            for variant in variants:
                z = {**f, **classify(f, variant=variant)}
                flat = flat_mask(z)
                centers = center_mask(z, flat, constant_plane=True)
                bits = z["interaction_bits"]
                counts = {name: int((bits & (1 << i) != 0).sum()) for i, name in enumerate(INTERACTIONS)}
                results.append(
                    dict(
                        case=case,
                        variant=variant,
                        fps=fps,
                        source="synthetic",
                        authority="regression_only",
                        evidence="constructed_fk",
                        source_sha256=m.sha256,
                        samples=len(m.frames),
                        tracked_box=bool(m.props),
                        terrain=evidence["fits"][0]["terrain"],
                        unknown_terrain_frames=int((z["terrain"] == 0).sum()),
                        terrain_transition=int(z["edge"].sum()),
                        compatible=int((z["support"] == 2).sum()),
                        support_review=int((z["support"] == 1).sum()),
                        conflict=int(z["conflict"].sum()),
                        policy_review=int(z["policy_review"].sum()),
                        asset_review=int(z["asset_review"].sum()),
                        prop_incomplete=int(z["prop_incomplete"].sum()),
                        paired_reach=int(f["paired_reach"].sum()),
                        interaction_unknown=int((~z["interaction_observed"] & (bits == 0)).sum()),
                        interacting=int((bits != 0).sum()),
                        proposal=int(z["hoi_proposal"].sum()),
                        terrain_proposal=int(z["terrain_proposal"].sum()),
                        flat=int(flat.sum()),
                        centers=int(centers.sum()),
                        flat_s=float(flat.sum() * m.dt),
                        center_s=float(centers.sum() * m.dt),
                        v4_review=int(z["v4_review"].sum()),
                        v4_seat=int(f["v4_seat"].sum()),
                        v4_jump=int(f["v4_jump"].sum()),
                        v4_step=int(f["v4_step"].sum()),
                        v4_platform=int(f["v4_platform"].sum()),
                        slide_review=int(f["slide_review"].sum()),
                        flight=int(f["flight"].sum()),
                        static_control=witness,
                        **counts,
                    )
                )
    return results
