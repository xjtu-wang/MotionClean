"""Paired contact substitutions on generated centroidal and landmark tracks.

The equations are instantaneous. Contact is geometric, including unloaded sites.
G gets only the landmark observations. The evaluator supplies the same analytic
trajectory and solver settings to both arms afterward. No motion labels, trained
policies, measured forces or estimated human inertias enter these comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .controls import Constraint
from .core import digest, encode, lines, write
from .dynamics import Contact, G, impulse, solve_frame
from .geometry import TERRAINS
from .ingest import Motion, Node
from .inventory import environment
from .scene_controls import control_motion, static_witness
from .scene_scan import SceneConfig, replay_dynamics, scene_features

HEIGHT = 1.70
RATES = (30, 60, 120)
SETTINGS = {
    "default": SceneConfig(),
    "low_friction": SceneConfig(friction=0.10),
    "tight_height": SceneConfig(tolerance=0.020),
}
MODES = ("force_only", "known_moment", "strict_static")
SITES = tuple(
    side + joint
    for side in ("Left", "Right")
    for joint in ("SoleHeel_Estimated", "SoleToe_Estimated", "Hand", "Knee")
)
FEET = [0, 1, 4, 5]
PALMS = [2, 6]
KNEES = [3, 7]
CASES = (
    "standing",
    "rear_offset",
    "braking",
    "forward_start",
    "angular_balance",
    "unknown_inertia",
    "aligned_limit",
    "rotated_limit",
    "jump",
    "short_jump",
    "high_hover",
    "low_hover",
    "handoff",
    "fast_handoff",
    "slow_handoff",
    "no_plane",
    "ground_palms",
    "raised_palms",
    "ground_knees",
    "common_slide",
    "anchored_slide",
)


@dataclass(frozen=True)
class Trace:
    case: str
    fps: int
    time: np.ndarray
    com: np.ndarray
    velocity: np.ndarray
    acc: np.ndarray
    ldot: np.ndarray | None
    sites: np.ndarray
    touching: np.ndarray
    events: dict[int, str]
    required_cop: np.ndarray
    within_patch: np.ndarray | None
    work_min: np.ndarray
    yaw_deg: float


def _rise(t, width):
    """C2 ramp and its first two derivatives, constant outside the transition."""
    u = np.clip(t / width, 0, 1)
    return np.array(
        [
            u**3 * (10 - 15 * u + 6 * u**2),
            30 * u**2 * (1 - u) ** 2 / width,
            60 * u * (1 - u) * (1 - 2 * u) / width**2,
        ]
    )


def make_trace(case, fps):
    """Prescribed motions of a centroidal model and independent point sites.

    All support footprints are symmetric about y=0 except the single-foot
    transfer. The known transfer moment explicitly moves the required CoP to
    that supporting foot. The planar feasibility witness is computed before
    any rigid rotation and without consulting the contact detector or solver.
    """
    if case not in CASES or fps not in RATES:
        raise ValueError("unknown synthetic case or rate")
    launch = case in (
        "braking",
        "forward_start",
        "angular_balance",
        "unknown_inertia",
        "aligned_limit",
        "rotated_limit",
    )
    duration = 0.4 if launch else 1.2
    t = np.arange(round(duration * fps) + 1) / fps
    n = len(t)
    c, v, a, dl = (np.zeros((n, 3)) for _ in range(4))
    c[:, 2] = 0.8
    p = np.zeros((n, len(SITES), 3))
    on = np.zeros(p.shape[:2], bool)
    on[:, FEET] = True
    site_vx = np.zeros_like(on, dtype=float)
    for side, i in ((1, 0), (-1, 4)):
        p[:, i : i + 2] = [[-0.10, side * 0.04, 0], [0.10, side * 0.04, 0]]
        p[:, i + 2] = [0.65, side * 0.16, 0.65]
        p[:, i + 3] = [0.35, side * 0.10, 0.42]
    events = {}
    yaw = 0.0
    if case == "rear_offset":
        c[:, 0] = -0.25
    elif launch:
        brake = case in ("braking", "unknown_inertia")
        critical = case in ("aligned_limit", "rotated_limit")
        ax = G * (-0.25 if brake else 0.735 if critical else 0.25)
        tau = t - 0.2
        v0 = 0.0 if critical else abs(ax) * 0.2
        c[:, 0] = (-0.2 if brake else 0.0) + v0 * tau + 0.5 * ax * tau**2
        v[:, 0] = v0 + ax * tau
        a[:, 0] = ax
        if critical or case == "angular_balance":
            dl[:, 1] = -0.8 * ax
        if case == "rotated_limit":
            yaw = 22.5
    elif case in ("jump", "short_jump"):
        start = round(0.4 * fps)
        stop = start + (round(0.4 * fps) if case == "jump" else fps // 15)
        events = {start: "takeoff", stop: "landing"}
        air = slice(start + 1, stop)
        tau = t[air] - t[start]
        flight = t[stop] - t[start]
        rise = 0.5 * G * tau * (flight - tau)
        c[air, 2] += rise
        p[air, :, 2] += rise[:, None]
        v[air, 2] = G * (0.5 * flight - tau)
        a[air, 2] = -G
        on[air] = False
    elif case in ("high_hover", "low_hover"):
        height = 0.18 if case == "high_hover" else 0.032
        z, vz, az = height * (_rise(t - 0.3, 0.2) - _rise(t - 0.7, 0.2))
        c[:, 2] += z
        v[:, 2], a[:, 2] = vz, az
        p[:, :, 2] += z[:, None]
        on[(t > 0.3) & (t < 0.9)] = False
    elif case == "no_plane":
        # No preceding or subsequent footfall. Height cannot be recovered by G.
        c[:, 0] = 0.45 * t
        v[:, 0] = 0.45
        p[:, :, 0] += c[:, 0, None]
        p[:, :, 2] += 0.12
        on[:] = False
    elif case.endswith("handoff"):
        # One foot touches at every sample. Low-pass site velocities can
        # suppress both proposals at the instant of a rapid change of support.
        width = {"fast_handoff": 0.10, "handoff": 0.14, "slow_handoff": 0.20}[case]
        p[:, 0:2, 2] += 0.16 * _rise(t - 0.6, width)[0, :, None]
        p[:, 4:6, 2] += 0.16 * _rise(0.6 - t, width)[0, :, None]
        on[:, 0:2] = (t <= 0.6)[:, None]
        on[:, 4:6] = (t >= 0.6)[:, None]
        dl[:, 0] = 0.04 * G * np.sign(0.6 - t)
    elif case in ("ground_palms", "raised_palms", "ground_knees"):
        knee = case == "ground_knees"
        which = KNEES if knee else PALMS
        c[:, 0] = 0.25 if knee else 0.40
        p[:, which, 2] = 0.032 if case == "raised_palms" else 0.0
        on[:, which] = case != "raised_palms"
    elif case in ("common_slide", "anchored_slide"):
        w = 2 * np.pi / 3
        dx, speed = 0.24 / w * (1 - np.cos(w * t)), 0.24 * np.sin(w * t)
        c[:, 0] = 0.5 * dx
        v[:, 0] = 0.5 * speed
        a[:, 0] = 0.12 * w * np.cos(w * t)
        sliding = FEET if case == "common_slide" else FEET[:2]
        p[:, sliding, 0] += dx[:, None]
        site_vx[:, sliding] = speed[:, None]

    # For vertical free fall no CoP exists. A nonzero normal with no contact
    # cannot balance. The variable-width sliding footprint needs equal normal
    # weight on the left and right to keep the required lateral CoP at zero.
    normal = a[:, 2] + G
    supported = on.any(1) & (normal > 1e-12)
    supported[list(events)] = False
    cop = np.full((n, 2), np.nan)
    cop[supported] = (
        c[supported, :2]
        - (c[supported, 2, None] * a[supported, :2] + dl[supported][:, [1, 0]] * [1, -1])
        / normal[supported, None]
    )
    x_min = np.where(on, p[:, :, 0], np.inf).min(1)
    x_max = np.where(on, p[:, :, 0], -np.inf).max(1)
    if case == "anchored_slide":
        middle = p[:, FEET, 0].mean(1)
        x_min, x_max = middle - 0.1, middle + 0.1
    y_min = np.where(on, p[:, :, 1], np.inf).min(1)
    y_max = np.where(on, p[:, :, 1], -np.inf).max(1)
    inside = supported & (cop[:, 0] >= x_min - 1e-10) & (cop[:, 0] <= x_max + 1e-10)
    inside &= (cop[:, 1] >= y_min - 1e-10) & (cop[:, 1] <= y_max + 1e-10)
    work = np.where(on, site_vx * a[:, 0, None], np.inf).min(1)
    work[~supported] = np.nan
    if yaw:
        cos, sin = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        turn = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])
        c, v, a, dl, p = (arr @ turn.T for arr in (c, v, a, dl, p))
        cop = cop @ turn[:2, :2].T
    if case == "unknown_inertia":
        dl = None
        cop[:] = np.nan
        inside = None
    return Trace(case, fps, t, c, v, a, dl, p, on, events, cop, inside, work, yaw)


def _markers(trace):
    """Marker-only rig. No contact labels, mass model or semantic filename are visible to G."""
    n = len(trace.time)
    xyz = np.zeros((n, 1 + len(SITES), 3))
    xyz[:, 0] = trace.sites[:, FEET].mean(1) + [0, 0, 0.90]
    xyz[:, 1:] = trace.sites
    # Invert the detector's fixed landmark-to-surface offsets. No extra tip
    # or inferred heel is inserted into just one comparison arm.
    xyz[:, np.add(PALMS, 1), 2] += 0.026
    xyz[:, np.add(KNEES, 1), 2] += 0.055
    nodes = tuple(
        Node(name, -1 if i == 0 else 0, (0.0, 0.0, 0.0), ()) for i, name in enumerate(("Hips", *SITES))
    )
    return Motion(
        source="synthetic",
        take="markers",
        actor="synthetic",
        parent_take="markers",
        sha256=hashlib.sha256(trace.time.tobytes() + xyz.tobytes()).hexdigest(),
        dt=1 / trace.fps,
        scale=1.0,
        up="Z",
        nodes=nodes,
        frames=np.arange(n),
        time=trace.time,
        xyz=xyz,
        local=np.broadcast_to([0.0, 0.0, 0.0, 1.0], (*xyz.shape[:2], 4)),
        world=np.broadcast_to(np.eye(3), (*xyz.shape[:2], 3, 3)),
        valid=np.ones(n, bool),
    )


def infer(trace, cfg):
    """Use production G proposals. Supply the analytic trajectory only after the geometry fit."""
    m = _markers(trace)
    n = len(m.frames)
    f, _ = scene_features(m, np.zeros(n, np.int8), cfg)
    if tuple(f["names"]) != SITES or not np.allclose(f["sites"], trace.sites, rtol=0, atol=1e-12):
        raise ValueError("landmark mapping changed")
    f.update(
        com=trace.com,
        velocity=trace.velocity,
        acc=trace.acc,
        span_height=np.full(n, HEIGHT),
        derivative_ok=~np.isin(m.frames, list(trace.events)),
    )
    f.update(replay_dynamics(f, cfg, every_frame=True))
    availability = np.full(n, "observed", dtype="<U24")
    availability[~f["proposal_guard"]] = "proposal_guard"
    availability[(f["terrain"] != TERRAINS.index("single_plane")) | f["edge"]] = "unresolved_terrain"
    availability[~np.isfinite(f["plane"])] = "no_plane"
    f["availability"] = availability
    return f


def _contacts(trace, f, cfg, i, inferred):
    """None means unobservable geometry. An empty list is a measured absence of proposals."""
    if inferred and f["availability"][i] != "observed":
        return None
    mask = f["grounded"][i] if inferred else trace.touching[i]
    out = []
    for j in np.flatnonzero(mask):
        point = trace.sites[i, j].copy()
        if inferred:
            point[2] = f["plane"][i]
        out.append(Contact(point, mu=cfg.friction, name=SITES[j]))
    return out


def _static_windows(trace):
    """Require an entire stationary +/-100 ms neighbourhood and known angular balance."""
    n = len(trace.time)
    if trace.ldot is None:
        return np.zeros(n, bool)
    motion = np.column_stack((trace.velocity, trace.acc, trace.ldot))
    moving = ~np.isfinite(motion).all(1) | (np.abs(motion) > 1e-10).any(1)
    moving |= ~np.isfinite(trace.sites).all((1, 2))
    moving |= np.isin(np.arange(n), list(trace.events))
    changed = np.abs(np.diff(trace.sites, axis=0)).max(axis=(1, 2)) > 1e-10
    moving[1:] |= changed
    moving[:-1] |= changed
    radius = round(0.10 * trace.fps)
    stable = np.zeros(n, bool)
    stable[radius:-radius] = np.convolve(moving.astype(int), np.ones(2 * radius + 1), "valid") == 0
    return stable


def _expected(trace, i, mu, torque):
    """Independent continuous-cone existence test for the scripted point footprints."""
    if i in trace.events or (torque and trace.ldot is None):
        return None
    normal = trace.acc[i, 2] + G
    horizontal = np.linalg.norm(trace.acc[i, :2])
    if not trace.touching[i].any():
        return bool(
            abs(normal) < 1e-10
            and horizontal < 1e-10
            and (not torque or np.linalg.norm(trace.ldot[i]) < 1e-10)
        )
    return bool(
        normal > 0 and horizontal <= mu * normal + 1e-10 and (not torque or trace.within_patch[i])
    )


def _result(s, limit):
    value = s["residual"]
    ok = value is not None and np.isfinite(value)
    return dict(
        status=s["status"],
        solver=s.get("solver"),
        residual=value if ok else None,
        force=s["force_residual"] if ok else None,
        moment=s["moment_residual"] if ok else None,
        conflict=bool(value > limit) if ok else None,
        exact_fit=bool(value < 1e-7) if ok else None,
    )


def _pair(known, inferred, why):
    if known["residual"] is None:
        why = "known_solver_failure"
    elif inferred is not None:
        why = "paired" if inferred["residual"] is not None else "inferred_solver_failure"
    delta = inferred["residual"] - known["residual"] if why == "paired" else None
    return dict(status=str(why), known=known, inferred=inferred, delta=delta)


def _mode(trace, f, i, mode, points, static, cfg):
    torque = mode != "force_only"
    if i in trace.events:
        return dict(status="impulse_only")
    if torque and trace.ldot is None:
        return dict(status="unknown_inertia")
    if mode == "strict_static" and not static:
        return dict(status="not_stationary")
    dl = trace.ldot[i] if torque else None
    if mode == "strict_static":
        dl = np.zeros(3)

    def solve(contacts):
        if contacts is None:
            return None
        r = solve_frame(trace.com[i], trace.acc[i], dl, contacts, HEIGHT)
        return _result(r, cfg.dynamic_limit)

    known, inferred = (solve(arm) for arm in points)
    if not torque and inferred is not None:
        if inferred["status"] != f["d_status"][i] or (
            inferred["residual"] is not None
            and not np.isclose(inferred["residual"], f["dynamic"][i], rtol=0, atol=1e-9)
        ):
            raise ValueError("force replay diverged from production D")
    return dict(
        expected_fit=_expected(trace, i, cfg.friction, torque),
        **_pair(known, inferred, f["availability"][i]),
    )


def _finite(x):
    return x if np.isfinite(x).all() else None


def frame_rows(trace, f, cfg, setting):
    stationary = _static_windows(trace)
    for i, t in enumerate(trace.time):
        points = [_contacts(trace, f, cfg, i, arm) for arm in (False, True)]
        where = str(f["availability"][i])
        known = trace.touching[i]
        proposed = f["grounded"][i]
        observed = where == "observed"
        yield dict(
            case=trace.case,
            fps=trace.fps,
            setting=setting,
            frame=i,
            time_s=t,
            event=trace.events.get(i),
            observed=where,
            known=np.flatnonzero(known),
            inferred=np.flatnonzero(proposed) if observed else None,
            missing=np.flatnonzero(known & ~proposed) if observed else None,
            extra=np.flatnonzero(~known & proposed) if observed else None,
            plane_m=_finite(f["plane"][i]),
            terrain=TERRAINS[f["terrain"][i]],
            cop_xy_m=_finite(trace.required_cop[i]),
            contact_gap=f["contact_gap"][i],
            slide_review=f["slide_review"][i],
            slide_work_w_kg=_finite(f["slide_work_w_kg"][i]),
            analytic_min_work_w_kg=_finite(trace.work_min[i]),
            **{mode: _mode(trace, f, i, mode, points, stationary[i], cfg) for mode in MODES},
        )


def impact_rows(trace, f, cfg, setting):
    """Use the generating event times in both arms, never inferred event times."""
    half = max(1, round(0.035 * trace.fps))
    for i, event in trace.events.items():
        start, stop = i - half, i + half + 1
        if start < 0 or stop > len(trace.time) or sum(start <= j < stop for j in trace.events) != 1:
            raise ValueError("expected a complete single-impact window")
        sl = slice(start, stop)
        slots = [[_contacts(trace, f, cfg, j, arm) for j in range(start, stop)] for arm in (False, True)]
        reason = next((s for s in f["availability"][sl] if s != "observed"), "observed")
        # Only the two vertical ballistic constructions contain impulses.
        # Their angular momentum is generated as identically zero on both sides.
        if trace.ldot is None or np.any(trace.ldot[sl]):
            raise ValueError("impact momentum is unknown")
        for mode in MODES[:2]:
            L = np.zeros_like(trace.com[sl]) if mode == "known_moment" else None

            def measure(contacts):
                if any(row is None for row in contacts):
                    return None
                res = impulse(trace.com[sl], trace.velocity[sl], L, contacts, HEIGHT, trace.time[sl])
                return _result(res, cfg.dynamic_limit)

            known, inferred = (measure(track) for track in slots)
            duration = trace.time[stop - 1] - trace.time[start]
            yield dict(
                case=trace.case,
                fps=trace.fps,
                setting=setting,
                event=event,
                mode=mode,
                frame=i,
                start=start,
                end=stop,
                duration_s=duration,
                required_normal_ns_per_kg=trace.velocity[stop - 1, 2]
                - trace.velocity[start, 2]
                + G * duration,
                known_site_samples=sum(len(row) for row in slots[0]),
                inferred_site_samples=sum(len(row) for row in slots[1]) if inferred else None,
                **_pair(known, inferred, reason),
            )


def _ratio(a, b):
    return float(a / b) if b else None


def _site_errors(trace, f):
    available = f["availability"] == "observed"
    true = trace.touching[available]
    pred = f["grounded"][available]
    result = {}
    for name, ids in (("foot", FEET), ("palm", PALMS), ("knee", KNEES)):
        known, proposed = true[:, ids], pred[:, ids]
        found = (known & proposed).sum()
        result[name] = dict(
            available=known.size,
            unobserved=(~available).sum() * len(ids),
            known=known.sum(),
            proposed=proposed.sum(),
            matched=found,
            missed=(known & ~proposed).sum(),
            extra=(~known & proposed).sum(),
            precision=_ratio(found, proposed.sum()),
            recall=_ratio(found, known.sum()),
        )
    return dict(
        sites=result,
        observability=Counter(f["availability"].tolist()),
        no_site_when_touching=(true.any(1) & ~pred.any(1)).sum(),
        spurious_support=(~true.any(1) & pred.any(1)).sum(),
        mismatch_frames=(true != pred).any(1).sum(),
        known_frames=true.any(1).sum(),
        proposed_frames=pred.any(1).sum(),
        known_in_unobserved=trace.touching[~available].any(1).sum(),
        observed=int(available.sum()),
    )


def _mode_stats(records, mode):
    status = Counter(r[mode]["status"] for r in records)
    known = [r[mode] for r in records if r[mode].get("known", {}).get("residual") is not None]
    matched = [r[mode] for r in records if r[mode]["status"] == "paired"]
    delta = np.array([p["delta"] for p in matched])
    out = dict(
        status=status,
        known_n=len(known),
        paired_n=len(matched),
        unpaired_n=len(records) - len(matched),
        known_vs_analytic=sum(p["known"]["exact_fit"] != p["expected_fit"] for p in known),
        mean_delta=float(delta.mean()) if len(delta) else None,
        p95_abs_delta=float(np.quantile(np.abs(delta), 0.95)) if len(delta) else None,
        max_abs_delta=float(np.abs(delta).max()) if len(delta) else None,
    )
    for key in ("conflict", "exact_fit"):
        baseline = sum(p["known"][key] for p in matched)
        added = sum(not p["known"][key] and p["inferred"][key] for p in matched)
        lost = sum(p["known"][key] and not p["inferred"][key] for p in matched)
        out[key] = dict(
            known=baseline,
            inferred=baseline + added - lost,
            added=added,
            lost=lost,
            flip_fraction=_ratio(added + lost, len(matched)),
        )
    return out


def _matched_settings(base, variant, mode):
    """Sensitivity on identical frames, with losses of visibility outside the comparison."""
    a, b = ([x[mode] for x in records] for records in (base, variant))
    if len(a) != len(b) or any(
        (x["frame"], x["case"], x["fps"]) != (y["frame"], y["case"], y["fps"])
        for x, y in zip(base, variant)
    ):
        raise ValueError("unpaired settings")
    both = [(x, y) for x, y in zip(a, b) if x["status"] == y["status"] == "paired"]

    def changed(x):
        return x["known"]["conflict"] != x["inferred"]["conflict"]

    return dict(
        shared=len(both),
        lost=sum(x["status"] == "paired" for x in a) - len(both),
        gained=sum(x["status"] == "paired" for x in b) - len(both),
        neither=sum(x["status"] != "paired" and y["status"] != "paired" for x, y in zip(a, b)),
        default_flips=sum(changed(x) for x, _ in both),
        variant_flips=sum(changed(y) for _, y in both),
        lost_default_flips=sum(
            x["status"] == "paired" and y["status"] != "paired" and changed(x) for x, y in zip(a, b)
        ),
        changed_known=sum(x["known"]["conflict"] != y["known"]["conflict"] for x, y in both),
        changed_inferred=sum(x["inferred"]["conflict"] != y["inferred"]["conflict"] for x, y in both),
    )


def _controls(rates):
    """Intentional interventions and FK witnesses have separate denominators."""
    c = np.array([-0.25, 0.0, 0.8])
    feet = [Contact(np.array([x, y, 0.0])) for x in (-0.1, 0.1) for y in (-0.04, 0.04)]
    seat = Constraint("seat", "pelvis", (-0.30, 0.0, 0.45), (0.0, 0.0, 1.0), 10, 30, 0.6)
    observed = {"pelvis": seat.point}
    for name, h in (
        ("rear", seat),
        ("wrong_height", replace(seat, point=(-0.30, 0.0, 1.35))),
        ("wrong_side", replace(seat, point=(+0.30, 0.0, 0.45))),
        ("wrong_time", replace(seat, start=30, end=50)),
        ("wrong_body_site", replace(seat, body_site="wrist")),
    ):
        admitted = h.admit(20, observed)
        for mode, dl in (("force_only", None), ("known_moment", np.zeros(3))):

            def residual(extra):
                return solve_frame(c, np.zeros(3), dl, feet + extra, HEIGHT)["residual"]

            yield dict(
                source="controlled_substitution",
                case=name,
                mode=mode,
                admitted=bool(admitted),
                point=h.point,
                body_site=h.body_site,
                frame=20,
                interval=[h.start, h.end],
                flat=residual([]),
                gated=residual(admitted),
                ungated=residual([Contact(np.array(h.point), h.normal, h.mu)]),
            )
    for fps in rates:
        for case in ("rear_seat", "squat"):
            m = control_motion(case, fps)
            yield dict(
                source="constructed_fk_static_geometry",
                case=case,
                fps=fps,
                window_s=[2.4, 3.6],
                dynamic_truth=None,
                measured_load=None,
                **static_witness(m),
            )


def _summary(rows, impacts, settings, changes):
    results = {}
    for setting in settings:
        block = [r for r in rows if r["setting"] == setting]
        instant = [x for x in impacts if x["setting"] == setting]
        count = sum(r["frames"] for r in block)
        entry = dict(
            traces=len(block),
            frames=count,
            observed=sum(r["observed"] for r in block),
            contact_errors=sum(r["mismatch_frames"] for r in block),
            missing_all=sum(r["no_site_when_touching"] for r in block),
            spurious=sum(r["spurious_support"] for r in block),
        )
        for mode in MODES:
            stats = [r[mode] for r in block]
            paired = sum(z["paired_n"] for z in stats)
            flips = {k: sum(z["conflict"][k] for z in stats) for k in ("added", "lost")}
            entry[mode] = dict(
                paired_n=paired,
                unpaired_n=count - paired,
                reasons=sum((Counter(z["status"]) for z in stats), Counter()),
                known_vs_analytic=sum(z["known_vs_analytic"] for z in stats),
                conflict=flips,
                flip_fraction=_ratio(sum(flips.values()), paired),
            )
            if mode != "strict_static":
                entry[mode]["impact_status"] = Counter(x["status"] for x in instant if x["mode"] == mode)
            comparisons = [x[mode] for x in changes if x["setting"] == setting]
            if comparisons:
                entry[mode]["vs_default"] = {k: sum(x[k] for x in comparisons) for k in comparisons[0]}
        results[setting] = entry
    return dict(
        source="synthetic",
        authority="regression_only",
        settings=results,
        real_frames=0,
        measured_load_frames=0,
        unknown_human_prevalence=True,
    )


def experiment(out, rates=RATES, cases=CASES, settings=tuple(SETTINGS), *, terrain_mode="local"):
    """Write one new run. Existing evidence cannot be overwritten."""
    for values, permitted in ((rates, RATES), (cases, CASES), (settings, SETTINGS)):
        if not values or len(set(values)) != len(values) or not set(values).issubset(permitted):
            raise ValueError("empty, repeated or unsupported experimental factors")
    configs = {k: replace(SETTINGS[k], terrain_mode=terrain_mode) for k in settings}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "traces").mkdir()
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            source="synthetic",
            authority="regression_only",
            height_m=HEIGHT,
            rates_hz=rates,
            cases=cases,
            site_index=SITES,
            settings={name: vars(configs[name]) for name in settings},
            modes=MODES,
            contact_truth="scripted geometric touch on z=0, can carry zero force",
            inferred="unchanged scene_features and replay_dynamics grounded, single plane, proposal guard",
            pairing="same analytic COM, acceleration, angular input, friction, tolerance and solve_frame",
            force_only="no angular input, exact circular force cone",
            known_moment="analytic dL/dt per kg, inscribed eight-ray cones",
            strict_static="known stationary +/-100 ms neighbourhood only, no unknown-inertia substitution",
            expected_fit="continuous friction cone and scripted planar CoP bounds, no dissipation constraint",
            exact_fit="normalized residual below 1e-7, separate from dynamic_limit conflict",
            impact="events excluded from instantaneous scores, anchored +/- round(0.035 fps) impulse",
            work="positive common slip work is incompatible with a fixed passive surface alone",
            weighting="frame counts within each scripted condition, repeated settings are paired",
            excluded="no sensors, human truth, marker noise, joint limits or robot rollout",
        ),
    )
    paired, impacts, changes = [], [], []

    def frames():
        for case in cases:
            for fps in rates:
                trace = make_trace(case, fps)
                # Coordinates and unknown fields are replayable without object arrays.
                arrays = dict(
                    frame=np.arange(len(trace.time)),
                    instantaneous=~np.isin(np.arange(len(trace.time)), list(trace.events)),
                    time=trace.time,
                    com=trace.com,
                    velocity=trace.velocity,
                    acc=trace.acc,
                    sites=trace.sites,
                    touching=trace.touching,
                    yaw_deg=np.array(trace.yaw_deg),
                )
                if trace.ldot is not None:
                    arrays["ldot_per_kg"] = trace.ldot
                batches = {}
                for name in settings:
                    cfg = configs[name]
                    f = infer(trace, cfg)
                    for key in ("grounded", "plane", "availability", "speed"):
                        arrays[name + "_" + key] = f[key]
                    rows = list(frame_rows(trace, f, cfg, name))
                    batches[name] = rows
                    paired.append(
                        dict(
                            case=case,
                            fps=fps,
                            setting=name,
                            frames=len(rows),
                            slide_review=int(f["slide_review"].sum()),
                            work_contradiction=int((trace.work_min > 0.02).sum()),
                            **_site_errors(trace, f),
                            **{m: _mode_stats(rows, m) for m in MODES},
                        )
                    )
                    impacts.extend(impact_rows(trace, f, cfg, name))
                    yield from rows
                if "default" in batches:
                    for name, records in batches.items():
                        if name != "default":
                            changes.append(
                                dict(
                                    case=case,
                                    fps=fps,
                                    setting=name,
                                    **{
                                        m: _matched_settings(batches["default"], records, m)
                                        for m in MODES
                                    },
                                )
                            )
                with (out / "traces" / f"{case}-{fps}.npz").open("xb") as stream:
                    np.savez_compressed(stream, **arrays)

    lines(out / "frames.jsonl", frames())
    lines(out / "paired.jsonl", paired)
    lines(out / "impacts.jsonl", impacts)
    lines(out / "sensitivity.jsonl", changes)
    lines(out / "controls.jsonl", _controls(rates))
    summary = _summary(paired, impacts, settings, changes)
    write(out / "summary.json", summary)
    write(
        out / "checksums.json",
        {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--rates", type=int, nargs="+", choices=RATES, default=RATES)
    cli.add_argument("--terrain-mode", choices=("local", "global"), default="local")
    args = cli.parse_args()
    print(encode(experiment(args.out, rates=args.rates, terrain_mode=args.terrain_mode)))
