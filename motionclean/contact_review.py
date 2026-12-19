"""Experimental contact review on intact A1 cache spans.

The deployed scan and its contact labels are immutable. Only the conservative
arm can add review. Other comparisons measure the size of a possible manual
review queue, without admitting any missed contact or restoring a trajectory.
"""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from .build_views import flat_mask
from .compare import strata
from .contact_ablation import CASES as SCRIPTED
from .contact_ablation import RATES, _markers, infer, make_trace
from .core import digest, encode, interval, lines, ranges, read, write
from .dynamics import GRAVITY, Contact, G, impulse
from .geometry import TERRAINS
from .ingest import forward
from .inventory import environment, frozen, load_arrays, parallel
from .risk_audit import exposure
from .scene_controls import CASES as FK
from .scene_controls import control_motion
from .scene_scan import SceneConfig, classify, scene_scan
from .training import Windows, center_mask

PAIRS = {"G+D": "G", "G+D+V": "G+V", "fusion": "fusion-no-D"}
LOW_CASES = ("prone_still", "prone_sweep", "prone_clear")
SHORT_S = 0.12
SUSTAINED_S = 0.16
IMPACT_HALF_S = 0.035
GUARD_HEIGHT = 0.020
LOW_HIP = 0.35
NEAR_NONFOOT = 0.08
FAR_PROJECTION = 0.18
FAST_M_S = 3.0


def _eligible(f):
    return f["valid"] & (f["span"] >= 0) & (f["quality"] == 0)


def _spans(f):
    """Each event and its impulse window must belong to one source and support level."""
    cut = f["cut_edges"].copy()
    cut[1:] |= (f["span"][1:] != f["span"][:-1]) | ~np.isclose(
        f["plane"][1:], f["plane"][:-1], rtol=0, atol=1e-9, equal_nan=True
    )
    yield from ranges(_eligible(f), f["frame"], f["time"], float(f["dt"]), cut)


def _band(f):
    return (
        _eligible(f)
        & f["proposal_guard"]
        & ~f["edge"]
        & (f["terrain"] == TERRAINS.index("single_plane"))
        & np.isfinite(f["plane"])
    )


def posture(f, hip):
    """Flag low-body policy uncertainty independently of contact and object classification."""
    n = len(f["time"])
    if np.shape(hip) != (n, 3):
        raise ValueError("hip and site timelines differ")
    feet = f["kinds"] == "foot"
    other = np.isin(f["kinds"], ["palm", "knee"])
    z = f["sites"][:, :, 2]
    plane = f["plane"]
    low_sole = np.min(z[:, feet], axis=1)
    observed = _band(f) & np.isfinite(hip).all(1) & np.isfinite(low_sole)
    near_plane = np.abs(low_sole - plane) <= 0.065
    low = observed & near_plane & (hip[:, 2] - plane < LOW_HIP)
    near = (np.abs(z[:, other] - plane[:, None]) <= NEAR_NONFOOT).any(1)
    admitted = f["grounded"][:, other].any(1)
    margin = f["static_margin"]
    far = np.isfinite(margin) & f["derivative_ok"] & (margin > FAR_PROJECTION)
    # Even if moving hands fail a low-speed contact test, their proximity
    # together with a very low trunk is grounds for policy review. A low
    # landing or a high leg alone does not meet these joint conditions.
    extreme = hip[:, 2] - plane < 0.18
    incomplete = (
        ~np.isfinite(z[:, other]).all(1) | ~np.isfinite(margin) | ~f["derivative_ok"] | (not other.any())
    )
    return dict(
        low_body=low,
        low_near_nonfoot=low & near,
        low_admitted_nonfoot=low & admitted,
        low_far_projection=low & far,
        low_incomplete=low & incomplete,
        low_review=low & ((near & far) | (extreme & (near | far | incomplete))),
    )


def _impulse(f, observed, on, cfg, left, right, lo, hi):
    """Force-only change of momentum. Ground contacts are never invented or filled."""
    if lo < left or hi > right:
        return dict(status="boundary")
    sl = slice(lo, hi)
    result = dict(start=int(f["frame"][lo]), end=int(f["frame"][hi - 1]) + 1)
    if not observed[sl].all():
        return dict(**result, status="unresolved_geometry")
    if not (
        f["derivative_ok"][[lo, hi - 1]].all()
        and np.isfinite(f["com"][sl]).all()
        and np.isfinite(f["velocity"][[lo, hi - 1]]).all()
    ):
        return dict(**result, status="missing_momentum")
    t = f["time"][sl]
    if not np.allclose(np.diff(t), float(f["dt"]), rtol=1e-4, atol=1e-10):
        return dict(**result, status="irregular_clock")
    height = float(f["span_height"][lo])
    if not np.isfinite(height) or height <= 0:
        return dict(**result, status="unknown_height")
    contacts = []
    for i in range(lo, hi):
        row = []
        for k in np.flatnonzero(on[i]):
            point = f["sites"][i, k].copy()
            if not np.isfinite(point).all():
                return dict(**result, status="invalid_site")
            point[2] = f["plane"][i]
            row.append(Contact(point, mu=cfg.friction, name=str(f["names"][k])))
        contacts.append(row)
    result["contact_samples"] = sum(bool(s) for s in contacts)
    if not result["contact_samples"]:
        return dict(**result, status="unobserved_contact")
    check = impulse(f["com"][sl], f["velocity"][sl], None, contacts, height, t)
    score = check["residual"]
    if score is None or not np.isfinite(score):
        return dict(**result, status="solver_failed")
    return dict(**result, status="excess" if score > cfg.dynamic_limit else "compatible", residual=score)


def _switch(f, a, b, on, feet, cfg):
    """Only an observed, adjacent same-site one-sided stance supports the narrow cue."""
    sides = f["sides"]
    before = set(sides[on[a - 1] & feet])
    after = set(sides[on[b] & feet])
    if not before or not after or before & after:
        return False, False
    if b - a > 2:
        return True, False
    for i in range(a, b):
        stable = False
        for j in (i - 1, i + 1):
            sites = on[j] & feet
            if not sites.any():
                continue
            delta = abs(f["time"][i] - f["time"][j])
            step = np.linalg.norm(f["sites"][i, sites] - f["sites"][j, sites], axis=1)
            height = np.abs(f["sites"][i, sites, 2] - f["plane"][i])
            stable |= bool(((step <= cfg.speed_limit * delta) & (height <= 0.010)).any())
        if not stable:
            return True, False
    return True, True


def _persistent(mask, samples):
    return any(b - a >= samples for a, b in ranges(mask))


def diagnose(f, hip, cfg=SceneConfig()):
    """Return aligned review evidence and source-indexed events, without changing the scan."""
    dt = float(f["dt"])
    t = f["time"]
    n = len(t)
    if not (np.isclose(cfg.friction, f["mu"]) and np.isclose(cfg.tolerance, f["contact_tol"])):
        raise ValueError("mismatched cached friction or contact tolerance")
    good = _eligible(f)
    observed = _band(f)
    on = f["grounded"]
    any_on = on.any(1)
    feet = f["kinds"] == "foot"
    speed = np.linalg.norm(f["velocity"][:, :2], axis=1)
    demand = np.linalg.norm(f["acc"] - GRAVITY, axis=1) / G
    measured = good & f["derivative_ok"] & np.isfinite(demand) & np.isfinite(speed)
    checked = measured & np.isfinite(f["dynamic"]) & np.isin(f["d_status"], ["solved", "flight_check"])
    high = measured & (demand > cfg.dynamic_limit)
    clear = np.abs(f["sites"][:, :, 2] - f["plane"][:, None])
    tight = on & (clear <= GUARD_HEIGHT)
    # On one normal and without a moment constraint, all support points share
    # a force cone. Losing the last point makes the residual exactly 'demand'.
    last = observed & any_on & ~tight.any(1)
    flags = dict(
        eligible=good,
        plane_unresolved=good & ~observed,
        fast=measured & (speed > FAST_M_S),
        demand_unknown=good & ~measured,
        force_checked=checked,
        force_unsampled=good & (f["d_status"] == "not_sampled"),
        force_failed=good & (f["d_status"] == "solver_failed"),
        no_contact=good & ~any_on,
        flight=good & f["flight"],
        marginal_contact=last,
        height_review=last & high,
        marginal_nonfoot=observed & (on[:, ~feet] & ~tight[:, ~feet]).any(1),
        nonfoot=good & on[:, ~feet].any(1),
        **posture(f, hip),
    )
    for key in (
        "short_gap",
        "side_change",
        "one_sided_stance",
        "sustained_demand",
        "hover_like",
        "free_core",
        "brief_free_motion",
        "unbracketed",
        "gap_unknown",
        "impact_window",
        "impulse_compatible",
        "impulse_excess",
        "impulse_unknown",
        "switch_probe",
        "impact_probe",
    ):
        flags[key] = np.zeros(n, bool)
    half = max(1, round(IMPACT_HALF_S / dt))
    minimum = max(1, int(np.ceil(SUSTAINED_S / dt - 1e-9)))
    events = []
    for left, right in _spans(f):
        for i, j in ranges(~any_on[left:right]):
            a, b = i + left, j + left
            sl = slice(a, b)
            start, end = interval(f["frame"], a, b)
            closed = a > left and b < right
            short = (b - a) * dt <= SHORT_S + 1e-9 and closed
            side_change, one_sided = _switch(f, a, b, on, feet, cfg) if short else (False, False)
            nearby = (clear[sl][:, feet] <= 0.030).any(1)
            sustained = _persistent(high[sl], minimum)
            hover = _persistent(
                high[sl] & (np.abs(f["velocity"][sl, 2]) < 0.30) & ~nearby & np.isfinite(f["plane"][sl]),
                minimum,
            )
            inside = slice(a + half, b - half)
            core = (
                b - a >= 2 * half + max(3, round(0.08 / dt))
                and measured[inside].all()
                and (demand[inside] <= 0.35).mean() >= 0.70
            )
            fast = bool(flags["fast"][sl].any())
            available = bool(closed and observed[sl].all() and measured[sl].all())
            brief = (
                available
                and fast
                and _persistent(demand[sl] <= 0.35, max(2, int(np.ceil(0.04 / dt - 1e-9))))
            )
            flight = bool(f["flight"][sl].any() or core or brief)
            for key, value in (
                ("short_gap", short),
                ("side_change", side_change),
                ("one_sided_stance", one_sided),
                ("sustained_demand", sustained),
                ("hover_like", hover),
                ("free_core", core),
                ("brief_free_motion", brief),
                ("unbracketed", not closed),
                ("gap_unknown", not available),
            ):
                flags[key][sl] = value
            checks = []
            if closed:
                bounds = [("takeoff", a - 1 - half, a + half), ("landing", b - half, b + half + 1)]
                if bounds[0][2] > bounds[1][1]:
                    bounds = [("combined", a - 1 - half, b + half + 1)]
                for phase, lo, hi in bounds:
                    x, y = max(lo, left), min(hi, right)
                    checkpoint = slice(x, y)
                    # No mixing impulses from another gap or another support plane.
                    if not any_on[x : min(a, y)].all() or not any_on[max(x, b) : y].all():
                        check = dict(status="adjacent_gap")
                    else:
                        check = _impulse(f, observed, on, cfg, left, right, lo, hi)
                    checks.append(dict(phase=phase, **check))
                    status = check["status"]
                    flags["impact_window"][checkpoint] = True
                    reason = status if status in ("compatible", "excess") else "unknown"
                    flags["impulse_" + reason][checkpoint] = True
                    if available and status == "compatible" and flight and not sustained and not hover:
                        flags["impact_probe"][checkpoint] = True
            compatible = bool(checks) and all(c["status"] == "compatible" for c in checks)
            if available and short and compatible and not flight and not sustained and not hover:
                if one_sided and high[sl].all():
                    flags["switch_probe"][sl] = True
                if nearby.any() and (fast or side_change):
                    flags["impact_probe"][sl] = True
            events.append(
                dict(
                    start=start,
                    end=end,
                    seconds=(b - a) * dt,
                    closed=closed,
                    short=short,
                    observed=available,
                    side_change=side_change,
                    one_sided_stance=one_sided,
                    near_ground=int(nearby.sum()),
                    fast=fast,
                    sustained_demand=sustained,
                    hover_like=hover,
                    free_core=bool(core),
                    brief_free_motion=brief,
                    flight_in_scan=bool(f["flight"][sl].any()),
                    measured=int(measured[sl].sum()),
                    impulses=checks,
                )
            )
    # A compatible short-window impulse cannot establish a continuous contact.
    # Never treat a failed solve or an overlapping unresolved event as recoverable.
    safe_probe = (
        observed
        & measured
        & high
        & ~flags["sustained_demand"]
        & ~flags["hover_like"]
        & ~flags["impulse_excess"]
        & ~flags["impulse_unknown"]
        & ~flags["gap_unknown"]
        & checked
        & ~f["slide_review"]
    )
    for key in ("switch_probe", "impact_probe"):
        flags[key] &= safe_probe
    flags["additional_review"] = flags["height_review"] | flags["low_review"]
    return flags, events


def review_variant(f, flags, variant="fusion", cfg=SceneConfig()):
    """Opt-in conservative policy only. G, D, all interaction bits and A stay fixed."""
    if variant not in PAIRS:
        raise ValueError("expected a dynamic comparison arm")
    decision = classify(f, cfg, variant)
    return dict(decision, policy_review=decision["policy_review"] | flags["additional_review"])


def _centers(f, mask):
    cut = f["cut_edges"].copy()
    cut[1:] |= f["span"][1:] != f["span"][:-1]
    return center_mask({**f, "cut_edges": cut}, mask, constant_plane=True)


def compare(f, flags, cfg=SceneConfig()):
    """Replay potential center coverage only. A diagnostic count never exports a recovered index."""
    dt = float(f["dt"])
    w = Windows.from_seconds(dt)
    good = flags["eligible"]
    for variant, baseline in PAIRS.items():
        active = classify(f, cfg, variant)
        passive = classify(f, cfg, baseline)
        for k in ("policy_review", "asset_review", "interaction_bits", "interaction_observed"):
            if not np.array_equal(active[k], passive[k]):
                raise ValueError("non-dynamic decision changed")
        base = good & flat_mask({**f, **active})
        no_d = good & flat_mask({**f, **passive})
        current = _centers(f, base)
        off = _centers(f, no_d)
        conflict = good & active["conflict"]
        recoverable = conflict & no_d & ~base
        retained = base & ~flags["additional_review"]
        potential = recoverable & (flags["switch_probe"] | flags["impact_probe"])
        for name, mask in (
            ("frozen", base),
            ("no_D", no_d),
            ("low_review", base & ~flags["low_review"]),
            ("height_review", base & ~flags["height_review"]),
            ("conservative", retained),
            ("if_switch_verified", base | (recoverable & flags["switch_probe"])),
            ("if_impacts_verified", base | potential),
            ("if_verified_with_review", (base | potential) & ~flags["additional_review"]),
        ):
            centers = _centers(f, mask)
            new = centers & ~current
            lost = current & ~centers
            if not name.startswith("if_") and name != "no_D" and (new.any() or (mask & ~base).any()):
                raise ValueError("review must not admit a new frame or window")
            row = dict(
                variant=variant,
                arm=name,
                frames=len(base),
                seconds=len(base) * dt,
                authority="counterfactual_only" if name.startswith("if_") else "diagnostic",
                conflict_s=dt * conflict.sum(),
                no_contact_conflict_s=dt * (conflict & flags["no_contact"]).sum(),
                no_d_only_s=dt * (no_d & ~base).sum(),
                no_d_only_center_s=dt * (off & ~current).sum(),
                retained_s=dt * mask.sum(),
                added_s=dt * (mask & ~base).sum(),
                removed_s=dt * (base & ~mask).sum(),
                centers_n=int(centers.sum()),
                centers_s=dt * centers.sum(),
                added_center_s=dt * new.sum(),
                removed_center_s=dt * lost.sum(),
                fast_centers_s=dt * (centers & flags["fast"]).sum(),
                fast_added_center_s=dt * (new & flags["fast"]).sum(),
                fast_removed_center_s=dt * (lost & flags["fast"]).sum(),
            )
            for key in (
                "no_contact",
                "fast",
                "short_gap",
                "impact_window",
                "switch_probe",
                "impact_probe",
                "sustained_demand",
                "hover_like",
                "gap_unknown",
                "low_review",
                "height_review",
                "nonfoot",
                "flight",
                "impulse_excess",
                "impulse_unknown",
                "force_unsampled",
                "force_failed",
            ):
                exposed = exposure(centers, flags[key], w)
                row[key + "_window_s"] = dt * exposed.sum()
                row[key + "_new_window_s"] = dt * (exposed & new).sum()
            yield row


def gait(fps, flight_s):
    """Constant 3.4 m/s centroid, alternating swings and optional ballistic phases."""
    if fps not in RATES or not 0 <= flight_s < 0.30 or round(flight_s * fps) >= round(0.30 * fps):
        raise ValueError("invalid gait parameters")
    period = round(0.30 * fps)
    flight = round(flight_s * fps)
    stance = period - flight
    idx = np.arange(12 * period + 1)
    t = idx / fps
    speed = 3.4
    n = len(t)
    c, v, a = (np.zeros((n, 3)) for _ in range(3))
    c[:, 0] = speed * t
    v[:, 0] = speed
    phase = idx % period
    stance_s = stance / fps
    flight_s = flight / fps
    tau = np.minimum(phase, stance) / fps
    air = np.maximum(phase - stance, 0) / fps
    az = G * flight_s / stance_s
    c[:, 2] = 0.80 + 0.5 * az * tau * (tau - stance_s) + 0.5 * G * air * (flight_s - air)
    v[:, 2] = az * (tau - 0.5 * stance_s) - G * air
    a[:, 2] = np.where(air > 0, -G, az)
    tr = make_trace("standing", fps)
    p = np.repeat(tr.sites[:1], n, axis=0)
    on = np.zeros(p.shape[:2], bool)
    p[:, :, [0, 2]] += c[:, None, [0, 2]] - [0.0, 0.8]
    for k, offset in ((0, 0), (4, period)):
        q = (idx - offset) % (2 * period)
        u = np.maximum(q - stance, 0) / (2 * period - stance)
        swing = u**3 * (10 - 15 * u + 6 * u**2)
        dx = speed * ((0.5 * stance - q + 2 * period * swing) / fps)
        p[:, k : k + 2, 0] += dx[:, None]
        p[:, k : k + 2, 2] = (0.15 * 64 * u**3 * (1 - u) ** 3)[:, None]
        p[:, k + 2, 0] = c[:, 0]
        on[:, k : k + 2] = (q <= stance)[:, None]
    return replace(
        tr,
        case=f"run_{round(flight_s * 1000)}ms" if flight else "fast_walk",
        time=t,
        com=c,
        velocity=v,
        acc=a,
        ldot=None,
        sites=p,
        touching=on,
        required_cop=np.full((n, 2), np.nan),
        within_patch=None,
        work_min=np.full(n, np.nan),
    )


def prone(case, fps):
    """Rotate the same skeleton into a low pose. Only shoulder motion changes across the pair."""
    if case not in LOW_CASES:
        raise ValueError("unknown low-pose control")
    m = control_motion("static", fps)
    raw = m.raw.copy()
    channels = [(n.name, c) for n in m.nodes for c in n.channels]
    pitch = -94.6
    raw[:, channels.index(("Hips", "Xrotation"))] = pitch
    raw[:, channels.index(("Hips", "Zposition"))] = 0.94 * np.cos(np.deg2rad(pitch)) - 0.16 * np.sin(
        np.deg2rad(pitch)
    )
    arm = -110.0 if case == "prone_clear" else -89.3
    sweep = 0.0 if case == "prone_still" else 27 * np.sin(2 * np.pi * 0.85 * m.time)
    for joint, sign in (("LeftShoulder", 1), ("RightShoulder", -1)):
        raw[:, channels.index((joint, "Xrotation"))] = arm - pitch
        raw[:, channels.index((joint, "Yrotation"))] = sign * (33 + sweep)
    p, q, r, valid = forward(m.nodes, raw, 1.0, "Z")
    sha = hashlib.sha256(m.sha256.encode() + raw.tobytes()).hexdigest()
    return replace(m, raw=raw, xyz=p, local=q, world=r, valid=valid, sha256=sha)


def _describe(f, hip, cfg):
    flags, events = diagnose(f, hip, cfg)
    dt = float(f["dt"])
    conflicts = classify(f, cfg, "G+D")["conflict"] & flags["eligible"]
    condition = {
        k: dict(frame_s=dt * int(mask.sum()), conflict_s=dt * int((mask & conflicts).sum()))
        for k, mask in flags.items()
    }
    counts = Counter(h["status"] for e in events for h in e["impulses"])
    arms = list(compare(f, flags, cfg))
    return flags, dict(arms=arms, conditions=condition, events=events, impulse_status=counts)


def controls(rates=RATES, *, cfg=SceneConfig()):
    """Run geometry and generated-time controls separately from the original cache."""
    for fps in rates:

        def scripts():
            for name in SCRIPTED:
                yield make_trace(name, fps)
            for phase in (0.0, 1 / 15, 0.10):
                yield gait(fps, phase)

        for tr in scripts():
            f = infer(tr, cfg)
            hip = _markers(tr).xyz[:, 0]
            flags, data = _describe(f, hip, cfg)
            air = ~tr.touching.any(1)
            demand = np.linalg.norm(tr.acc - GRAVITY, axis=1) / G
            unsupported = air & (demand > cfg.dynamic_limit)
            for name in ("switch_probe", "impact_probe"):
                data[name + "_touching"] = int((flags[name] & ~air).sum())
                data[name + "_air"] = int((flags[name] & air).sum())
                data[name + "_unsupported"] = int((flags[name] & unsupported).sum())
            yield dict(
                case=tr.case,
                fps=fps,
                source="scripted_points",
                frames=len(tr.time),
                unsupported=int(unsupported.sum()),
                **data,
            )
        for name in (*FK, *LOW_CASES):
            m = prone(name, fps) if name in LOW_CASES else control_motion(name, fps)
            f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8), cfg)
            hip = m.xyz[:, m.root]
            _, data = _describe(f, hip, cfg)
            yield dict(
                case=name,
                fps=fps,
                source="constructed_fk",
                frames=len(m.time),
                dynamic_truth=None,
                minimum_hip=float((hip[:, 2] - f["sites"][:, f["kinds"] == "foot", 2].min(1)).min()),
                **data,
            )


def _checked(path, expected):
    if not expected or not path.is_file() or digest(path) != expected:
        raise ValueError("snapshot checksum changed for " + path.name)
    return path


def _jobs(run, tag):
    """Check the manifest and only the non-test inputs consumed by this probe."""
    if not tag or Path(tag).name != tag or tag in (".", ".."):
        raise ValueError("expected a scan tag")
    scan = run / "scans" / tag
    checksum = read(scan / "checksums.json")
    params = read(_checked(scan / "params.json", checksum.get("params.json")))
    if params["mode"] != "A1" or digest(run / "freeze.json") != params["source_freeze"]:
        raise ValueError("requires the paired A1 scan on the same source freeze")
    cfg = SceneConfig.from_snapshot(params["scene"])
    work = []
    missing = []
    seen = set()
    for row in frozen(run):
        if row["split"] == "test":
            continue
        if row["split"] not in ("development", "calibration") or row["source"] not in (
            "hold",
            "synthetic",
            "kuopio",
        ):
            raise ValueError("unsupported input split or source")
        uid = row["id"]
        if uid in seen or Path(uid).name != uid or not uid:
            raise ValueError("invalid or repeated take")
        seen.add(uid)
        key = f"records/{uid}.json"
        info = read(_checked(scan / key, checksum.get(key)))
        if info["id"] != uid or info["sha256"] != row["sha256"]:
            raise ValueError("changed source identity")
        if info["status"] != "passed":
            missing.append(dict(id=uid, split=row["split"], status=info["status"]))
            continue
        key = f"cache/{uid}.b.npz"
        work.append((row, run / "cache" / (uid + ".a.npz"), scan / key, checksum.get(key), cfg))
    return work, dict(
        scan=digest(scan / "checksums.json"),
        source_freeze=params["source_freeze"],
        scan_code=params["code"],
        eligible_takes=len(seen),
        unavailable=missing,
        scene=vars(cfg),
    )


def _cached(job):
    meta, apath, bpath, checksum, cfg = job
    if meta["split"] not in ("development", "calibration"):
        raise ValueError("blind records excluded")
    q = load_arrays(_checked(apath, meta["cache_sha256"]))
    f = load_arrays(_checked(bpath, checksum))
    if not all(np.array_equal(q[k], f[k]) for k in ("frame", "time", "dt", "valid")) or (
        len(f["frame"]) != meta["samples"] or float(f["dt"]) != meta["dt"]
    ):
        raise ValueError("unpaired source timelines")
    flags, data = _describe(f, q["hip"], cfg)
    selected = f["valid"] & (f["span"] >= 0)
    fast = np.linalg.norm(f["velocity"][:, :2], axis=1) > FAST_M_S
    original = classify(f, cfg, "G+D")["conflict"] & selected
    dt = float(f["dt"])
    audit = dict(
        fast_s=dt * (selected & fast).sum(),
        conflict_s=dt * original.sum(),
        no_contact_conflict_s=dt * (original & ~f["grounded"].any(1)).sum(),
        conflict_gap_s=dt * (original & f["contact_gap"]).sum(),
    )
    review = {}
    for key in ("low_review", "height_review", "switch_probe", "impact_probe"):
        review[key] = [
            interval(f["frame"], a, b)
            for a, b in ranges(flags[key], f["frame"], f["time"], dt, f["cut_edges"])
        ]
    return dict(
        **{
            k: meta[k]
            for k in ("id", "sha256", "parent_take", "source", "family", "difficulty", "split")
        },
        dt=dt,
        rate=round(1 / dt),
        frames=len(f["frame"]),
        audit=audit,
        review=review,
        **data,
    )


def aggregate(records):
    """Pool durations and unique centers within each stratum. Indicators overlap."""
    for group, batch in strata(records):
        common = dict(
            **group, takes=len(batch), parents=len({(x["source"], x["parent_take"]) for x in batch})
        )
        for arm in zip(*(x["arms"] for x in batch), strict=True):
            if len({(x["variant"], x["arm"]) for x in arm}) != 1:
                raise ValueError("mismatched arms")
            totals = {
                k: sum(x[k] for x in arm)
                for k in arm[0]
                if k.endswith(("_s", "_n")) or k in ("seconds", "frames")
            }
            yield dict(
                **common,
                variant=arm[0]["variant"],
                arm=arm[0]["arm"],
                authority=arm[0]["authority"],
                **totals,
            )


def _totals(records):
    return dict(
        takes=len(records),
        events=sum(len(r["events"]) for r in records),
        unbracketed=sum(not x["closed"] for r in records for x in r["events"]),
        impulses=sum((Counter(r["impulse_status"]) for r in records), Counter()),
        audit={k: sum(r["audit"][k] for r in records) for k in records[0]["audit"]},
        conditions={
            k: {c: sum(r["conditions"][k][c] for r in records) for c in ("frame_s", "conflict_s")}
            for k in records[0]["conditions"]
        },
    )


def run_study(out, *, run=None, tag=None, workers=1, rates=RATES):
    if (run is None) != (tag is None):
        raise ValueError("specify both run and tag for existing scans")
    if not 1 <= workers <= 8 or len(set(rates)) != len(rates) or not set(rates) <= set(RATES):
        raise ValueError("invalid worker count or sample rates")
    work, receipt = ([], None) if run is None else _jobs(Path(run), tag)
    control_cfg = SceneConfig() if receipt is None else SceneConfig.from_snapshot(receipt["scene"])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            scan=receipt,
            control_scene=vars(control_cfg),
            rates=rates,
            workers=workers,
            comparison=PAIRS,
            authority="diagnostic",
            approved_training_seconds=0,
            rules=dict(
                short_gap_s=SHORT_S,
                sustained_s=SUSTAINED_S,
                impact_half_s=IMPACT_HALF_S,
                guard_height_m=GUARD_HEIGHT,
                low_hip_m=LOW_HIP,
                near_nonfoot_m=NEAR_NONFOOT,
                far_static_margin_m=FAR_PROJECTION,
                fast_m_s=FAST_M_S,
            ),
            units="unique sample centers times nominal frame period, overlapping exposures per indicator",
            conservative="add policy review for low posture or high force demand on marginal sites alone",
            opportunity="if_* arms count possible windows only if all flagged conflicts were independently cleared",
            impulse="linear momentum at fixed G gap edges only, no inferred angular momentum or labels",
            limitations="G and COM are estimates, short-window balance cannot certify an intervening contact",
            sources="analytic point trajectories, separate FK controls and optional non-test A1 cache",
        ),
    )
    records = list(parallel(_cached, work, workers))
    controls_count = 0

    def scripted():
        nonlocal controls_count
        for r in controls(rates, cfg=control_cfg):
            controls_count += 1
            yield r

    lines(out / "controls.jsonl", scripted())
    lines(out / "by_take.jsonl", records)
    lines(out / "strata.jsonl", aggregate(records))
    summary = dict(
        authority="diagnostic",
        approved_training_seconds=0,
        controls=controls_count,
        takes=len(records),
        splits={
            s: _totals([x for x in records if x["split"] == s])
            for s in sorted({x["split"] for x in records})
        },
    )
    write(out / "summary.json", summary)
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--tag")
    cli.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    args = cli.parse_args()
    report = run_study(**vars(args))
    print(
        encode(dict(controls=report["controls"], takes=report["takes"], splits=sorted(report["splits"])))
    )
