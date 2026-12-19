"""Controlled replays on a frozen local scan. No method here can change a clean view.

Source, force-only, estimated full centroidal and conditional pressure tests share
terrain, policy, scene, asset and quality evidence. Each output is a diagnostic
counterfactual, including the original-contact force replay used as a checksum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d

from .build_views import flat_mask
from .core import ranges
from .dynamics import G
from .flat_wrench import certify, cop_distance, required_cop
from .lafan_probes import force_distance
from .scene_scan import _contact_schedule, _slide_evidence, _spans, classify
from .segment_model import PRIOR_NAMES, estimate
from .virtual_foot import MODELS, NOMINAL, augment, heels, support_points

SOURCES = ("source", "dense")
CONTACTS = ("toe", "heel", "screened", "patch")
BASE = ("reference", "toe", "source", "force")
CHECKS = (
    "force",
    "quiet",
    "moving",
    "wrench",
    "quiet_cop20",
    "wrench_quiet_cop20",
    "wrench_cop50",
    "wrench_cop20",
)


@dataclass(frozen=True)
class Schedule:
    scheduled: np.ndarray
    dense: np.ndarray
    eligible: np.ndarray
    gate: np.ndarray  # full policy incl. slide and flight, except force residual comparison
    stride: int
    parts: tuple
    gap: np.ndarray
    flight: np.ndarray
    retain: np.ndarray

    def decision(self, high):
        high = high & self.scheduled
        if self.stride == 1:
            return self.gate & ~high
        conflicts = high.copy()
        for a, b in self.parts:
            sparse = (high[a:b] & ~self.dense[a:b]).astype(np.uint8)
            if not sparse.any():
                continue
            near = maximum_filter1d(sparse, self.stride) > 0
            inherited = (~self.dense[a:b] & ~self.scheduled[a:b]) | self.retain[a:b]
            conflicts[a:b] |= near & inherited & self.eligible[a:b]
        return self.gate & ~conflicts


def schedule(f, cfg, source, eligible, distance):
    """Reschedule after changing a contact. The old mask is never filled across holes."""
    stride = max(1, round(1 / float(f["dt"]) / cfg.dynamics_hz)) if source == "source" else 1
    on = contacts(f, cfg)
    sampled, dense, _, gap, flight, extra = _contact_schedule(
        f, on, stride, verify_empty=cfg.verify_empty
    )
    slide = _slide_evidence(f, on)
    solved = eligible & sampled
    counts = np.where(on.any(1), "solved", "flight_check")
    state = dict(
        f,
        **slide,
        flight=flight,
        contact_gap=gap,
        grounded=on,
        d_stride=np.array(stride),
        d_verify_empty=np.array(cfg.verify_empty),
        d_dense=dense,
        d_empty_extra=extra,
        d_status=np.where(solved, counts, "not_sampled"),
        dynamic=np.where(solved, 0.0, np.nan),
        mu=np.array(cfg.friction),
        contact_tol=np.array(cfg.tolerance),
    )
    state.update(classify(state, cfg, "fusion"))
    if "policy_review" in f:
        for field in ("policy_review", "interaction_bits", "asset_review"):
            np.testing.assert_array_equal(f[field], state[field])
    quality = f["valid"] & (f["quality"] == 0)
    gate = quality & flat_mask(state)
    result = Schedule(
        solved, dense, eligible, gate, stride, tuple(_spans(f)), gap, flight, extra & cfg.guard_empty
    )
    # Independent production classifier replay checks the accelerated gate.
    state["dynamic"] = np.where(solved, distance, np.nan)
    state.update(classify(state, cfg, "fusion"))
    np.testing.assert_array_equal(
        quality & flat_mask(state), result.decision(distance > cfg.dynamic_limit)
    )
    return result


def contacts(f, cfg):
    return f["active"] & (abs(f["sites"][:, :, 2] - f["plane"][:, None]) <= cfg.tolerance)


def static_subset(f, reference):
    """Require a low-motion body and a stable original contact set in ±0.10 seconds."""
    unchanged = np.zeros(len(f["frame"]), bool)
    radius = max(1, round(0.10 / float(f["dt"])))
    for a, b in _spans(f):
        changed = np.r_[True, (f["grounded"][a + 1 : b] != f["grounded"][a : b - 1]).any(1)]
        changed[-1] = True
        unchanged[a:b] = maximum_filter1d(changed.astype(np.uint8), 2 * radius + 1) == 0
    return unchanged & reference["quiet"]


def evaluate_physics(d, positions, on, f, cfg, *, height=None):
    """Either a primal/dual threshold decision or explicit uncertainty. No zero-filled Ldot."""
    eligible = d["eligible"]
    ang = d["angular"]
    h = f["span_height"] if height is None else np.broadcast_to(height, ang.shape)
    force = force_distance(d["acc"], on.any(1), cfg.friction)
    force_bad = eligible & (force > cfg.dynamic_limit)
    z = np.flatnonzero(ang)
    if not np.isfinite(d["ldot"][z]).all():
        raise ValueError("estimated angular change missing inside claimed support")
    answer = certify(
        d["com"][z],
        d["acc"][z],
        d["ldot"][z],
        positions[z],
        on[z],
        h[z],
        limit=cfg.dynamic_limit,
        mu=cfg.friction,
    )
    bad = np.zeros(len(force), bool)
    unknown = bad.copy()
    bad[z] = answer.conflict
    unknown[z] = answer.unknown
    if (force_bad[z] & answer.compatible).any():
        raise ArithmeticError("adding a moment balance reduced the minimum residual")
    target = required_cop(d["com"], d["acc"], d["ldot"], f["plane"])
    outside = cop_distance(target, positions, on)
    exact_tangent = np.linalg.norm(d["acc"][:, :2], axis=1) <= cfg.friction * (d["acc"][:, 2] + G)
    evidence = dict(
        eligible=eligible,
        angular=ang,
        force=force_bad,
        extra=bad & ~force_bad,
        unknown=unknown,
        loaded=np.isfinite(outside),
        cop_m=outside,
        cop20=outside > 0.02,
        cop50=outside > 0.05,
        tangent=ang & exact_tangent,
        point=ang & (on.sum(1) == 1),
        empty=ang & ~on.any(1),
    )
    return evidence


def tests_for(physics, quiet, full=True):
    force = physics["force"]
    extra = physics["extra"] | physics["unknown"]
    joint = force | extra
    out = dict(force=force, wrench=joint)
    if full:
        out.update(
            quiet=force | (quiet & extra),
            moving=force | (~quiet & extra),
            quiet_cop20=force | (quiet & physics["cop20"]),
            wrench_quiet_cop20=joint | (quiet & physics["cop20"]),
            wrench_cop50=joint | physics["cop50"],
            wrench_cop20=joint | physics["cop20"],
        )
    return out


def arm_diagnostics(physics, quiet, schedule):
    solved = physics["angular"] & schedule.scheduled
    cop = solved & physics["loaded"]
    stable = solved & quiet
    excess = physics["extra"] & solved
    return dict(
        sampled=int(schedule.scheduled.sum()),
        solved=int((schedule.scheduled & physics["eligible"]).sum()),
        force_fallback=int((schedule.scheduled & ~physics["eligible"]).sum()),
        eligible=int(physics["eligible"].sum()),
        angular=int(solved.sum()),
        angular_missing=int((schedule.scheduled & physics["eligible"] & ~physics["angular"]).sum()),
        uncertain=int((solved & physics["unknown"]).sum()),
        empty=int((solved & physics["empty"]).sum()),
        single_point=int((solved & physics["point"]).sum()),
        quiet=int(stable.sum()),
        moving=int((solved & ~quiet).sum()),
        extra=int(excess.sum()),
        extra_quiet=int((excess & quiet).sum()),
        extra_moving=int((excess & ~quiet).sum()),
        cop=int(cop.sum()),
        cop_friction_ok=int((cop & physics["tangent"]).sum()),
        cop20=int((cop & physics["cop20"]).sum()),
        cop50=int((cop & physics["cop50"]).sum()),
        quiet_loaded=int((cop & quiet).sum()),
        quiet_cop20=int((cop & quiet & physics["cop20"]).sum()),
        gap=int((schedule.gap & schedule.scheduled).sum()),
        flight=int((schedule.flight & schedule.scheduled).sum()),
    )


@dataclass
class Trial:
    masks: dict
    signals: dict
    diagnostics: list


def run_arms(m, f, cfg, *, priors=PRIOR_NAMES, sweep=True):
    """Re-evaluate a frozen A + scene. All repeated measurements stay paired by original frame."""
    if cfg.terrain_mode != "local" or not np.isclose(cfg.dynamic_limit, 0.14):
        raise ValueError("expect the locked local reference")
    reconstructed = heels(m, f, cfg)
    body = estimate(m, f, priors, cfg.smooth_s)
    ref = body["reference"]
    quiet = static_subset(f, ref)
    original = contacts(f, cfg)
    np.testing.assert_array_equal(original, f["grounded"])
    result = Trial({}, {}, [])
    keep, signals = result.masks, result.signals
    signals.update(
        quiet=quiet,
        angular=ref["angular"],
        eligible=ref["eligible"],
        spin_rate=ref["spin_rate"],
        orbit_rate=ref["orbit_rate"],
        sampled=np.isfinite(f["dynamic"]),
        no_contact=~original.any(1),
        gap=f["contact_gap"],
        flight=f["flight"],
        coverage=reconstructed.visible.any(1),
        heel_offset=reconstructed.offset,
        heel_on=reconstructed.on[:, :, NOMINAL],
        heel_agree=reconstructed.on.all(2),
        heel_anchor=reconstructed.anchor,
        heel_past=reconstructed.anchored_past,
        heel_strict=reconstructed.screened,
    )
    cache = dict(
        toe=f, heel=augment(f, reconstructed), screened=augment(f, reconstructed, screened=True)
    )
    schedules = {}
    for name, g in cache.items():
        distance = force_distance(ref["acc"], contacts(g, cfg).any(1), cfg.friction)
        schedules[name] = {s: schedule(g, cfg, s, ref["eligible"], distance) for s in SOURCES}
    schedules["patch"] = schedules["heel"]
    for key in ("heel", "screened"):
        src = schedules[key]["source"]
        signals[key + "_sampled"] = src.scheduled
        signals[key + "_gap"] = src.gap
        signals[key + "_flight"] = src.flight
        signals[key + "_force_eligible"] = src.gate
    signals["original_force_eligible"] = schedules["toe"]["source"].gate
    stable_foot = reconstructed.screened.copy()
    for part in ("first", "second"):
        other = heels(m, f, cfg, calibration=part)
        signals["offset_" + part] = other.offset
        signals["screened_" + part] = other.screened
        signals["nominal_" + part] = other.on[:, :, NOMINAL]
        stable_foot &= other.screened
    signals["heel_stable"] = stable_foot
    consensus = ref["angular"].copy()
    clearances = ref["angular"].copy()
    primary = {}
    for name, d in body.items():
        for method in CONTACTS if name == "reference" else CONTACTS[:2]:
            g = cache["heel" if method == "patch" else method]
            points, on = support_points(g, contacts(g, cfg), width=0.08 if method == "patch" else 0.0)
            h = evaluate_physics(d, points, on, f, cfg)
            full = name == "reference"
            reject = tests_for(h, quiet, full)
            if method == "heel":
                consensus &= h["angular"] & ~reject["wrench"] & h["loaded"] & h["tangent"]
                clearances &= h["loaded"] & ~h["cop20"]
            if full:
                primary[method] = h
                for k in ("force", "extra", "unknown", "cop_m", "tangent", "loaded"):
                    signals[method + "_" + k] = h[k]
            plans = schedules[method].copy()
            if full and method != "toe":
                # Strict D-only intervention. Even sampling instants, slide
                # and flight support stay frozen at their R2 values.
                plans.update(fixed=schedules["toe"]["source"], fixed_dense=schedules["toe"]["dense"])
            for cadence, s in plans.items():
                if not full and name == "long_filter":
                    # Use exactly the reference result on the extra edge halo;
                    # report its non-measured denominator separately.
                    force_edge = ref["eligible"] & ~d["eligible"]
                    for value in reject.values():
                        value[force_edge] = primary[method]["force"][force_edge]
                key = name, method, cadence
                result.diagnostics.append(
                    dict(prior=name, contact=method, cadence=cadence, **arm_diagnostics(h, quiet, s))
                )
                for check, high in reject.items():
                    keep[(*key, check)] = s.decision(high)
                if np.any(keep[(*key, "wrench")] & ~keep[(*key, "force")]):
                    raise AssertionError("net wrench cannot increase force-only feasible set")
    np.testing.assert_array_equal(keep[BASE], f["valid"] & (f["quality"] == 0) & flat_mask(f))
    signals["heel_consensus"] = consensus
    signals["heel_cop_consensus"] = clearances
    for cadence in SOURCES:
        base = keep["reference", "toe", cadence, "force"]
        fixed = "fixed" if cadence == "source" else "fixed_dense"
        candidate = keep["reference", "screened", fixed, "force"]
        # These masks quantify a potential review queue, not production rescues.
        narrow = (
            ~base
            & candidate
            & signals["gap"]
            & signals["no_contact"]
            & reconstructed.screened.any(1)
            & signals["sampled"]
            & ref["angular"]
        )
        h = primary["screened"]
        local = narrow & ~h["extra"] & ~h["unknown"] & h["loaded"] & h["tangent"]
        pressure = local & consensus & ~h["cop20"]
        entire = np.zeros_like(pressure)
        stable = np.zeros_like(pressure)
        for i, j in ranges(signals["gap"], cut_edges=f["cut_edges"]):
            if (pressure[i:j] & clearances[i:j]).all():
                entire[i:j] = True
                if stable_foot[i:j].all(0).any():
                    stable[i:j] = True
        for kind, opportunity in (
            ("gap_force", narrow),
            ("gap_wrench", local),
            ("gap_consensus", local & consensus),
            ("gap_cop20", pressure),
            ("gap_whole", entire),
            ("gap_stable", stable),
        ):
            keep["reference", "screened", cadence, kind] = base | opportunity
    if sweep:
        variants = {
            f"offset_{round(back * 1000)}_{round(delta * 1000):+d}": augment(f, reconstructed, model=i)
            for i, (back, delta) in enumerate(MODELS)
        }
        for mm in (20, 10, 5, 3):
            variants[f"tol_{mm}"] = augment(f, reconstructed, tolerance=mm / 1000)
        for label, g in variants.items():
            force = force_distance(ref["acc"], contacts(g, cfg).any(1), cfg.friction)
            for cadence in SOURCES:
                sc = schedule(g, cfg, cadence, ref["eligible"], force)
                keep["reference", label, cadence, "force"] = sc.decision(force > cfg.dynamic_limit)
        for cadence in SOURCES:
            np.testing.assert_array_equal(
                keep["reference", "offset_40_+0", cadence, "force"],
                keep["reference", "heel", cadence, "force"],
            )
    return result
