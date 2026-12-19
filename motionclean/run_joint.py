"""Run exchange hypotheses C (COM uncertainty), J (joint timing), H (height review).

Only an eligible, bounded opposite-foot exchange can be rejoined. Proposals
are additive to rms_attach. H then reports the effect of independent review
on the full proposed mask, including recordings already passing the parent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dynamics import G
from .run_balance import refine
from .run_bound import risk_variants
from .run_confidence import SIGMA, SIGMAS, score, shape_limits, timing, trajectory
from .run_flight import LIMIT, finite
from .run_levels import witnesses
from .run_mechanics import DEFAULT, landmarks
from .run_phase import intervals, roll

ARMS = ("base", "C", "J", "CJ", "H", "CH", "JH", "CJH")
WIDTHS = (2.5, 3.0, 4.0, 6.0)
SWEEP = tuple(f"shape{round(w * 10)}" for w in WIDTHS) + (
    "no_shape",
    "no_impulse",
    "no_high",
    "no_net",
    "no_rms",
    "no_core",
    "no_screen",
    "time_grid",
    "time_shift",
    "no_local",
    "no_roll",
    "review_existing",
    "joint_zero",
    "joint_025",
    "joint_050",
    "joint_100",
    "joint_200",
)
GRID = ("joint_zero", "joint_025", "joint_050", "joint_100", "joint_200")


@dataclass
class Replay:
    masks: dict
    flags: dict
    events: list
    sweep: dict


def _joint_reasons(result, n, sigma):
    rms, peak = shape_limits(n, sigma)
    return [
        k
        for k, reject in (
            ("trajectory", result["rms"] > rms or result["peak"] > peak),
            ("impulse", result["mean"] > LIMIT),
            ("unloaded_net", result["net"] > LIMIT),
            ("force", result["score"] > 1),
            ("flight", result["unloaded"] is not None and result["unloaded"] > 1),
            ("local", result["local"] > 1.5),
        )
        if reject
    ]


def _primary(r, high, required, dt):
    active = np.flatnonzero(high)
    rms = r["support_rms_m"]
    peak = r["support_peak_m"]
    imp = r["support_impulse"]
    n = len(high)
    bad_shape = rms > DEFAULT.shape_m or peak > 2.5 * DEFAULT.shape_m
    bad_impulse = imp > LIMIT
    raw = score(required[active], dt, 0, active) if active.size else None
    corrected = score(required[active], dt, SIGMA, active) if active.size else None
    original_rms = raw is None or raw <= 1
    scope = bool(r["prior"] and r["core_safe"])
    air = bool(r["air_ok"])
    ancillary = scope and air and original_rms
    ok = ancillary and not (bad_shape or bad_impulse)
    rms_limit, peak_limit = shape_limits(n, SIGMA)
    # C retains the original stance/flight assignment, the fitted trajectory,
    # mean-force tests and support limits. No new admission based on an empty
    # height subset. J separately examines force at every unsupported sample.
    cal = (
        scope
        and air
        and not bad_impulse
        and rms <= rms_limit
        and peak <= peak_limit
        and corrected is not None
        and corrected <= 1
    )
    extra = {
        "shape" + str(round(w * 10)): ancillary
        and not bad_impulse
        and rms <= w * 0.001
        and peak <= w * 0.0025
        for w in WIDTHS
    }
    extra.update(
        no_shape=ancillary and not bad_impulse,
        no_impulse=ancillary and not bad_shape,
        no_high=bool(r["fit_support_passed"]),
        no_net=bool(r["fit_support_passed"]) and original_rms,
        no_rms=bool(r["fit_restricted_passed"]),
        no_core=bool(r["prior"]) and air and original_rms and not bad_shape and not bad_impulse,
        no_screen=bool(r["prior"]),
    )
    causes = [
        key
        for key, active_now in (
            ("flank", not r["flanked"]),
            ("prior", not r["prior"] and r["flanked"]),
            ("core", not r["core_safe"]),
            ("shape_and_impulse", bad_shape and bad_impulse),
            ("shape", bad_shape and not bad_impulse),
            ("impulse", bad_impulse and not bad_shape),
            ("net", not air),
            ("rms", not original_rms),
        )
        if active_now
    ]
    if ok != (not causes) or ok != (bool(r["fit_restricted_passed"]) and original_rms):
        raise ValueError("parent criteria drift")
    return bool(ok), bool(cal), extra, causes, raw, corrected


def _evaluate(t, e, r, feet, *, sweep=True):
    a, b = e.a, e.b
    n = b - a
    dt = float(t.f["dt"])
    com = t.com[a - 1 : b + 1]
    raw = np.diff(com, n=2, axis=0) / (G * dt**2) + [0.0, 0.0, 1.0]
    high = t.low[a:b] > 0.010
    side, _ = roll(t, feet, e, DEFAULT)
    cap, anchored, launch, landing = timing(feet, e, side, dt)
    ok, cal, extras, causes, plain, corrected = _primary(r, high, raw, dt)
    prior = bool(r["prior"])
    # The old core check was a point-estimate curvature filter. J replaces it
    # with simultaneous shape, local and integrated force tests over the
    # complete interval. It retains both endpoint, speed and plane checks.
    grid = np.where(anchored != 0, DEFAULT.load_cap, 0.0)
    # Acceleration of the foot can mimic a delayed launch. Require agreement
    # with the zero-delay hypothesis, including when both timing caps overlap.
    result = {s: trajectory(com, dt, grid, s) for s in (SIGMAS if sweep else (0.0, SIGMA))}
    shifted = {s: trajectory(com, dt, cap, s) for s in result} if np.any(cap != grid) else result

    def allowed(s):
        return prior and result[s]["passed"] and shifted[s]["passed"]

    joint = allowed(0.0)
    paired = allowed(SIGMA)
    v = result[SIGMA]
    time_variant = shifted[SIGMA]
    why = _joint_reasons(v, n, SIGMA)
    if v["passed"] == bool(why):
        raise ArithmeticError("joint reason mismatch")
    if not time_variant["passed"]:
        why.append("timing")
    if sweep:
        for name, sigma in zip(GRID, SIGMAS, strict=True):
            extras[name] = allowed(sigma)
        extras["time_grid"] = prior and v["passed"]
        extras["time_shift"] = prior and time_variant["passed"]
        extras["no_roll"] = prior and trajectory(com, dt, np.zeros(n), SIGMA)["passed"]
        extras["no_local"] = prior and not (
            (set(_joint_reasons(v, n, SIGMA)) | set(_joint_reasons(time_variant, n, SIGMA))) - {"local"}
        )
    no_roll = side == 0
    outside = np.linalg.norm(raw[no_roll], axis=1)
    labels = dict(
        start=a,
        end=b,
        frames=n,
        flanked=r["flanked"],
        prior=r["prior"],
        core_safe=r["core_safe"],
        high=int(high.sum()),
        roll=r["roll"],
        strict_roll=int((anchored != 0).sum()),
        free=v["free"],
        shifted_free=time_variant["free"],
        time_grid=int(prior and v["passed"]),
        time_shift=int(prior and time_variant["passed"]),
        unassigned=int(no_roll.sum()),
        force_rms_free=finite(np.sqrt(np.mean(outside**2))) if len(outside) else "",
        sg_contact=int(t.reads_stance[a:b].sum()),
        fitted_rms_mm=finite(r["support_rms_m"], 1000),
        fitted_peak_mm=finite(r["support_peak_m"], 1000),
        fitted_impulse=finite(r["support_impulse"]),
        high_mean=r["air_force"] if high.any() else "",
        high_rms=finite(plain * LIMIT) if plain is not None else "",
        standardized=finite(corrected) if corrected is not None else "",
        core_support_min_mm=finite(t.low[a:b].min(), 1000),
        launch_fraction=finite(launch),
        landing_fraction=finite(landing),
        joint_score=finite(v["score"]),
        joint_local=finite(v["local"]),
        joint_peak_force=finite(v["load_peak"]),
        joint_free_score=finite(v["unloaded"]) if v["unloaded"] is not None else "",
        joint_mean=finite(v["mean"]),
        joint_net=finite(v["net"]),
        joint_rms_mm=finite(v["rms"], 1000),
        joint_peak_mm=finite(v["peak"], 1000),
        first=causes[0] if causes else "pass",
        veto="+".join(causes),
        joint_veto="+".join(why),
        original_pass=int(ok),
        C_pass=int(cal),
        J_pass=int(joint),
        CJ_pass=int(paired),
    )
    return labels, extras


def plan(m, t, *, sweep=False, region=None):
    """Produce masks relative to a freshly recomputed rms_attach.

    A region limits event proposals only. Height evidence always uses the
    original intact spans. Only positions in the region are comparable in
    that mode, and complete scans are used to score the source recordings.
    """
    if len(m.frames) != len(t.keep) or float(t.f["dt"]) != m.dt:
        raise ValueError("different source clocks")
    other, stats = refine(m, t, full=False, region=region, audit=True)
    parent = risk_variants(t, other, region=region)
    base = parent["rms_attach"]
    masks = {name: base.copy() for name in ARMS[:4]}
    flags = witnesses(m, t)
    height = flags["all"]
    extras = {name: base.copy() for name in SWEEP} if sweep else {}
    feet = landmarks(t)
    observed = [e for e in intervals(t) if region is None or (e.a < region[1] and e.b > region[0])]
    rows = []
    for e, r in zip(observed, stats, strict=True):
        a, b = e.a, e.b
        if (a, b) != (r["start"], r["end"]):
            raise ValueError("events changed")
        row, settings = _evaluate(t, e, r, feet, sweep=sweep)
        sl = slice(a, b)
        if bool(row["original_pass"]) and not base[sl].all():
            raise ArithmeticError("parent missing")
        for method in ARMS[1:4]:
            if row[method + "_pass"]:
                masks[method][sl] = True
        if sweep:
            for k, ok in settings.items():
                if ok:
                    extras[k][sl] = True
            if not row["CJ_pass"]:
                extras["review_existing"][sl] = t.keep[sl]
        rows.append(dict(**row, parent_kept=int(base[sl].sum()), level=int(height[sl].sum())))
    for key in ARMS[:4]:
        masks["H" if key == "base" else key + "H"] = masks[key] & ~height
    for y in (*masks.values(), *extras.values()):
        if np.any(y & ~base & (t.contact | ~t.schedule.gate | ~t.x["eligible"])):
            raise ValueError("recovered outside the original scope")
    if sweep:
        for key, name in (("joint_zero", "J"), ("joint_050", "CJ")):
            np.testing.assert_array_equal(extras[key], masks[name])
    return Replay(masks, flags, rows, extras)


if __name__ == "__main__":
    from .run_joint_report import cli

    cli()
