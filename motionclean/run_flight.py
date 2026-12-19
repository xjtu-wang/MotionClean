"""Trace the frozen bridge mask through each missing contact and each gap.

The frame ledger, no-contact episodes and gaps between retained clips are
different partitions. No result in this file changes a classifier or index.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d

from .core import ranges
from .dynamics import G
from .heel_bridge import CONFIG, force_inputs, propose
from .kinematics import com_prior
from .lafan_probes import force_distance
from .rawclean import layers, raw_scan
from .scene_scan import _slide_evidence, classify, scene_scan
from .virtual_foot import NOMINAL, augment, foot_ids, heels
from .wrench_ablation import Schedule, contacts, schedule

ORDER = (
    "keep",
    "quality",
    "terrain",
    "plane",
    "edge",
    "guard",
    "policy",
    "asset",
    "slide",
    "nearby",
    "empty",
    "supported",
    "spread",
)
LIMIT = CONFIG.dynamic_limit
MIN_CORE = 4
GROUND = 0.020


@dataclass
class Trace:
    f: dict
    x: dict
    reason: np.ndarray
    a_reason: np.ndarray
    contact: np.ndarray
    side: np.ndarray
    z: np.ndarray
    speed: np.ndarray
    heel_xy: np.ndarray
    low: np.ndarray
    low_min: np.ndarray
    low_max: np.ndarray
    com: np.ndarray
    distance: np.ndarray
    schedule: Schedule
    radius: np.ndarray
    d3: np.ndarray
    reads_stance: np.ndarray

    @property
    def keep(self):
        return self.x["bridge"]

    @property
    def cuts(self):
        return self.x["cuts"]


def attribution(g, x, on, d, sch):
    """Assign a single first obstruction on the strict parent after whole-gap additions."""
    has = on.any(1)
    high = sch.scheduled & (d > LIMIT)
    slide = _slide_evidence(g, on)["slide_review"]
    checks = [
        x["bridge"],
        ~g["valid"] | (g["quality"] != 0),
        g["terrain"] != 1,
        ~np.isfinite(g["plane"]),
        g["edge"],
        ~g["proposal_guard"],
        g["policy_review"],
        g["asset_review"] | (g["interaction_bits"] != 0),
        slide,
        ~sch.gate,
        high & ~has,
        high & has,
    ]
    result = np.select(checks, ORDER[:-1], default=ORDER[-1])
    inherited = result == "spread"
    if np.any(inherited & (~sch.gate | high | (sch.scheduled & ~sch.retain))):
        raise ValueError("unexplained frame")
    return result


def dynamics_support(com, f, cuts, occupied):
    """Recover the actual quadratic-derivative stencil. Keep the 3-point probe in bounds."""
    n = len(com)
    d3 = np.full(n, np.nan)
    radius = np.zeros(n, int)
    mixed = np.zeros(n, bool)
    dt = float(f["dt"])
    for a, b in ranges(f["span"] >= 0, cut_edges=f["cut_edges"]):
        if b - a < 5:
            continue
        step = np.median(np.diff(f["time"][a:b]))
        width = min((b - a - 1) // 2, max(2, round(CONFIG.smooth_s / step / 2)))
        radius[a:b] = width
        mixed[a:b] = maximum_filter1d(occupied[a:b].astype(np.uint8), 2 * width + 1, mode="constant") > 0
    for a, b in ranges((f["span"] >= 0) & np.isfinite(com).all(1), f["frame"], f["time"], dt, cuts):
        if b - a >= 3:
            d3[a + 1 : b - 1] = force_distance(np.diff(com[a:b], 2, axis=0) / dt**2, False)
    return radius, d3, mixed & f["derivative_ok"]


def trace(m, frozen=None, *, scene_probe=None):
    quality, _ = raw_scan(m, "fusion")
    mask, cuts = layers(m.frames, quality["events"])
    if scene_probe is None:
        f, _ = scene_scan(m, mask, CONFIG, cut_edges=cuts)
    else:
        f = scene_probe(m, mask, CONFIG, cuts)
    f.update(classify(f, CONFIG, "fusion"))
    x = force_inputs(m, f)
    x.update(propose(x)[0])
    if frozen is not None:
        for k, v in x.items():
            np.testing.assert_array_equal(v, frozen[k], err_msg="frozen " + k)
    labels = np.full(len(m.frames), "", dtype="U96")
    for r in quality["quality_intervals"]:
        if r["status"] != "pass":
            i, j = np.searchsorted(m.frames, [r["start"], r["end"]])
            labels[i:j] = "+".join(r["reasons"])
    h = heels(m, f, CONFIG)
    g = augment(f, h, screened=True)
    on = contacts(g, CONFIG)
    occupied = on.any(1)
    d = force_distance(g["acc"], occupied, CONFIG.friction)
    sch = schedule(g, CONFIG, "source", x["eligible"], d)
    np.testing.assert_array_equal(sch.decision(d > LIMIT), x["screened"])
    why = attribution(g, x, on, d, sch)
    ids = foot_ids(f)
    z = np.column_stack([x["toe_offset"], x["offset"]])
    speed = np.column_stack([f["speed"][:, ids], np.linalg.norm(h.velocity[:, :, NOMINAL], axis=2)])
    feet = on[:, ids] | on[:, -2:]
    side = feet[:, 0].astype(int) + 2 * feet[:, 1]
    side[on[:, g["kinds"] != "foot"].any(1)] = 4
    heights = h.xyz[:, :, :, 2] - f["plane"][:, None, None]
    lows = np.minimum(x["toe_offset"].min(1)[:, None], heights.min(1))
    p = com_prior(m)
    return Trace(
        f,
        x,
        why,
        labels,
        occupied,
        side,
        z,
        speed,
        h.xyz[:, :, NOMINAL, :2],
        z.min(1),
        lows.min(1),
        lows.max(1),
        p,
        d,
        sch,
        *dynamics_support(p, f, x["cuts"], occupied),
    )


def arc_fit(points, dt):
    """Fit constant horizontal velocity and fixed vertical gravity vs unconstrained curvature.

    Return metres for 3D RMS, m/s² for free vertical acceleration, and a
    dimensionless RMS divided by that of a horizontal hover of equal length.
    Three samples allow curvature but not a test of its constancy.
    """
    p = np.asarray(points, dtype=float)
    n = len(p)
    if p.shape != (n, 3) or n < 3 or not np.isfinite(p).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("need finite uniformly spaced 3D points")
    t = (np.arange(n) - (n - 1) / 2) * dt
    q = 0.5 * (t * t - np.mean(t * t))
    residual = p - p.mean(0) - t[:, None] * (t @ p) / (t @ t)
    az = float(q @ residual[:, 2] / (q @ q))
    residual[:, 2] += G * q
    rms = float(np.sqrt(np.sum(residual**2) / n))
    return rms, az, rms / (G * np.sqrt(np.mean(q * q)))


def gap_runs(keep, cuts):
    """Gaps account for every pair of successive retained clips, including true cuts."""
    clips = list(ranges(keep, cut_edges=cuts))
    for (i, a), (b, j) in zip(clips, clips[1:]):
        yield i, a, b, j, bool(cuts[a : b + 1].any())


def finite(x, scale=1):
    return round(float(x * scale), 6) if np.isfinite(x) else ""


def episode_features(tr):
    """One complete absence between contacts, or an explicitly truncated absence.

    Geometry defines the core before looking at COM or frame decisions. Missing
    geometry never supplies positive evidence. Only one contiguous high region
    can be reviewed as an unambiguous candidate.
    """
    dt = float(tr.f["dt"])
    flight = tr.schedule.flight
    n = len(tr.keep)
    for a, b in ranges(~tr.contact, cut_edges=tr.cuts):
        bounded = bool(
            a and b < n and not tr.cuts[a] and not tr.cuts[b] and tr.contact[a - 1] and tr.contact[b]
        )
        before, after = (int(tr.side[a - 1]), int(tr.side[b])) if bounded else (0, 0)
        opposite = bool((before, after) in ((1, 2), (2, 1)))
        ss = slice(a, b)
        z = tr.low[ss]
        ok = bool(np.isfinite(z).all())
        high = list(ranges(z > GROUND)) if ok else []
        u, v = (a + high[0][0], a + high[0][1]) if len(high) == 1 else (a, a)
        core = slice(u, v)
        trim = round(0.04 / dt)
        fit_length = (
            (b - a) * dt > 0.12
            and (b - a) * dt <= 1.25
            and b - a - 2 * trim >= max(6, np.ceil(0.16 / dt - 1e-9))
        )
        score = tr.reason[ss] == "empty"
        event = dict(
            start=a,
            end=b,
            frames=b - a,
            bounded=int(bounded),
            prev=before,
            next=after,
            opposite=int(opposite),
            length_ok=int(fit_length),
            flight=int(flight[ss].sum()),
            kept=int(tr.keep[ss].sum()),
            lost_empty=int(score.sum()),
            gate=int(tr.schedule.gate[ss].all()),
            peak_mm=finite(np.max(z), 1000),
            regions=len(high) if ok else -1,
            clear20=int((z > GROUND).sum()),
            clear_every_model=int((tr.low_min[ss] > GROUND).sum()),
            core_start=u if v > u else "",
            core_end=v if v > u else "",
            core_n=v - u,
            core_empty=int((tr.reason[core] == "empty").sum()),
            core_kept=int(tr.keep[core].sum()),
            core_all_models=int(v > u and (tr.low_min[core] > GROUND).all()),
            raw_az="",
            raw_rms_mm="",
            relative="",
            smoothed_az="",
            smoothed_rms_mm="",
            strict_arc=0,
            arc_review=0,
            arc_flanks=0,
        )
        if v - u >= 3 and np.isfinite(tr.com[core]).all() and np.isfinite(tr.f["com"][core]).all():
            rms, az, rel = arc_fit(tr.com[core], dt)
            smooth, sa, _ = arc_fit(tr.f["com"][core], dt)
            event.update(
                raw_az=finite(az),
                raw_rms_mm=finite(rms, 1000),
                relative=finite(rel),
                smoothed_az=finite(sa),
                smoothed_rms_mm=finite(smooth, 1000),
            )
            # Compare against the same instantaneous normalized limit, as a
            # diagnostic only. An RMS test is weaker than pointwise balance.
            event["strict_arc"] = int(v - u >= MIN_CORE and rel <= LIMIT)
            # A less restrictive diagnostic inspired by the existing vertical
            # free-fall test. Its absolute RMS scale is a sensitivity parameter.
            event["arc_review"] = int(
                v - u >= MIN_CORE and rms <= 0.002 and rel <= 0.35 and abs(az + G) <= 0.35 * G
            )
            if event["arc_review"] and opposite and event["gate"]:
                event["arc_flanks"] = int(near_ends(tr, a, b, u, v, before, after))
        yield event


def near_ends(tr, a, b, u, v, before, after, *, boundary_points=None):
    """Tight illustrative roll/landing hypothesis, separate from the arc.

    The base test compares the same anatomical landmark on a supported side.
    That landmark need not be active. The optional sensitivity arm requires
    that the matched point itself be an inferred contact at that boundary.
    """
    if max(u - a, b - v) * float(tr.f["dt"]) > 0.075 or tr.cuts[a : b + 1].any():
        return False
    if not tr.keep[a - 1] or not tr.keep[b]:
        return False
    if not (tr.x["eligible"][a:b].all() and tr.schedule.gate[a:b].all()):
        return False
    if not np.isfinite(tr.z[a:b]).all() or np.min(tr.z[a:b]) < -0.020:
        return False
    for left, right, i, code in ((a, u, a - 1, before), (v, b, b, after)):
        if left == right:
            continue
        side = code - 1
        ankle_or_toe = np.array([side, side + 2])
        part = tr.z[left:right, ankle_or_toe]
        # A short rolling support may have higher angular speed than a
        # parked sole. Test the implied point location, not speed alone.
        ids = foot_ids(tr.f)
        sites = tr.f["sites"][:, ids[side], :2]
        heel_xy = tr.heel_xy[:, side]
        travel = np.stack(
            [np.linalg.norm(pts[left:right] - pts[i], axis=1) for pts in (sites, heel_xy)], axis=1
        )
        near = (np.abs(part) <= GROUND) & (travel <= 0.08)
        if boundary_points is not None:
            near &= boundary_points[i, ankle_or_toe]
        residual = force_distance(tr.f["acc"][left:right], True, CONFIG.friction)
        if not (near.any(1).all() and (residual <= LIMIT).all()):
            return False
    return True


def replay_arms(tr, events):
    """Accounting bounds and diagnostic ablations. No write to X or the parent schedule."""
    d = tr.distance
    high = d > LIMIT
    contact = tr.contact
    keep = tr.keep
    sch = tr.schedule
    out = {k: tr.x[k].copy() for k in ("toe", "screened", "heel", "bridge")}
    empty = ~contact

    # Preserve all baseline decisions for the optimistic leave-one-out
    # experiments. Recompute propagation; never silently unmask an A/B veto.
    def replay(override):
        return keep | sch.decision(high & ~override)

    out["ignore_empty"] = replay(empty)
    out["ignore_supported"] = replay(contact)
    out["ignore_all_force"] = keep | sch.gate
    out["ignore_flight"] = replay(empty & sch.flight)
    out["three_point"] = replay(empty & (tr.d3 <= LIMIT))
    for name in ("strict_core", "arc_core", "arc_event", "arc_anchored", "alternating"):
        out[name] = keep.copy()
    for r in events:
        if not r["opposite"] or not r["gate"]:
            continue
        sl = slice(r["start"], r["end"])
        if not tr.x["eligible"][sl].all():
            continue
        out["alternating"][sl] = True
        if r["core_n"] < MIN_CORE:
            continue
        core = slice(r["core_start"], r["core_end"])
        if r["strict_arc"]:
            out["strict_core"][core] = True
        if r["arc_review"]:
            out["arc_core"][core] = True
            out["arc_event"][sl] = True
            if r["arc_flanks"]:
                out["arc_anchored"][sl] = True
    for key, y in out.items():
        if key not in ("toe", "screened", "heel") and (
            (keep & ~y).any() or (y & ~out["ignore_all_force"]).any()
        ):
            raise ArithmeticError("changed parent or scope")
    return out
