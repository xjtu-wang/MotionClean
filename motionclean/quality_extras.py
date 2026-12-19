"""Additional review evidence for the fusion study. These are not historical rules."""

from __future__ import annotations

import numpy as np

from .core import ranges
from .kinematics import cosine, norm
from .quality_scan import rotation_increment


def recurring_edge(raw, events, locked_mask, locked_cuts):
    """Demote only a candidate meter jump that repeats with a two-sample period.

    Test a *proposal* before committing the cut. Source gaps, format damage,
    v3 cuts, orientation jumps and isolated pulses are already immutable.
    Every named site must agree. A different-amplitude step in a burst survives.
    """
    m = raw["m"]
    candidates = {
        int(np.searchsorted(m.frames, e["start"])): e
        for e in events
        if e["module"] == "jump" and e["reason"] == "step_m"
    }
    if not candidates:
        return set()
    names = {name: k for k, name in enumerate(raw["names"])}
    scale = raw["scale"]
    suppressed = set()
    for a, b in m.pieces(locked_mask != 2, locked_cuts):
        if b - a < 6:
            continue
        for j, e in candidates.items():
            if not a < j < b:
                continue
            # Require a full five-step cycle including this candidate, not
            # just an isolated spike adjacent to an unrelated oscillation.
            idx = [names[name] for name in e["part"].split(",")]
            for start in range(max(a, j - 5), min(j, b - 5)):
                p = raw["points"][start : start + 6, idx]
                d = np.diff(p, axis=0)
                change = np.diff(d, axis=0)
                if (norm(change) < 0.009 * scale).any():
                    continue
                if (cosine(change[:-1], change[1:]) > -0.85).any():
                    continue
                if (norm(d[2:] - d[:-2]) > 0.004 * scale).any():
                    continue
                if np.any(np.abs(np.diff(m.time[start : start + 6]) / m.dt - 1) > 1e-4):
                    continue
                suppressed.add(e["start"])
                break
    return suppressed


def constant_rotation_run(ledger, raw, a, b, tolerance):
    """Report near-constant SO(3) increments bracketed by different increments.

    This is an interpolation signature, not a claim about erased measurements.
    An editor can intentionally produce the same sequence. It does not survive
    arbitrary rounding, post-FK noise or general higher-order interpolation reliably.
    """
    m = raw["m"]
    if b - a < 5 or np.any(np.abs(np.diff(m.time[a:b]) / m.dt - 1) > 1e-4):
        return
    dq = rotation_increment(raw["rot"][a:b])
    delta = norm(np.diff(dq, axis=0))
    active = (norm(dq[:-1]) > np.deg2rad(0.005)) & (norm(dq[1:]) > np.deg2rad(0.005))
    votes = (delta <= tolerance) & active
    eligible = (votes.sum(1) >= 7) & (delta.max(1) <= tolerance)
    if not eligible.any():
        return
    # Decode root translation in its parent coordinates. A world rotation
    # alone must not invalidate a linear interpolation in these channels.
    root = m.xyz[a:b, m.root]
    parent = m.nodes[m.root].parent
    if parent >= 0:
        root = np.einsum("nji,nj->ni", m.world[a:b, parent], root - m.xyz[a:b, parent])
    else:
        from .ingest import basis

        root = root @ basis(m.up)
    root_curve = np.abs(np.diff(root, n=2, axis=0)).max(1)
    for lo, hi in ranges(eligible):
        if lo == 0 or hi == len(delta):
            continue
        sides = min(int((delta[lo - 1] > 1e-5).sum()), int((delta[hi] > 1e-5).sum()))
        if sides >= 3:
            error = float(root_curve[lo:hi].max())
            moved = float(norm(root[hi + 1] - root[lo]))
            # For a BVH with 5 decimals, [1,-2,1] can incur two last-place
            # units of error. Constant velocity throughout has no boundaries.
            unit = 1e-5 * m.scale
            bounded = (
                error <= 2.0 * unit + 1e-12 and min(root_curve[lo - 1], root_curve[hi]) > 2.0 * unit
            )
            credible = bool(bounded and moved > max(5 * unit, 0.0005) and (hi - lo) * m.dt < 0.15)
            ledger.emit(
                a + lo + 1,
                a + hi + 1,
                "interp",
                "interpolation_signature",
                "review",
                "whole_body",
                int(votes[lo:hi].sum(1).min()),
                context=2,
                changed_outside=sides,
                tolerance_rad=tolerance,
                residual_rad=float(delta[lo:hi].max()),
                root_supported=credible,
                root_accel_step_m=error,
                root_travel_m=moved,
            )


def pulse_residual(ledger, raw, a, b):
    """Two-sided root prediction for a small common impulse during fast motion."""
    m = raw["m"]
    if b - a < 7 or np.any(np.abs(np.diff(m.time[a:b]) / m.dt - 1) > 1e-4):
        return
    p = raw["points"][a:b]
    # Estimate the root offset from both sides of the center, omitting the center.
    d = np.diff(p[:, 0], axis=0)
    left = d[2:-3] - (1.5 * d[1:-4] - 0.5 * d[:-5])
    right = -d[3:-2] + (1.5 * d[4:-1] - 0.5 * d[5:])
    average = (left + right) * 0.5
    peak = norm(average)
    stable = norm(left - right) < 0.25 * peak
    # Opposite impulses in neighboring *relative* poses suggest an articulated
    # motion, not a global tracking offset. Require broad spatial support.
    hit = stable & (peak >= 0.01056 * raw["scale"] * min(1.0, 120 * m.dt))
    for i in np.flatnonzero(hit):
        j = i + 3
        shift = p[j] - 0.5 * (p[j - 1] + p[j + 1])
        common = norm(shift - average[i]) < 0.25 * peak[i]
        if common.sum() >= 12 and norm(d[j] - d[j - 1]) > 1.6 * peak[i]:
            ledger.emit(
                a + j,
                a + j + 1,
                "rescue",
                "paired_root_residual",
                "review",
                "whole_body",
                peak[i],
                context=3,
                common_sites=int(common.sum()),
            )
