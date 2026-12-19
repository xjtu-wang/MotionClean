"""Independent tests of unilateral support at the original sampling times.

All decisions below are counterfactual. A three-point slope difference is a
weighted mean over two sampling intervals. Any mean of admissible floor
forces remains in their common circular cone, even across touchdown. An
upward force in the cone could come from partial contact. This says nothing
about how accurately motion capture estimates the centroid.
"""

from __future__ import annotations

import numpy as np

from .core import ranges
from .dynamics import G
from .gait_dynamics import norm
from .gait_impact import screen
from .gait_resolution import Closures, combined
from .lafan_probes import force_distance


def local_support(t, q):
    """Keep the nominal flight test distinct from cone and low-foot evidence.

    `min_change` is a necessary position correction in *metres* at
    least one of the three samples, given the reference COM and friction.
    It is not an estimate of actual tracking error or an external force.
    """
    dt = float(t.f["dt"])
    if q.shape != (len(t.low), 3) or dt <= 0 or not np.isfinite(dt):
        raise ValueError("three-axis demand and positive step required")
    f = norm(q)
    z = q[:, 2]
    dist = force_distance((q - [0, 0, 1]) * G, True)
    out = {
        k: np.zeros(len(q), bool)
        for k in (
            "cone",
            "lift",
            "quiet",
            "unknown",
            "pressure",
            "interior",
            "one",
            "unsampled",
            "adverse",
            "severe",
            "timing",
            "possible",
            "low_force",
            "strict",
            "all_load",
        )
    }
    valid = t.f["valid"] & (t.f["quality"] == 0)
    live = np.isfinite(f) & valid
    out["unknown"] = live & ~np.isfinite(t.z).all(1)
    out["unsampled"] = valid & ~np.isfinite(f)
    out["severe"] = live & (dist > 0.45)
    # Delimit by measured clearance before looking at the detector's
    # contact mask. This catches two opposing bursts at apparent contacts.
    for a, b in ranges(live & np.isfinite(t.low) & (t.low > 0.001), cut_edges=t.cuts):
        if b - a < 2:
            continue
        sl = slice(a, b)
        force = f[sl]
        off = ~t.contact[sl]
        high = t.low[sl] > 0.010
        quiet = force < 0.14
        light = np.abs(z[sl]) < 0.14
        significant = force > 0.45
        edge = out["severe"][sl]
        horizontal = significant & (np.abs(z[sl]) < 0.18)
        outside = edge & (quiet.any() | (horizontal.sum() >= 2))
        out["cone"][sl] = outside
        if not off.any():
            continue
        raised = high & off
        peak = significant & raised
        weak = light & off
        impulse = (z[sl] > 0.45) & raised
        center = high.copy()
        center[[0, -1]] = False
        inner = peak & center
        calm = quiet & off
        contrary = light & ~quiet
        out["quiet"][sl] = calm
        out["timing"][sl] = impulse & ~inner
        out["possible"][sl] = impulse & ~inner & ~edge
        out["interior"][sl] = inner
        out["one"][sl] = peak
        out["strict"][sl] = (peak.any() & weak.any()) & off
        out["all_load"][sl] = peak.any() & off
        # An isolated upward thrust is distinct from an inward or shear
        # pulse. Also check alternating vertical and horizontal demands,
        # for which no sample needs to be completely quiet in 3-D.
        out["pressure"][sl] = ((calm.any() & peak.any()) | (impulse.any() & contrary.any())) & off
        out["adverse"][sl] = outside.any() & calm.any() & off
        out["low_force"][sl] = off & (t.low[sl] > 0.002) & (force > 0.45) & light
        out["lift"][sl] = off & impulse.any() & weak.any()
    out["min_change"] = dist * G * dt**2 / 4
    out["distance"] = dist
    return out


def assess(t, s, w, local, derived, ratio):
    d = screen(t, s, w, local, derived, ratio)
    evidence = local_support(t, d.scores["q"])
    d.scores["support"] = evidence
    base = s.masks["base"]
    close = Closures(base, t.cuts)
    n = len(base)
    pre, late = d.diagnostic["screen"]
    late = dict(late, missing=evidence["unknown"] | evidence["unsampled"])

    def put(name, observations, recovery=late):
        d.diagnostic[name] = (dict(observations), dict(recovery))
        d.masks[name] = close(combined(observations, n), combined(recovery, n))

    tilt = d.scores["posture"]
    original = dict(pre, posture=tilt["stable"] | tilt["low"])
    cone = evidence["cone"]
    put("conic", dict(original, cone=cone))
    initial = {k: v for k, v in original.items() if k not in ("intermittent", "separated")}
    impulse = evidence["pressure"] | evidence["adverse"]
    put("supported", dict(initial, cone=cone, impulse=evidence["lift"]))
    measure = dict(initial, cone=cone, impulse=impulse)
    put("selected", measure)
    put("guarded", dict(original, cone=cone, impulse=impulse))
    put("without_cone", dict(initial, impulse=evidence["pressure"]))
    put("without_impulse", dict(initial, cone=cone))
    put("without_impact", {k: v for k, v in measure.items() if k != "impact"})
    put("prior", measure, dict(late, raw=s.flags["disagree"] | s.flags["rejected"]))
    put("one_cycle", measure, dict(late, fit=s.flags["seen"] & ~w["fit"]))
    put("two_plus", measure, dict(late, fit=s.flags["seen"] & ~w["joint_fit"]))
    put("no_fit", measure, {k: v for k, v in late.items() if k != "fit"})
    # The optimistic ceiling only counts verifiable holes within a complete
    # cycle. It cannot overwrite a cut or any adverse observation.
    put(
        "with_review",
        measure,
        dict(outside=late["outside"], missing=evidence["unknown"] | evidence["unsampled"]),
    )
    return d
