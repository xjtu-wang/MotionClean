"""Whole-interval Run review on top of run_dynamic.longer; no training exports."""

import numpy as np

from .core import ranges
from .gait_tolerance import persist
from .run_dynamic import repeated_load


def context(d, previous):
    dt = float(d["dt"])
    z, vel, q = d["z"], d["speed"], d["q"]

    def flag(*keys):
        return np.logical_or.reduce([d[k] for k in keys])

    def pre(*keys):
        return flag(*("p_" + k for k in keys))

    ids = d["ids"]
    cuts = d["cuts"] | np.r_[True, np.diff(ids) != 0]
    stable = (np.abs(z) <= 0.015) & (vel <= 0.30)
    anchor = np.zeros_like(previous)
    for j in range(4):
        anchor |= persist(stable[:, j], cuts, max(2, round(0.06 / dt)))
    # One grounded foot can contradict an isolated raised swing-foot vote.
    terrain = d["terrain"]
    unknown = (terrain == 0) & d["one_sided_level"] & anchor
    level = flag(
        "level_change",
        "level_drift",
        "mixed_support",
        "intermediate_level",
        "open_descent",
        "local_slope",
    )
    surface = pre(
        "terrain",
        "step",
        "incline",
        "ankle",
        "landing_delta",
        "lateral_height",
        "plane_boundary",
        "roll_change",
    )
    pose = pre("heel", "pitch", "stable_roll", "moving_roll")
    reject = ~d["safety"] | ~d["eligible"] | d["height"] | d["edge"] | level | surface
    reject |= (
        d["asset_review"] | d["policy_review"] | (d["interaction_bits"] != 0) | ~d["proposal_guard"]
    )
    reject |= pre(
        "blind",
        "posture",
        "endpoint_motion",
        "endpoint_pressure",
        "uncalibrated",
        "still_pressure",
        "open_end",
        "below_edge",
        "impact",
        "support_distance",
        "tube",
        "stationary",
    )
    reject |= np.isin(d["reason"], ["slide", "policy", "asset", "guard", "edge", "quality", "plane"]) | (
        d["side"] == 4
    )
    low = d["low"]
    mag = np.linalg.norm(q, axis=1)
    reject |= repeated_load(low, d["contact"], q, ids)
    reject |= pre("constant") | (low < -0.035) | ~np.isfinite(mag)
    reject |= persist((low < -0.020), cuts, max(2, round(0.1 / dt)))
    # Check motion through the air independently of speed along the ground.
    reject |= persist((low > 0.015) & (q[:, 2] > 0.6), cuts, max(3, round(0.15 / dt)))
    reject |= persist(
        (low > 0.003) & (abs(q[:, 2] - 1) < 0.15) & ~d["contact"], cuts, max(3, round(0.2 / dt))
    )
    reject |= (low > 0.015) & ~d["contact"] & (mag > 2.0)
    # Reject isolated large spikes without load on either adjacent sample.
    spikes = (q[:, 2] > 2) & (low > 0)
    spikes[1:-1] &= (q[:-2, 2] < 0.5) & (q[2:, 2] < 0.5)
    alternating = (
        (np.sum(q[1:, :2] * q[:-1, :2], axis=1) < -0.30)
        & (abs(q[1:, 2]) < 0.15)
        & (abs(q[:-1, 2]) < 0.15)
        & ~cuts[1:]
    )
    shock = spikes | np.r_[alternating, False] | np.r_[False, alternating]
    arms = {k: previous.copy() for k in ("floor", "near", "both", "motion", "open", "maximal")}
    for a, b in ranges(~previous, cut_edges=d["cuts"]):
        if (
            not a
            or b == len(previous)
            or not previous[a - 1]
            or not previous[b]
            or cuts[a : b + 1].any()
        ):
            continue
        s = slice(a, b)
        w = (b - a) * dt
        if reject[s].any() or terrain[a - 1] != 1 or terrain[b] != 1:
            continue
        if not np.allclose(d["plane"][a - 1 : b + 1], d["plane"][a - 1], atol=1e-8, rtol=0):
            continue
        nearby = d["reason"][s] == "nearby"
        uncertain = terrain[s] != 1
        ok = (d["scene"][s] | nearby | unknown[s]).all()
        if not ok or not ((terrain[s] == 1) | unknown[s]).all():
            continue
        if uncertain.any() and (w > 0.35 or not anchor[s].all()):
            continue
        if nearby.any() and not anchor[s].any():
            continue
        if w > 2.0:
            continue
        arms["maximal"][s] = True
        speed = np.linalg.norm(np.diff(d["xy"][a - 1 : b + 1], axis=0), axis=1).mean() / dt
        fast = speed >= 1.4
        if d["mm"][s].max() > 20 or d["res"][s].max() > 2.2 or mag[s].max() > 4:
            continue
        if shock[s].any():
            continue
        if not fast and (
            w > 0.5 or pose[s].any() or pre("rigid", "tensile", "buried", "depth")[s].any()
        ):
            continue
        if fast and w > 1.75:
            continue
        arms["open"][s] = True
        if pose[s].any() or pre("depth", "buried")[s].any():
            continue
        arms["motion"][s] = True
        if not (nearby.any() or uncertain.any()) or w > 0.70:
            continue
        if pre("rigid", "tensile")[s].any():
            continue
        if not nearby.any():
            arms["floor"][s] = True
        if not uncertain.any():
            arms["near"][s] = True
        arms["both"][s] = True
    return arms


def mild_event(e, dt):
    return (
        e["reason"] == "direction_reversals"
        and e["part"].endswith(("ToeBase", "Foot", "Leg"))
        and e["score"] <= 1.5
        and e["action"] == "review"
        and (e["end"] - e["start"]) * dt < 0.101
    )


def evaluate(m, *, observe=None):
    """Run full baseline, then rerun the scene after regrading isolated limb jitter."""
    from .gait_tolerance import Review
    from .local_terrain import FIELDS
    from .rawclean import layers, raw_scan
    from .run_dynamic import landing_trials, proposals, release_cycle
    from .run_flight import trace
    from .run_levels import witnesses
    from .scene_scan import scene_scan
    from .tolerance_controls import replay

    def compute(probe=None):
        t = trace(m, scene_probe=probe)
        s, d = replay(m, scene_probe=probe)
        r = Review(s, d)
        f = r.field(10)
        np.testing.assert_array_equal(t.cuts, s.cuts)
        np.testing.assert_allclose(t.f["plane"], s.f["plane"], equal_nan=True)
        keys = (
            *FIELDS,
            "edge",
            "policy_review",
            "asset_review",
            "interaction_bits",
            "proposal_guard",
            "terrain",
            "plane",
        )
        data = {k: t.f[k] for k in keys}
        data.update(
            scene=t.schedule.gate,
            reason=t.reason,
            eligible=t.x["eligible"],
            height=witnesses(m, t)["all"],
            speed=t.speed,
            low=t.low,
            side=t.side,
            contact=t.contact,
            z=t.z,
            cuts=t.cuts,
            q=f.q,
            mm=f.centre_mm,
            res=f.residual,
            ids=f.ids,
            dt=m.dt,
            xy=m.xyz[:, 0, :2],
            safety=r.safety,
            **{"p_" + k: v for k, v in r.pre.items()},
        )
        if observe is not None:
            observe(t, data, probe is not None)
        return r, data

    r, data = compute()
    permit = (
        data["scene"]
        & data["eligible"]
        & ~data["height"]
        & r.safety
        & np.isfinite(r.t.low_min)
        & np.isfinite(r.t.low_max)
    )
    prev = release_cycle(r, permit, proposals(r)["W300"])
    old = landing_trials(r, permit, prev)["longer"]
    arms = dict(old=old, **context(data, old))
    events = raw_scan(m, "fusion")[0]["events"]
    keep = [e for e in events if not mild_event(e, m.dt)]
    mask, edges = layers(m.frames, keep)
    np.testing.assert_array_equal(edges, layers(m.frames, events)[1])
    edges = data["cuts"]
    second = arms
    if len(keep) < len(events):

        def probe(m, initial, cfg, cuts):
            return scene_scan(m, mask, cfg, cut_edges=cuts)[0]

        _, updated = compute(probe)
        updated["cuts"] = updated["cuts"] | edges
        second = context(updated, old)
    for name in ("motion", "open", "maximal"):
        arms[name + "A"] = arms[name] | second[name]
    for y in arms.values():
        if (old & ~y).any() or (y & (mask != 0)).any():
            raise ValueError("Unexpected change outside review scope")
    return arms, edges
