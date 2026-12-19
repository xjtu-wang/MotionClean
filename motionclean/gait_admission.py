"""Decision ledger for the gated stride experiment. Never consumed by exporters.

No reference interval, synthetic label or actor identifier enters this file.
Every arm starts with the same CJH clips and fills only complete gaps bounded
by two retained frames on the same intact segment and support plane.
"""

from __future__ import annotations

from .gait_bounds import contrast, pressure
from .gait_certificate import envelope
from .gait_loads import tests
from .gait_resolution import Closures, combined

MAIN = (
    "original",
    "phase",
    "selected",
    "guarded",
    "balanced",
    "tight",
    "negative",
    "common5",
    "bounded",
    "restricted",
    "time",
    "less",
    "check_model",
    "check_force",
)
DETAIL = MAIN + (
    "common1",
    "common2",
    "common3",
    "common4",
    "common6",
    "ref5",
    "nearest5",
    "time5",
    "one5",
    "no_echo",
    "no_floor",
    "no_mass_gate",
    "no_cycle_fit",
    "two_cycle_fit",
    "one_cycle_fit",
    "only_added",
    "no_joint",
    "no_spin",
    "simplified",
    "brief",
)
EXPLAIN = ("common5", "bounded", "restricted")


def classify(t, s, w, d, tracks, *, detail=False):
    """A two-level measured-vs-model audit with thresholds in SI units."""
    d.masks["original"] = s.masks["base"]
    tests(t, s, w, d)
    initial, late = d.diagnostic["balanced"]
    # Distinguish the repeated pulse check from a combination of several
    # concurrent review reasons in the gap summary.
    pre = {(k if k != "multiple" else "alternating"): v for k, v in initial.items()}
    n = len(t.keep)
    base = s.masks["base"]
    close = Closures(base, t.cuts)

    def record(arm, p, after=late):
        d.diagnostic[arm] = (dict(p), dict(after))
        d.masks[arm] = close(combined(p, n), combined(after, n))

    def remove(p, *keys):
        return {k: v for k, v in p.items() if k not in keys}

    measures = pressure(t, d.scores["q"])
    e = envelope(t, tracks)
    d.scores["bound"] = e
    d.scores["pressure_pairs"] = measures
    signed = dict(pre, tensile=measures["negative"])
    record("negative", signed)
    common = dict(signed, common=e["common"] > 0.005)
    record("common5", common)
    bounded = dict(common, echo=measures["spaced"], flat=measures["flat"])
    record("bounded", bounded)
    record("restricted", dict(bounded, common=e["common"] > 0.003))
    # Cost and transfer to shape changes when replacing selected early guards.
    h = contrast(t, d.scores["q"])
    policy = remove(bounded, "phase", "spin", "impulse")
    local = dict(policy, **h)
    record("less", local)
    record("time", dict(local, impulse=pre["impulse"], spin=pre["spin"]))
    # These clocks are NOT a proposal to accept an arbitrary unknown gap.
    # check_model requires independent confirmation of all late vetoes,
    # check_force additionally needs direct evidence about local loads.
    independent = {k: late[k] for k in ("outside", "missing")}
    record("check_model", bounded, independent)
    record(
        "check_force",
        remove(bounded, "bias", "phase", "spin", "impulse", "pair", "coherent"),
        independent,
    )
    if detail:
        for level in (1, 2, 3, 4, 6):
            record(f"common{level}", dict(signed, common=e["common"] > level * 0.001))
        record("one5", dict(signed, common=e["one_step"] > 0.005))
        record("ref5", dict(signed, common=e["reference"] > 0.005))
        record("nearest5", dict(signed, common=e["nearest"] > 0.005))
        record("time5", dict(signed, common=envelope(t, tracks, asymmetric=True)["common"] > 0.005))
        record("no_echo", remove(bounded, "echo"))
        record("no_floor", remove(bounded, "flat"))
        record("no_mass_gate", remove(bounded, "common"))
        record("no_cycle_fit", bounded, remove(late, "fit"))
        record("one_cycle_fit", bounded, dict(late, fit=s.flags["seen"] & ~w["fit"]))
        record("two_cycle_fit", bounded, dict(late, fit=s.flags["seen"] & ~w["joint_fit"]))
        record("only_added", {}, dict(bounded, **late))
        record("no_joint", remove(bounded, "spin", "phase"))
        record("no_spin", remove(bounded, "spin"))
        record("simplified", policy)
        record("brief", dict(local, impulse=pre["impulse"]))
    for arm, parent in (
        ("negative", "balanced"),
        ("common5", "negative"),
        ("bounded", "common5"),
        ("restricted", "bounded"),
        ("bounded", "check_model"),
        ("check_model", "check_force"),
    ):
        if (d.masks[arm] & ~d.masks[parent]).any():
            raise AssertionError((arm, parent))
    for arm in MAIN:
        y = d.masks[arm]
        if (y & (~t.f["valid"] | (t.f["quality"] != 0))).any() or (y & ~base & ~s.flags["seen"]).any():
            raise ValueError("source eligibility changed for " + arm)
    return d


BENCHMARK = (
    "base",
    "phase",
    "selected",
    "guarded",
    "balanced",
    "negative",
    "common5",
    "bounded",
    "restricted",
    "time",
    "less",
    "check_model",
    "check_force",
)


def motion_decision(m):
    """Full reference path from FK without synthetic labels or stored results."""
    from .gait_bank import capture, inputs
    from .gait_consistency import assess
    from .gait_impact import pitch_ratio
    from .run_flight import trace
    from .run_gait import plan

    t = trace(m)
    s = plan(m, t)
    measurements, _ = capture(m, t, s)
    data = inputs(measurements)
    d = assess(*data, pitch_ratio(m))
    classify(*data[:3], d, data[-1]["tracks"])
    return t, d
