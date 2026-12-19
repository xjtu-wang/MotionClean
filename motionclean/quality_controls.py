"""Source-rate and clean fast-motion controls for A and its effect on B.

All constructed FK trajectories have continuous source clocks and no tracking
glitches. Physical feasibility is not required to test a record-quality rule.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .benchmark_a import METHODS, _challenge, intervention_window, observations
from .build_views import flat_mask
from .compare import event_score, events_cost
from .core import digest, lines, write
from .counterfactual import J1
from .evaluate import inject
from .inventory import environment, frozen, load_source, parallel
from .rawclean import layers
from .scene_controls import CASES, _motion, _template, control_motion
from .scene_scan import classify, scene_scan
from .training import center_mask

EXTRA = ("smooth_reach", "constant_rate", "fast_kick", "repeat_dance", "time_warp", "rest")
SENTINELS = ("A0", "A1-pre-restart", "A1", "A3", "rawclean", "fusion", "fusion-rotation", "fusion-root")


def _quintic(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)


def continuous(case, fps):
    if case not in EXTRA:
        return control_motion(case, fps)
    base = _template()
    n = int(4 * fps)
    t = np.arange(n) / fps
    cols = [(node.name, ch) for node in base.nodes for ch in node.channels]
    raw = np.zeros((n, len(cols)))
    raw[:, 2] = 0.94

    def put(name, angle, axis="X"):
        raw[:, cols.index((name, axis + "rotation"))] = angle

    if case in ("smooth_reach", "constant_rate", "repeat_dance", "time_warp"):
        a = np.clip(t - 1.0, 0.0, 1.0)
        if case == "smooth_reach":
            u = _quintic(a)
        elif case == "constant_rate":
            # Ramp speed up for .2s and down for .2s. The middle .6s is exactly linear.
            u = (
                np.where(a < 0.2, 2.5 * a * a, np.where(a > 0.8, 0.8 - 2.5 * (1 - a) ** 2, a - 0.1))
                / 0.8
            )
        elif case == "repeat_dance":
            u = np.sin(np.pi * t) ** 2
        else:
            # No missing observation. Change continuous speed within one sampling period.
            # Smooth derivatives at both endpoints, as in the paired hidden-gap example.
            u = (t + _quintic((t - 2.0 + 1 / fps) * fps) / fps) / 4
        for side in ("Left", "Right"):
            for name, angle in (("Shoulder", 45.0), ("Elbow", 22.5), ("Hand", -15.75)):
                put(side + name, angle * u)
        for name, angle in (("Head", 14.4), ("Chest", 15.3), ("Spine", 9.0)):
            put(name, angle * u, "Z")
        if case == "smooth_reach":
            put("Head", 0.075 * np.sin(2.1 * t), "Y")
    if case == "fast_kick":
        rise = _quintic((t - 1.0) / 0.29)
        fall = _quintic((t - 1.39) / 0.38)
        u = rise - fall
        bend = _quintic((t - 0.98) / 0.16) - _quintic((t - 1.17) / 0.17)
        put("LeftHip", 105 * u)
        put("LeftKnee", -68 * bend - 9 * u)
        put("LeftAnkle", 12 * u)
        put("Spine", -15 * u)
        put("RightShoulder", 48 * u)
        put("LeftShoulder", -32 * u)
        put("Chest", 13 * u, "Z")
        put("Head", 0.15 * np.sin(t * 2), "Y")
    return _motion(base, base.nodes, raw, fps)


def paired_warp(fps):
    """An unbroken smooth traversal and a true gap with identical sampled observations."""
    warped = continuous("time_warp", fps)
    # Construct the nominal clock via the same multiplication on both arms.
    # Division by fps differs by one ulp at some positions.
    warped = replace(warped, time=warped.frames * warped.dt)
    j = 2 * fps
    # The continuous example's post-edge samples lie one step further in phase.
    raw = np.insert(warped.raw, j, (warped.raw[j - 1] + warped.raw[j]) * 0.5, axis=0)
    uniform = _motion(warped, warped.nodes, raw, fps)
    skipped, key = inject(uniform, "hidden1", 0, j)
    for name in ("frames", "time", "xyz", "local", "world", "valid"):
        if not np.array_equal(getattr(warped, name), getattr(skipped, name)):
            raise ValueError("samples differ in " + name)
    return warped, skipped, key


def clean_case(job):
    case, fps = job
    if case == "demo_clean":
        m, _ = intervention_window(_template(), "fixture", 2026)
    else:
        m = continuous(case, fps)
    arms, _ = observations(m, {})
    results = []
    scans = {}
    for name, events in arms.items():
        row = dict(
            case=case,
            fps=fps,
            method=name,
            source="synthetic",
            status="passed",
            dt=m.dt,
            known_record_fault=False,
            tracking_control="constructed_fk",
            samples=len(m.time),
            **events_cost(m, events),
            actions=Counter(e["action"] for e in events),
            signal=Counter(e["reason"] for e in events if e["action"] != "hint"),
            proposals=Counter(e["reason"] for e in events if e["action"] == "hint"),
        )
        if name in SENTINELS:
            q, c = layers(m.frames, events)
            key = (np.packbits(q == 2).tobytes(), np.packbits(c).tobytes())
            if key not in scans:
                f, _ = scene_scan(m, q, cut_edges=c)
                scans[key] = {**f, **classify(f, variant="fusion")}
            z = {**scans[key], "quality": q}
            available = flat_mask(z) & (q == 0) & z["valid"]
            row["joint_center_s"] = center_mask(z, available, constant_plane=True).sum() * m.dt
        results.append(row)
    return results


def pulse_case(fps, millimeters, scene="rest"):
    x = continuous(scene, fps)
    baseline, _ = observations(x, {})
    observed, key = inject(x, "pulse", 2026, 2 * fps, millimeters / 270)
    arms, _ = observations(observed, {})
    return [
        dict(
            fps=fps,
            mm=millimeters,
            case=scene,
            unmodified_unsafe=event_score(x, key, baseline[name])["unsafe_centers"],
            unmodified_usable=event_score(x, key, baseline[name])["usable_centers"],
            reasons=Counter(e["reason"] for e in events if e["action"] != "hint"),
            method=name,
            dt=observed.dt,
            **event_score(observed, key, events, baseline[name]),
        )
        for name, events in arms.items()
        if name in SENTINELS or name == "fusion-no-rescue"
    ]


def j1_cases(job):
    root, meta, j, subset = job
    if meta["split"] != "development" or meta["sha256"] != J1:
        raise ValueError("J1 diagnostic is development only")
    m = replace(load_source(root, meta), raw=None)
    ref, _ = observations(m, {})
    results = []
    for fault in subset:
        sample, key = _challenge(m, fault, 113, j)
        versions, _ = observations(sample, {})
        for name in (
            "A1",
            "rawclean",
            "raw-no-jump",
            "raw-no-sync",
            "fusion-v1",
            "fusion",
            "fusion-no-burst",
            "fusion-no-jump",
            "fusion-exact",
            "fusion-root",
            "fusion-rotation",
        ):
            events = versions[name]
            signatures = [e for e in events if e["reason"] == "interpolation_signature"]
            results.append(
                dict(
                    source_sha256=J1,
                    start=j,
                    fault=fault,
                    method=name,
                    dt=m.dt,
                    status="passed",
                    seed=113,
                    exact_signature=any(
                        e["start"] == key["start"] and e["end"] == key["end"] for e in signatures
                    ),
                    exact_review=any(
                        e["action"] == "review" and e["start"] == key["start"] and e["end"] == key["end"]
                        for e in signatures
                    ),
                    round_trip_max_m=key.get("round_trip_max_m"),
                    **event_score(sample, key, events, ref[name]),
                )
            )
    return results


def run_study(out, run=None, root=None, workers=1):
    if (run is None) != (root is None):
        raise ValueError("specify both inventory and data root")
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    cases = [(case, fps) for case in CASES + EXTRA for fps in (30, 60, 120)] + [("demo_clean", 120)]
    clean = [r for batch in parallel(clean_case, cases, workers) for r in batch]
    lines(out / "clean.jsonl", clean)
    print("negative controls", len(cases), len(clean), flush=True)
    pulses = [
        r
        for rate in (30, 60, 120)
        for mm in (5, 10, 15, 20, 30, 45, 60, 90, 135, 270)
        for scene in ("rest", "smooth_reach")
        for r in pulse_case(rate, mm, scene)
    ]
    lines(out / "pulses.jsonl", pulses)
    identical = []
    for fps in (30, 60, 120):
        real, missing, key = paired_warp(fps)
        first, _ = observations(replace(real, raw=None), {})
        second, _ = observations(replace(missing, raw=None), {})
        for name in METHODS:
            if first[name] != second[name]:
                raise ValueError("scanner used hidden information")
            identical.append(
                dict(
                    fps=fps,
                    method=name,
                    identical=True,
                    proposed=event_score(missing, key, second[name])["matches"],
                    lost_s=events_cost(real, first[name])["base_center_s"]
                    - events_cost(real, first[name])["center_s"],
                )
            )
    lines(out / "alias.jsonl", identical)
    samples = []
    if run is not None:
        match = [r for r in frozen(run) if r["split"] == "development" and r["sha256"] == J1]
        if len(match) != 1:
            raise ValueError("requires one frozen J1 development recording")
        faults = tuple(f"{kind}{n}" for kind in ("fill", "rounded", "noisy") for n in (1, 3, 6))
        tasks = [
            (
                root,
                match[0],
                j,
                faults
                + ("drop1", "drop3", "drop6", "hidden1", "hidden3", "hidden6", "jitter", "freeze300"),
            )
            for j in (280, 450, 570)
        ]
        tasks.extend((root, match[0], j, faults) for j in range(68, 1060, 33))
        tasks.extend((root, match[0], j, ("jitter", "freeze300")) for j in (515, 620, 640, 700))
        samples = [r for batch in parallel(j1_cases, tasks, workers) for r in batch]
        lines(out / "j1.jsonl", samples)
    write(
        out / "summary.json",
        dict(
            environment=environment(),
            workers=workers,
            elapsed_s=perf_counter() - start,
            source_freeze=digest(run / "freeze.json") if run else None,
            methods=METHODS,
            controls=len(cases),
            rows=len(clean),
            pulses=len(pulses),
            aliases=len(identical),
            j1_rows=len(samples),
            j1_parents=int(bool(samples)),
            authority="review",
            note="No source fault in constructed controls. All J1 interventions are on the same single development take.",
        ),
    )
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    print("pulse/alias/J1 rows", len(pulses), len(identical), len(samples))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    run_study(**vars(cli.parse_args()))
