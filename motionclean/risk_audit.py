"""Audit record and support decisions on unlabelled original motion.

These are overlapping playback strata. A high speed or an inferred low sole is
not a label. No masks are changed or returned to the scanner.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .build_views import flat_mask
from .compare import strata
from .core import digest, interval, lines, ranges, read, rows, write
from .inventory import environment, frozen, load_arrays, parallel
from .pipeline import verify_snapshot
from .rawclean import layers
from .score_a import verify
from .training import Windows, center_mask


def exposure(centers, condition, windows):
    """Return centers whose complete historical/derivative/future stencil intersects condition."""
    slots = np.flatnonzero(centers)
    lo = slots - windows.history - windows.derivative
    hi = slots + windows.future + windows.derivative + 1
    if (lo < 0).any() or (hi > len(condition)).any():
        raise ValueError("unsafe boundary in supplied centers")
    p = np.r_[0, np.cumsum(condition)]
    out = np.zeros_like(centers, dtype=bool)
    out[slots] = p[hi] > p[lo]
    return out


def flags(f, q):
    """No injected information or external labels. Derivatives are within contiguous spans."""
    ok = f["valid"] & (f["span"] >= 0)
    dt = float(f["dt"])
    speed = np.linalg.norm(f["velocity"][:, :2], axis=1)
    hip = q["hip"]
    brake = np.zeros(len(ok), bool)
    rise = np.zeros(len(ok), bool)
    angle = np.zeros(len(ok), bool)
    w = max(1, round(0.25 / dt))
    for a, b in ranges(ok, f["frame"], f["time"], dt, f["cut_edges"]):
        if b - a > w:
            brake[a + w : b] = (speed[a : b - w] > 2.0) & (speed[a : b - w] - speed[a + w : b] >= 1.25)
            rise[a + w : b] = (hip[a + w : b, 2] - hip[a : b - w, 2] > 0.15) & (
                hip[a : b - w, 2] - f["plane"][a : b - w] < 0.65
            )
        ids = np.array([name.endswith(("Leg", "Foot", "Hip", "Knee", "Ankle")) for name in q["joint"]])
        if ids.any():
            angle[a + 1 : b] = (q["angle"][a + 1 : b, ids] / dt > 8).any(1)
    feet = f["kinds"] == "foot"
    nonfoot = (f["kinds"] == "palm") | (f["kinds"] == "knee")
    any_contact = f["grounded"].any(1)
    grounded = f["grounded"][:, feet].any(1)
    foot_z = f["sites"][:, feet, 2]
    height = foot_z.min(1)
    low = (hip[:, 2] - height) < 0.35
    near_hand = np.zeros(len(ok), bool)
    if nonfoot.any():
        near_hand = (f["sites"][:, nonfoot, 2].min(1) - height) < 0.10
    # Local alternative only. This does not assert ground contact or a force.
    possible = ((np.abs(foot_z - f["plane"][:, None]) < 0.03) & (f["speed"][:, feet] < 0.27)).any(1)
    return {
        "all": ok,
        "fast_horizontal": ok & (speed > 3.0),
        "braking": ok & brake,
        "fast_leg": ok & angle,
        "rising_from_low": ok & rise,
        "elevated_feet": ok & ((height - f["plane"]) > 0.10),
        "low_hip": ok & low,
        "near_nonfoot": ok & near_hand,
        "nonfoot_supported": ok & f["grounded"][:, nonfoot].any(1),
        "low_no_foot": ok & low & ~grounded,
        "low_no_contact": ok & low & ~any_contact,
        "no_contact_not_flight": ok & ~any_contact & ~f["flight"],
        "contact_gap": ok & f["contact_gap"],
        "slow_foot_not_admitted": ok & ~any_contact & possible,
        "force_conflict": ok & f["conflict"],
        "force_conflict_no_contact": ok & f["conflict"] & ~any_contact,
        "force_conflict_with_contact": ok & f["conflict"] & any_contact,
        "conflict_slow_foot": ok & f["conflict"] & ~any_contact & possible,
        "conflict_short_gap": ok & f["conflict"] & f["contact_gap"],
        "plane_unknown": ok & (f["terrain"] == 0),
        "unknown_while_feet_support": ok & (f["terrain"] == 0) & grounded,
        "v4_seat": ok & f["v4_seat_core"],
        "v4_step": ok & f["v4_step_core"],
        "v4_jump": ok & f["v4_jump_core"],
        "tracked_interaction": ok & (f["interaction_bits"] != 0),
        "unobserved_reach": ok & ~f["interaction_observed"] & f["paired_reach"],
    }


def slip_policy(f, events):
    """Describe alternative explanations. The opposite foot is a B hypothesis only."""
    slips = []
    remaining = []
    present = np.zeros(len(f["frame"]), bool)
    fixed = np.zeros_like(present)
    for e in events:
        if e.get("module") != "slip":
            remaining.append(e)
            continue
        a, b = np.searchsorted(f["frame"], [e["start"], e["end"]])
        if a == b:
            raise ValueError("empty slip interval")
        opposite = {"LeftFoot": "Right", "RightFoot": "Left"}[e["part"]]
        ids = (f["sides"] == opposite) & (f["kinds"] == "foot")
        support = f["grounded"][a:b, ids].any(1)
        present[a:b] = True
        fixed[a:b] |= support
        rate = float(support.mean())
        alternative = rate >= 0.80
        if not alternative:
            remaining.append(e)
        slips.append(
            dict(
                start=e["start"],
                end=e["end"],
                score=e["score"],
                part=e["part"],
                opposite_low_fraction=rate,
                opposite_most_of_event=alternative,
            )
        )
    return slips, remaining, present, fixed


def _case(job):
    meta, run, scan, joint, old, new = job
    uid = meta["id"]
    if meta["split"] not in ("development", "calibration"):
        raise ValueError("blind records forbidden")
    f = load_arrays(scan / "cache" / (uid + ".b.npz"))
    merged = load_arrays(joint / "cache" / (uid + ".b.npz"))
    q = load_arrays(run / "cache" / (uid + ".a.npz"))
    s = load_arrays(new / "takes" / uid / "selection.npz")
    if not all(
        np.array_equal(f["frame"], a["frame"]) and np.array_equal(f["time"], a["time"])
        for a in (q, s, merged)
    ):
        raise ValueError("unpaired clocks")
    if not np.array_equal(s["joint"], merged["valid"] & (merged["quality"] == 0) & flat_mask(merged)):
        raise ValueError("inconsistent held evaluation snapshot")
    dt = meta["dt"]
    w = Windows.from_seconds(dt)
    original = {r["method"]: r["events"] for r in rows(old / "takes" / uid / "original.jsonl")}
    slips, other, present, fixed = slip_policy(f, original["rawclean"])
    raw = {}
    for name, events in (
        ("raw", original["rawclean"]),
        ("sensitivity", other),
        ("no_slip", original["raw-no-slip"]),
    ):
        mask, cut = layers(f["frame"], events)
        centers = center_mask({**f, "cut_edges": cut}, (mask == 0) & f["valid"])
        if name == "raw" and not np.array_equal(centers, s["raw_centers"]):
            raise ValueError("unmatched raw centers")
        raw[name] = dict(review_s=float((mask == 1).sum() * dt), centers_s=float(centers.sum() * dt))
    data = flags(f, q)
    data.update(raw_slip=present, raw_slip_opposite=fixed)
    # All A1-conditional B probes use the same clock. Recompute low-posture
    # probes with the final joint scan as well if the A boundary changed.
    if not np.array_equal(f["span"], merged["span"]):
        own = flags(merged, q)
        for k in ("low_hip", "low_no_contact", "low_no_foot"):
            data["joint_" + k] = own[k]
    else:
        for k in ("low_hip", "low_no_contact", "low_no_foot"):
            data["joint_" + k] = data[k]
    out = []
    variants = ("raw", "quality", "legacy", "S", "G", "G+D", "G+V", "G+D+V", "HOI_v4", "fusion", "joint")
    for k, mask in data.items():
        n = int(mask.sum())
        intervals = list(ranges(mask, f["frame"], f["time"], dt, f["cut_edges"]))
        example = None
        if intervals:
            a, b = max(intervals, key=lambda ab: ab[1] - ab[0])
            example = interval(f["frame"], a, b)
        counts = {v: float((s[v + "_centers"] & mask).sum() * dt) for v in variants}
        out.append(
            dict(
                condition=k,
                reference_s=n * dt,
                intervals=len(intervals),
                longest=example,
                frames=n,
                native_center_s=dt * (s["native_centers"] & mask).sum(),
                raw_pass_s=dt * (s["raw_pass"] & mask).sum(),
                A1_pass_s=dt * (s["quality"] & mask).sum(),
                fusion_A_pass_s=dt * (s["fusion_quality"] & mask).sum(),
                raw_kept_s=dt * (s["raw_kept"] & mask).sum(),
                legacy_kept_s=dt * (s["legacy_kept"] & mask).sum(),
                joint_flat_s=dt * (s["joint"] & mask).sum(),
                G_flat_s=dt * (s["G"] & mask).sum(),
                G_D_flat_s=dt * (s["G+D"] & mask).sum(),
                joint_window_s=dt * exposure(s["joint_centers"], mask, w).sum(),
                G_window_s=dt * exposure(s["G_centers"], mask, w).sum(),
                G_D_window_s=dt * exposure(s["G+D_centers"], mask, w).sum(),
                center_s=counts,
            )
        )
    return dict(
        **{
            k: meta[k]
            for k in ("source", "split", "parent_take", "family", "id", "difficulty", "sha256")
        },
        rate=round(1 / dt),
        dt=dt,
        slips=slips,
        raw=raw,
        rows=out,
    )


def digest_rows(data):
    for g, records in strata(data):
        arms = records[0]["raw"].keys()
        events = [e for r in records for e in r["slips"]]
        yield dict(
            **g,
            condition="raw_policies",
            takes=len(records),
            slips=len(events),
            opposite_most_of_event=sum(e["opposite_most_of_event"] for e in events),
            policies={
                arm: {key: sum(r["raw"][arm][key] for r in records) for key in records[0]["raw"][arm]}
                for arm in arms
            },
        )
        for group in zip(*(r["rows"] for r in records), strict=True):
            condition = group[0]["condition"]
            if any(r["condition"] != condition for r in group):
                raise ValueError("unaligned conditions")
            totals = {
                key: sum(r[key] for r in group)
                for key in group[0]
                if key.endswith("_s") and key != "center_s"
            }
            yield dict(
                **g,
                condition=condition,
                takes=len(records),
                observed_takes=sum(bool(r["frames"]) for r in group),
                frames=sum(r["frames"] for r in group),
                intervals=sum(r["intervals"] for r in group),
                center_s={k: sum(r["center_s"][k] for r in group) for k in group[0]["center_s"]},
                **totals,
            )


def audit(run, tag, candidate, a_data, b_data, out, workers=1):
    start = perf_counter()
    scan = run / "scans" / tag
    joint = run / "scans" / candidate
    for d in (scan, joint):
        verify_snapshot(d)
    for d in (a_data, b_data):
        verify(d)
    receipt = read(b_data / "protocol.json")
    if (
        receipt["source_freeze"] != digest(run / "freeze.json")
        or receipt["scan"] != digest(scan / "checksums.json")
        or receipt["candidate"] != digest(joint / "checksums.json")
        or receipt["quality"] != digest(a_data / "checksums.json")
    ):
        raise ValueError("unpaired studies")
    inputs = [r for r in frozen(run) if r["split"] != "test"]
    results = {r["id"]: r["status"] for r in rows(b_data / "results.jsonl")}
    if set(results) != {m["id"] for m in inputs}:
        raise ValueError("incomplete denominator")
    out.mkdir(parents=True, exist_ok=False)
    tasks = [(m, run, scan, joint, a_data, b_data) for m in inputs if results[m["id"]] == "passed"]
    data = list(parallel(_case, tasks, workers))
    lines(out / "by_take.jsonl", data)
    lines(out / "strata.jsonl", digest_rows(data))
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            workers=workers,
            comparison=digest(b_data / "checksums.json"),
            source_freeze=receipt["source_freeze"],
            samples=Counter(results.values()),
            status="insufficient_labels",
            seconds=perf_counter() - start,
            authority="diagnostic",
            truth=False,
            definitions=dict(
                fast_horizontal="inferred horizontal COM speed > 3 m/s",
                braking="speed drop >= 1.25 m/s from >2 m/s over nominal .25s",
                fast_leg="any hip/knee/ankle local angular rate >8 rad/s",
                rising_from_low="root 15 cm higher than .25s ago, previously <.65m above inferred plane",
                elevated_feet="all feet over .10m above candidate plane",
                low_hip="hip <.35 m above lowest foot, including poses close to horizontal",
                near_nonfoot="palm or knee <.10m above low foot",
                slow_foot_not_admitted="no G contact despite a foot <.27 m/s and <3 cm from candidate plane",
                sensitivity="only for burden: set aside slide votes with >=80% opposite grounded on paired A1",
                joint_window_s="unique joint centers whose complete dependency intersects this indicator",
                masks="overlapping conditions, no inferred true positives or negatives and no action labels",
            ),
        ),
    )
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(len(data), len(inputs), round(perf_counter() - start, 2), "s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "tag", "candidate", "a_data", "b_data", "out"):
        cli.add_argument(arg, type=str if arg in ("tag", "candidate") else Path)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    audit(**vars(cli.parse_args()))
