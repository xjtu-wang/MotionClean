"""Independent LAFAN1 trajectory probes and paired force/contact sensitivity.

Recompute both published masks from BVH before comparing. Save only scalar
tests and decision vectors, never the trajectories or augmented contact data.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .build_views import flat_mask
from .core import digest, lines, read, rows, write
from .dynamics import G
from .geometry import contact_events, infer_terrain, velocity
from .inventory import environment, frozen, load_arrays, load_source, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_scan import verify
from .scene_scan import SceneConfig, _plane, classify, replay_dynamics, scene_features
from .terrain_audit import crate_witness, witnesses
from .training import Windows, center_mask


def force_distance(acceleration, contact, mu=0.6):
    """Independent array calculation for force-only, common upward normal, no load cap."""
    if not np.isfinite(mu) or mu < 0:
        raise ValueError("friction")
    req = np.asarray(acceleration) / G + np.array([0, 0, 1.0])
    n = req[:, 2]
    t = np.linalg.norm(req[:, :2], axis=1)
    free = np.hypot(n, t)
    return np.where(
        ~np.asarray(contact, bool) | (n + mu * t <= 0),
        free,
        np.maximum(t - mu * n, 0.0) / np.hypot(1, mu),
    )


def heel_support(m, f, cfg):
    """Rigid virtual heel sensitivity. Fit exclusively within each source span."""
    result = {}
    n = len(m.frames)
    models = list(product((0.02, 0.04, 0.06), (-0.02, 0.0, 0.02)))
    visible = np.zeros((n, 2), bool)
    on = np.zeros((len(models), n, 2), bool)
    tight = np.zeros((n, 2), bool)
    if not np.any(f["span"] >= 0):
        return dict(
            heel=np.zeros(n, bool),
            heel_any=np.zeros(n, bool),
            heel_all=np.zeros(n, bool),
            heel_tight=np.zeros(n, bool),
            heel_calibrated=np.zeros(n, bool),
        )
    for leg, side in enumerate(("Left", "Right")):
        k = m.names.index(side + "Foot")
        toe = m.names.index(side + "ToeBase")
        if not np.allclose(m.xyz[:, toe], m.xyz[:, m.names.index(side + "ToeBase_tip")], equal_nan=True):
            raise ValueError("this ablation assumes one toe endpoint")
        for a, b in m.pieces(f["span"] >= 0, f["cut_edges"]):
            if b - a < 10:
                continue
            sl = slice(a, b)
            r = m.world[sl, k]
            p = m.xyz[sl, k]
            tip = m.xyz[sl, toe]
            height = p[:, 2] - tip[:, 2]
            floor = f["plane"][sl]
            v = velocity(m.xyz[sl][:, [k, toe]], m.time[sl])
            slow = np.linalg.norm(v, axis=2).max(1) < 0.12
            ok = slow & (np.abs(tip[:, 2] - floor) < 0.025) & (height > 0.045) & (height < 0.105)
            if ok.sum() < 10:
                continue
            # World up expressed in the ankle frame, and a horizontal forward direction.
            up = np.median(r[ok, 2, :], axis=0)
            norm = np.linalg.norm(up)
            if norm < 1e-6:
                continue
            up /= norm
            front = np.median(np.einsum("ni,nij->nj", tip[ok] - p[ok], r[ok]), axis=0)
            front -= up * (up @ front)
            if np.linalg.norm(front) < 1e-6:
                continue
            front /= np.linalg.norm(front)
            h = float(np.median(height[ok]))
            offsets = np.array([-(h + delta) * up - back * front for back, delta in models])
            pts = p[:, None, :] + np.einsum("tij,kj->tki", r, offsets)
            k_count = len(models)
            _, active, _ = contact_events(
                pts,
                [side + "Heel"] * k_count,
                ["foot"] * k_count,
                [side] * k_count,
                m.time[sl],
                m.frames[sl],
                cfg.speed_limit,
                cfg.min_contact_s,
            )
            gap = np.abs(pts[:, :, 2] - floor[:, None])
            on[:, sl, leg] = (active & (gap <= cfg.tolerance)).T
            tight[sl, leg] = active[:, 4] & (gap[:, 4] <= 0.02)
            visible[sl, leg] = True
    hits = on.any(2)
    result.update(
        heel=hits[4],
        heel_any=hits.any(0),
        heel_all=hits.all(0),
        heel_tight=tight.any(1),
        heel_calibrated=visible.any(1),
    )
    return result


def _rescan(m, stored, cfg):
    f, details = scene_features(m, stored["quality"], cfg, stored["cut_edges"])
    f.update(replay_dynamics(f, cfg))
    f.update(classify(f, cfg, "fusion"))
    for k in (
        "quality",
        "cut_edges",
        "plane",
        "terrain",
        "dynamic",
        "conflict",
        "policy_review",
        "d_status",
    ):
        np.testing.assert_array_equal(f[k], stored[k], err_msg="source replay diverged " + k)
    np.testing.assert_array_equal(stored["fusion"], stored["a_pass"] & flat_mask(f))
    return f, details["contacts"]


def prefix_checks(m, old, new, base, events, orig_cfg, cfg):
    """A fixed. Measure the effect on the same first 1,500 source frames."""
    out = []
    p = 1500
    for stop in (1650, 2400, 3300, 4785):
        part = m.select(slice(0, stop))
        for c, s in ((orig_cfg, old), (cfg, new)):
            f, _ = scene_features(part, s["quality"][:stop], c, s["cut_edges"][:stop])
            f.update(replay_dynamics(f, c))
            f.update(classify(f, c, "fusion"))
            y = flat_mask(f)[:p] & s["a_pass"][:p]
            x = s["fusion"][:p]
            out.append(
                dict(
                    take=m.take,
                    kind="truncate",
                    mode=c.terrain_mode,
                    action=str(stop),
                    original=int(x.sum()),
                    after=int(y.sum()),
                    changed=int((x != y).sum()),
                    excluded_events=0,
                )
            )
    # Intervention on the previous height fit only. Retain the original
    # conflict, interaction, policy and source masks. Not a new detector.
    z = np.zeros(len(m.frames), bool)
    z[1792:1796] = True
    z[2078:2087] = True
    low = new["low_pelvis"] | new["low_knee"]
    for label, omit in (
        ("none", np.zeros_like(z)),
        ("pelvis", new["low_pelvis"]),
        ("knee", new["low_knee"]),
        ("low", low),
        ("toe_pair", z),
        ("both", z | low),
        ("later", m.frames >= p),
    ):
        override = {k: base[k].copy() for k in ("plane", "terrain", "edge")}
        skipped = 0
        for a, b in m.pieces(base["span"] >= 0, base["cut_edges"]):
            if a >= p:
                break
            ev = []
            for e in events:
                if e["span"] != base["span"][a] or e["part"] != "foot":
                    continue
                i, j = e["start"], e["end"]
                chosen = (
                    (i >= p and np.mean(omit[i:j]) >= 0.5)
                    or (label in ("both", "toe_pair") and z[i:j].any())
                    or (label == "later" and j > p)
                )
                if chosen:
                    skipped += 1
                else:
                    ev.append(e.copy())
            fit = infer_terrain(ev, orig_cfg.tolerance)
            sl = slice(a, b)
            plane, terrain, edge = _plane(
                base["sites"][sl], base["active"][sl], base["kinds"] == "foot", fit, m.time[sl], orig_cfg
            )
            terrain[base["unconfirmed_lift"][sl]] = 0
            override["plane"][sl] = plane
            override["terrain"][sl] = terrain
            override["edge"][sl] = edge
        t = {**base, **override}
        t.update(classify(t, orig_cfg, "fusion"))
        keep = flat_mask(t)[:p] & old["a_pass"][:p]
        original = old["fusion"][:p]
        if label == "none":
            np.testing.assert_array_equal(keep, original)
        out.append(
            dict(
                take=m.take,
                kind="votes_only",
                mode="global",
                action=label,
                original=int(original.sum()),
                after=int(keep.sum()),
                changed=int((keep != original).sum()),
                excluded_events=skipped,
            )
        )
    return out


def _pilot_planes(m, f, cfg):
    """One fixed counterfactual derived from a level approach. Never use in cleaning."""
    if m.take not in ("walk3_subject1", "walk3_subject3", "walk3_subject4"):
        return {}
    mask = f["active"][:1500]
    feet = f["kinds"] == "foot"
    contact = mask[:, feet]
    z = float(np.median(f["sites"][:1500, feet, 2][contact]))
    if not np.isfinite(z):
        raise ValueError("no stable approach")
    static = np.full(len(m.frames), z)
    check = replay_dynamics({**f, "plane": static}, cfg, True)
    return {
        "approach_z": np.array(z),
        "approach_dynamic": check["dynamic"],
        **{
            "approach_" + k: check["grounded"][:, f["kinds"] == k].any(1)
            for k in ("foot", "palm", "knee")
        },
    }


def _measure(job):
    src, dest, take, row, original, candidate, orig_cfg, cfg = job
    m, _ = load(src, row["member"])
    if row["sha256"] != m.sha256:
        raise ValueError("unpaired source")
    old = load_arrays(original / "masks" / (take + ".npz"))
    new = load_arrays(candidate / "masks" / (take + ".npz"))
    for k in ("valid", "quality", "cut_edges", "raw_pass", "raw_kept", "legacy_kept", "a_pass"):
        np.testing.assert_array_equal(new[k], old[k])
    baseline, events = _rescan(m, old, orig_cfg)
    results = _pilot_planes(m, baseline, orig_cfg)
    if results:
        results["global_dense"] = replay_dynamics(baseline, orig_cfg, True)["dynamic"]
    f, _ = _rescan(m, new, cfg)
    if take.startswith("walk3_"):
        lines(dest / (take + ".jsonl"), prefix_checks(m, old, new, baseline, events, orig_cfg, cfg))
    dense = replay_dynamics(f, cfg, True)
    whole = {**f, **dense}
    whole.update(classify(whole, cfg, "fusion"))
    eligible = f["derivative_ok"] & np.isfinite(f["plane"]) & (f["span"] >= 0)
    if not np.array_equal(np.isfinite(dense["dynamic"]), eligible):
        raise ValueError("incomplete dense solver coverage")
    on = f["grounded"].any(1)
    force = force_distance(f["acc"], on, cfg.friction)
    np.testing.assert_allclose(force[eligible], dense["dynamic"][eligible], atol=1e-11, rtol=1e-10)
    solved = np.isfinite(f["dynamic"])
    np.testing.assert_allclose(force[solved], f["dynamic"][solved], atol=1e-11, rtol=1e-10)
    a = new["a_pass"]
    results.update(
        dense=dense["dynamic"],
        dense_keep=a & flat_mask(whole),
        d_contact=on,
        foot_contact=f["grounded"][:, f["kinds"] == "foot"].any(1),
        demand=np.linalg.norm(f["acc"] / G + [0, 0, 1], axis=1),
    )
    for mu in (0.35, 0.90):
        z = force_distance(f["acc"], on, mu)
        alt = {**whole, "dynamic": np.where(eligible, z, np.nan), "mu": np.array(mu)}
        alt.update(classify(alt, replace(cfg, friction=mu), "fusion"))
        results["mu" + str(round(mu * 100))] = a & flat_mask(alt)
    results.update(heel_support(m, f, cfg))
    possible = eligible & (force_distance(f["acc"], np.ones_like(on), cfg.friction) <= cfg.dynamic_limit)
    results["force_feasible_with_contact"] = possible
    if row["family"] == "obstacles":
        results.update(witnesses(m))
    with (dest / "masks" / (m.take + ".npz")).open("xb") as fp:
        np.savez_compressed(fp, **results)
    return dict(
        take=take,
        sha256=m.sha256,
        frames=len(m.frames),
        eligible=int(eligible.sum()),
        verified=bool(np.array_equal(new["fusion"], a & flat_mask(f))),
    )


def _hold(job):
    root, meta, path, signature, cfg = job
    if meta["split"] not in ("development", "calibration") or digest(path) != signature:
        raise ValueError("invalid HOLD cohort or changed input")
    m = load_source(root, meta)
    ref = crate_witness(m)
    base = load_arrays(path)
    if not np.array_equal(base["frame"], m.frames) or not np.array_equal(base["valid"], m.valid):
        raise ValueError("HOLD time axis")
    f, _ = scene_features(m, base["quality"], cfg, base["cut_edges"])
    f.update(replay_dynamics(f, cfg))
    f.update(classify(f, cfg, "fusion"))
    valid = m.valid & (base["quality"] == 0)
    previous = valid & flat_mask(base)
    proposed = valid & flat_mask(f)
    centers = center_mask(f, proposed, constant_plane=True)
    w = Windows.from_seconds(m.dt)
    h = w.history + w.derivative
    t = w.future + w.derivative
    ci = np.flatnonzero(centers)
    stats = []
    for key, mask in ref.items():
        prefix = np.r_[0, mask.cumsum()]
        touches = prefix[ci + t + 1] > prefix[ci - h]
        stats.append(
            dict(
                split=meta["split"],
                kind=key,
                frames=int(mask.sum()),
                with_reference=int(mask.any()),
                original=int((previous & mask).sum()),
                candidate=int((proposed & mask).sum()),
                gained=int((proposed & ~previous & mask).sum()),
                strict_centers=int((centers & mask).sum()),
                strict_touch=int(touches.sum()),
            )
        )
    return stats


def hold_checks(run, root, cfg, workers):
    cohort = [
        e
        for e in frozen(run)
        if e["source"] == "hold"
        and e["split"] in ("development", "calibration")
        and re.fullmatch(r"I[0-9]+", e["take"])
    ]
    if len(cohort) != 14:
        raise ValueError("HOLD frozen development + calibration requires 14 I-series takes")
    folder = run / "scans" / "fusion"
    checks = read(folder / "checksums.json")
    jobs = []
    for m in cohort:
        name = "cache/" + m["id"] + ".b.npz"
        jobs.append((root, m, folder / name, checks[name], cfg))
    groups = {}
    for points in parallel(_hold, jobs, workers):
        for d in points:
            group = (d["split"], d["kind"])
            row = groups.setdefault(group, dict(split=group[0], kind=group[1], takes=0))
            row["takes"] += 1
            for k, v in d.items():
                if k not in ("split", "kind"):
                    row[k] = row.get(k, 0) + v
    return [groups[k] for k in sorted(groups)]


def paired_inputs(original, candidate):
    lookup = []
    configs = []
    for folder, mode in [(original, "global"), (candidate, "local")]:
        verify(folder)
        params = read(folder / "params.json")
        cfg = SceneConfig.from_snapshot(params["scene"])
        if params.get("archive_sha256") != ARCHIVE_SHA256 or cfg.terrain_mode != mode:
            raise ValueError("archive or terrain mode mismatch")
        configs.append(cfg)
        records = list(rows(folder / "takes.jsonl"))
        data = {r["take"]: r for r in records}
        if len(data) != 77 or len(records) != 77 or sum(r["frames"] for r in records) != 496672:
            raise ValueError("incomplete LAFAN denominator")
        if not all(r["dt"] == 0.033333 for r in records):
            raise ValueError("unexpected clock")
        names = read(folder / "checksums.json")
        if any(f"masks/{take}.npz" not in names for take in data):
            raise ValueError("unsigned mask")
        lookup.append(data)
    if replace(configs[0], terrain_mode="local") != configs[1]:
        raise ValueError("unpaired settings")
    if lookup[0].keys() != lookup[1].keys() or any(
        lookup[0][k][field] != v[field]
        for k, v in lookup[1].items()
        for field in ("sha256", "member", "actor", "family", "frames", "dt")
    ):
        raise ValueError("unpaired source metadata")
    return lookup[1], *configs


def probe(src, dest, original, candidate, workers=1, hold_run=None, hold_root=None):
    begin = perf_counter()
    if not 1 <= workers <= 4 or (hold_run is None) != (hold_root is None):
        raise ValueError("use 1–4 workers and both HOLD arguments if requested")
    listing = members(src)
    data, orig_cfg, cfg = paired_inputs(original, candidate)
    if {k: v["member"] for k, v in data.items()} != listing:
        raise ValueError("unexpected LAFAN members")
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "masks").mkdir()
    write(
        dest / "params.json",
        dict(
            archive_sha256=ARCHIVE_SHA256,
            scene=asdict(cfg),
            environment=environment(),
            workers=workers,
            original=digest(original / "checksums.json"),
            candidate=digest(candidate / "checksums.json"),
            hold_freeze=digest(hold_run / "freeze.json") if hold_run else None,
        ),
    )
    jobs = [(src, dest, k, data[k], original, candidate, orig_cfg, cfg) for k in sorted(listing)]
    measured = []
    for i, record in enumerate(parallel(_measure, jobs, workers), 1):
        measured.append(record)
        print(i, len(jobs), record["take"], record["eligible"], flush=True)
    lines(dest / "takes.jsonl", measured)
    if hold_run is not None:
        write(dest / "hold.json", hold_checks(hold_run, hold_root, cfg, workers))
    summary = dict(
        takes=len(measured),
        verified=sum(r["verified"] for r in measured),
        frames=sum(r["frames"] for r in measured),
        eligible=sum(r["eligible"] for r in measured),
        wall_s=perf_counter() - begin,
    )
    write(dest / "summary.json", summary)
    write(
        dest / "checksums.json",
        {str(p.relative_to(dest)): digest(p) for p in sorted(dest.rglob("*")) if p.is_file()},
    )
    verify(dest)
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    for key in ("original", "candidate", "hold-run", "hold-root"):
        p.add_argument("--" + key, type=Path, required=key in ("original", "candidate"))
    p.add_argument("--workers", type=int, default=1)
    probe(**vars(p.parse_args()))
