"""Short impulses and artificial vertical displacements on the frozen walk cohort.

A diagnostic window is a physics test interval, never a sampling requirement.
These results cannot edit A, clip labels or release registries.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, read, rows, write
from .dynamics import G, centroidal
from .flat_wrench import certify, cop_distance
from .foot_controls import heel_rock
from .ingest import forward
from .inventory import environment, load_arrays, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_probes import _rescan
from .lafan_report import grouped, table
from .lafan_scan import verify
from .lafan_wrench import unpack
from .rawclean import layers, raw_scan
from .scene_scan import SceneConfig, _spans, classify, scene_scan
from .segment_model import prior_inputs, segment_geometry
from .virtual_foot import augment, heels, support_points
from .wrench_ablation import BASE, contacts, run_arms


def momentum(m, f):
    """Reference model only. Do not differentiate a cut, invalidity or level discontinuity."""
    n = len(m.frames)
    rate = np.full((n, 3), np.nan)
    for a, b in _spans(f):
        if b - a < 11:
            continue
        sl = slice(a, b)
        geo = segment_geometry(m, sl)
        pts, mass, tensor = prior_inputs(geo, "reference")
        d = centroidal(m.time[sl], pts, geo.rotations, mass, tensor)
        np.testing.assert_allclose(d["velocity"], f["velocity"][sl], atol=5e-10, rtol=1e-9)
        g = d["guard"]
        rate[a + g : b - g] = d["L"][g:-g]
    return rate


def integral(c, v, angular, t, center):
    """Net contact impulse J and moment impulse K about a FIXED ground origin.

    Positions (n, samples, XYZ); velocities in m/s; L/M in m²/s; returns J/M and K/M.
    No fake zero for missing angular information.
    """
    if (
        np.shape(angular) != c.shape
        or c.shape != v.shape
        or c.shape != (*t.shape, 3)
        or center.shape != (len(c), 3)
        or t.shape[1] < 2
        or not np.all(np.diff(t, axis=1) > 0)
        or not all(np.isfinite(x).all() for x in (v, c, angular, center, t))
    ):
        raise ValueError("incomplete impulse interval")
    gravity = np.array([0.0, 0.0, -G])
    dt = t[:, -1] - t[:, 0]
    r = c - center[:, None]
    J = v[:, -1] - v[:, 0] - gravity * dt[:, None]
    L = angular + np.cross(r, v)
    int_r = (0.5 * (r[:, :-1] + r[:, 1:]) * np.diff(t, axis=1)[:, :, None]).sum(1)
    K = L[:, -1] - L[:, 0] - np.cross(int_r, gravity)
    return J, K, dt


def episode_geometry(m, f, cfg):
    h = heels(m, f, cfg)
    g = augment(f, h)
    p, on = support_points(g, contacts(g, cfg))
    original = on.copy()
    original[:, -2:] = False
    alt = p.copy()
    alt[:, -2:, 0] += 0.40
    return (("toe", p, original), ("heel", p, on), ("shifted_heel", alt, on))


def impulse_rows(m, f, cfg, target, halfwidths=(1, 2, 3, 5), *, shifts=None):
    entries = []
    L = momentum(m, f)
    sites = episode_geometry(m, f, cfg)
    for k in halfwidths:
        ids = np.flatnonzero(target)
        ids = ids[(ids >= k) & (ids + k < len(m.frames))]
        offsets = ids[:, None] + np.arange(-k, k + 1)[None]
        span = f["span"][offsets]
        plane = f["plane"][offsets]
        good = (
            (span == span[:, :1]).all(1)
            & (span[:, 0] >= 0)
            & np.isfinite(L[offsets]).all((1, 2))
            & np.isfinite(plane).all(1)
            & (np.ptp(plane, axis=1) < 1e-9)
            & f["derivative_ok"][offsets].all(1)
        )
        j, at = ids[good], offsets[good]
        origin = f["com"][j].copy()
        origin[:, 2] = f["plane"][j]
        J, K, dt = integral(f["com"][at], f["velocity"][at], L[at], m.time[at], origin)
        loaded = J[:, 2] > 0.1 * G * dt
        friction = np.linalg.norm(J[:, :2], axis=1) <= cfg.friction * J[:, 2]
        cop = np.full((len(j), 2), np.nan)
        cop[loaded] = origin[loaded, :2] + K[loaded][:, [1, 0]] * [-1.0, 1.0] / J[loaded, 2:3]
        for name, points, on in sites:
            xyz = points[at].reshape(len(j), (k * 2 + 1) * points.shape[1], 3)
            active = on[at].reshape(len(j), (k * 2 + 1) * points.shape[1])
            # The union of available positions is used only for this aggregate
            # feasibility test. It cannot place a force at an unavailable site.
            outside = cop_distance(cop, xyz, active)
            qualified = loaded & friction & np.isfinite(outside)
            if shifts is not None and name == "heel":
                # Freeze availability and the force demand. Moving the rear
                # point alone can accidentally enlarge the support polygon.
                before = qualified & (outside <= 0.02)
                for deg, which in product(range(0, 360, 45), ("heel", "all")):
                    theta = np.deg2rad(deg)
                    displacement = 0.40 * np.array([np.cos(theta), np.sin(theta)])
                    shifted = points[at].copy()
                    start = -2 if which == "heel" else 0
                    shifted[:, :, start:, :2] += displacement
                    score = cop_distance(cop, shifted.reshape(xyz.shape), active)
                    after = qualified & (score <= 0.02)
                    shifts.append(
                        dict(
                            half_frames=k,
                            deg=deg,
                            shifted=which,
                            target=int(target.sum()),
                            covered=len(j),
                            before=int(before.sum()),
                            after=int(after.sum()),
                            shared=int((before & after).sum()),
                            lost=int((before & ~after).sum()),
                            gained=int((~before & after).sum()),
                        )
                    )
            # Re-express K about origin, with origin on the support plane. This
            # chooses one fixed moment reference for every model.
            force = J / dt[:, None] - [0, 0, G]
            moment = K / dt[:, None]
            bound = certify(origin, force, moment, xyz, active, f["span_height"][j], mu=cfg.friction)
            feet = []
            for side in ("Left", "Right"):
                is_side = np.r_[
                    (f["kinds"] == "foot") & (f["sides"] == side), side == "Left", side == "Right"
                ]
                feet.append(on[at][:, :, is_side].any((1, 2)))
            entries.append(
                dict(
                    half_frames=k,
                    contact=name,
                    target=int(target.sum()),
                    covered=len(j),
                    loaded=int(loaded.sum()),
                    friction=int((loaded & friction).sum()),
                    both_feet=int((feet[0] & feet[1]).sum()),
                    sites=int(active.any(1).sum()),
                    pressure=int(qualified.sum()),
                    within20=int((qualified & (outside <= 0.02)).sum()),
                    within50=int((qualified & (outside <= 0.05)).sum()),
                    wrench=int(bound.compatible.sum()),
                    unknown=int(bound.unknown.sum()),
                    joint20=int((bound.compatible & qualified & (outside <= 0.02)).sum()),
                )
            )
    return entries


def shift(m, amount):
    """Recompute FK from root translation on the original Y-up, centimetre clock."""
    if m.up != "Y" or m.nodes[m.root].channels[:3] != ("Xposition", "Yposition", "Zposition"):
        raise ValueError("requires LAFAN root convention")
    raw = m.raw.copy()
    raw[:, 1] += amount / m.scale
    xyz, local, world, valid = forward(m.nodes, raw, m.scale, m.up)
    np.testing.assert_allclose(xyz, m.xyz + amount[:, None, None] * [0.0, 0.0, 1.0], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(local, m.local)
    np.testing.assert_array_equal(world, m.world)
    return replace(m, xyz=xyz, local=local, world=world, raw=raw, valid=valid)


def choose(target, f):
    """Fixed 20%, 50%, 80% ranks, at most three far-apart probes in one source."""
    ids = np.flatnonzero(target)
    if not len(ids):
        return []
    selected = []
    for q in (0.5, 0.2, 0.8):
        i = int(ids[round((len(ids) - 1) * q)])
        if i < 90 or i + 90 >= len(target) or any(abs(i - j) <= 180 for j in selected):
            continue
        if len(set(f["span"][i - 5 : i + 6])) != 1:
            continue
        selected.append(i)
    return sorted(selected)


def clearance(m, f, cfg):
    h = heels(m, f, cfg)
    feet = f["sites"][:, f["kinds"] == "foot", 2]
    return np.min(np.column_stack((h.offset, feet - f["plane"][:, None])), axis=1)


def rerun(m, cfg):
    ae, _ = raw_scan(m, "fusion")
    q, cuts = layers(m.frames, ae["events"])
    f, _ = scene_scan(m, q, cfg, cut_edges=cuts)
    f.update(classify(f, cfg, "fusion"))
    return f


def intervene(m, f, cfg, selected):
    """Full-length paired source replay, with nonoverlapping injections and fresh contact fits."""
    out = []
    offset = clearance(m, f, cfg)
    s = np.array(selected, int)
    if not len(s):
        return []
    good = np.isfinite(offset[s])
    for mm in (-1, 3, 12, 24, 55):
        delta = np.zeros(len(m.frames))
        if mm >= 0:
            for i in s[good]:
                rel = np.arange(-5, 6)
                delta[i + rel] = (mm / 1000.0 - offset[i]) * (1 + np.cos(rel * np.pi / 5)) * 0.5
        other = m if mm == -1 else shift(m, delta)
        post = f if mm == -1 else rerun(other, cfg)
        trial = run_arms(other, post, cfg, priors=("reference",), sweep=False)
        minimum = clearance(other, post, cfg)
        for i in s:
            z = minimum[i]
            demand = np.linalg.norm(post["acc"][i] / G + [0, 0, 1.0])
            eligible = bool(
                np.isfinite(z) & np.isfinite(demand) & np.isfinite(offset[i]) & post["derivative_ok"][i]
            )

            def val(v):
                return round(v, 7) if np.isfinite(v) else ""

            for cadence in ("source", "dense"):
                d = dict(
                    take=m.take,
                    frame=int(m.frames[i]),
                    target_mm=mm,
                    cadence=cadence,
                    eligible=int(eligible),
                    original_gap_mm=val(1000 * offset[i]),
                    delta_mm=val(1000 * delta[i]),
                    recomputed_gap_mm=val(z * 1000),
                    needed_mg=val(demand),
                    challenge=int(eligible and mm > 0 and z > 0 and demand > 0.50),
                    quality_pass=int(post["quality"][i] == 0),
                    plane=int(post["terrain"][i] == 1),
                    cut_changed=int(not np.array_equal(post["cut_edges"], f["cut_edges"])),
                )
                for method, check in product(
                    ("toe", "heel", "screened"), ("force", "wrench", "wrench_cop20")
                ):
                    d[method + "_" + check] = int(trial.masks["reference", method, cadence, check][i])
                out.append(d)
    return out


def _one(job):
    archive, candidate, experiment, meta = job
    m, _ = load(archive, meta["member"])
    if m.sha256 != meta["sha256"]:
        raise ValueError("stale motion")
    path = "masks/" + m.take + ".npz"
    d = load_arrays(candidate / path)
    t = unpack(experiment / path)
    cfg = SceneConfig()
    f, _ = _rescan(m, d, cfg)
    y = t.masks[BASE]
    np.testing.assert_array_equal(y, d["fusion"])
    target = (
        ~y
        & t.masks["reference", "heel", "fixed", "force"]
        & t.signals["gap"]
        & t.signals["no_contact"]
        & t.signals["heel_on"].any(1)
    )
    details = impulse_rows(m, f, cfg, target)
    selected = choose(target, f) if meta["family"] == "walk" else []
    return dict(
        take=m.take, family=meta["family"], impulses=details, stress=intervene(m, f, cfg, selected)
    )


def synthetic():
    cfg = SceneConfig()
    for gap, tilt in product((0.0, 0.003, 0.012, 0.024), (False, True)):
        m, _, _ = heel_rock(30, gap=gap, tilted=tilt)
        f, _ = scene_scan(m, np.zeros(len(m.frames)), cfg)
        target = (m.frames >= 89) & (m.frames < 92)
        for r in impulse_rows(m, f, cfg, target):
            yield dict(gap_mm=round(1000 * gap), tilt=int(tilt), **r)


def side_counts(values):
    by = {(v["take"], v["frame"], v["cadence"]): v for v in values if v["target_mm"] == -1}
    methods = [k for k in values[0] if k.startswith(("toe_", "heel_", "screened_"))]
    for mm, cadence in product((-1, 3, 12, 24, 55), ("source", "dense")):
        current = [v for v in values if v["target_mm"] == mm and v["cadence"] == cadence]
        valid = [v for v in current if v["eligible"]]
        tested = [v for v in valid if mm == -1 or v["challenge"]]
        for key in methods:
            n = sum(x[key] for x in tested)
            yield dict(
                target_mm=mm,
                cadence=cadence,
                method=key,
                drawn=len(current),
                valid=len(valid),
                tested=len(tested),
                quality=sum(r["quality_pass"] for r in tested),
                before=sum(by[v["take"], v["frame"], cadence][key] for v in tested),
                after=n,
                added_vs_toe=sum(v[key] and not v["toe_force"] for v in tested),
                lost_vs_toe=sum(v["toe_force"] and not v[key] for v in tested),
            )


def study(archive, candidate, experiment, dest, workers=1):
    start = perf_counter()
    if not 1 <= workers <= 4:
        raise ValueError("1–4 workers")
    verify(candidate)
    verify(experiment)
    listing = members(archive)
    params = read(experiment / "params.json")
    if (
        params["candidate"] != digest(candidate / "checksums.json")
        or params["archive_sha256"] != ARCHIVE_SHA256
    ):
        raise ValueError("unpaired experiment")
    data = list(rows(candidate / "takes.jsonl"))
    if {r["take"]: r["member"] for r in data} != listing or len(data) != 77:
        raise ValueError("cohort changed")
    dest.mkdir(parents=True, exist_ok=False)
    jobs = [(archive, candidate, experiment, m) for m in data]
    details = []
    cases = []
    for i, r in enumerate(parallel(_one, jobs, workers), 1):
        for row in r["impulses"]:
            for category in (r["family"], "all"):
                details.append(dict(scope=category, **row))
        cases.extend(r["stress"])
        if i % 10 == 0 or r["stress"]:
            print(i, r["take"], len(r["stress"]), flush=True)
    table(dest, "impulse", grouped(details, ("scope", "half_frames", "contact")))
    table(dest, "impulse_stress", synthetic())
    table(dest, "clearance", cases)
    table(dest, "stress", side_counts(cases))
    obj = dict(
        environment=environment(),
        source=digest(experiment / "checksums.json"),
        rows=len(cases),
        sources=len(data),
        windows=[1, 2, 3, 5],
        updates_mm=[3, 12, 24, 55],
        workers=workers,
        takes=len(set(r["take"] for r in cases)),
        wall_s=perf_counter() - start,
    )
    write(dest / "receipt.json", obj)
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir()) if p.is_file()})
    print(len(data), len(cases), obj["wall_s"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "candidate", "experiment", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    study(**vars(parser.parse_args()))
