"""Paired A sensitivity: replay B from each quality mask without using target coordinates in scoring."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from motionclean.build_views import flat_mask
from motionclean.document_cross import change, local, pack
from motionclean.ingest import forward
from motionclean.kinematics import cosine, landmark_ids, norm
from motionclean.lafan import load, members
from motionclean.quality_scan import quality_scan, rotation_increment
from motionclean.rawclean import fuse_events, inspect_raw, layers
from motionclean.run_intervention import rooted
from motionclean.run_quality import new_jitter
from scripts.document_stress import intervene, sites_for
from scripts.run_tolerance_damage import source
from scripts.run_tolerance_tracker import SOURCE, offsets, select_windows

TRIALS = ("clean", "jitter_3", "jitter_10", "foot1", "foot3")
ALIGNED = ("tap_3", "tap_30", "jitter_3", "jitter_10", "shelf_3", "shelf_30")
FRESH = ("clean", "jitter_3", "jitter_5", "jitter_10", "foot1", "foot3", "mixed")
FRESH_METHODS = ("base", "amp125", "amp150", "three", "angular125")
SETTINGS = {
    "base": (1.0, 0.4608),
    "amp125": (1.25, 0.4608),
    "amp150": (1.5, 0.4608),
    "three": (1.0, 1.0),
    "three125": (1.25, 1.0),
}


def foot(m, sites, amplitude):
    channels = [(i, c) for i, n in enumerate(m.nodes) for c in n.channels]
    token = landmark_ids(m)
    raw = m.raw.copy()
    for side, center in enumerate(sites):
        joint = token[5 + 4 * (side % 2)]
        raw[center - 4 : center + 5, channels.index((joint, "Yrotation"))] += amplitude * (
            -1.0
        ) ** np.arange(9)
    xyz, q, r, ok = forward(m.nodes, raw, m.scale, m.up)
    np.testing.assert_array_equal(ok, m.valid)
    return replace(m, raw=raw, xyz=xyz, local=q, world=r)


def new_sites(take, n, index):
    """Sample without the original interventions or the 48 aligned G1 perturbations."""
    used = sites_for(n, index)
    if take in SOURCE:
        used = np.r_[used, np.asarray(select_windows(n, "human", False)) + 60]
    options = np.arange(70, n - 70)
    options = options[(np.abs(options[:, None] - used) > 115).all(1)]
    rng = np.random.default_rng(6218471 + index)
    selected = []
    for k in rng.permutation(options):
        if all(abs(int(k) - s) > 140 for s in selected):
            selected.append(int(k))
        if len(selected) == 6:
            break
    if not selected:
        raise ValueError("no independent site")
    return np.sort(selected)


def challenge(m, sites, index, mode):
    if mode == "clean":
        return m
    if mode.startswith("foot"):
        return foot(m, sites, float(mode[4:]))
    signal = np.zeros((len(m.time), 3))
    for j, k in enumerate(sites):
        kind = "jitter_3" if mode == "mixed" else mode
        signal[k - 60 : k + 61, 2] = offsets(121, 30, kind, 941874 + index * 6 + j)
    x = rooted(m, 0, len(m.frames), signal)
    np.testing.assert_allclose(x.xyz, m.xyz + signal[:, None, :], rtol=0, atol=1e-12)
    return foot(x, sites, 1) if mode == "mixed" else x


def angular_reversals(m, q, edge):
    """Rescue original review tags near repeated joint-space changes of direction."""
    # Unlike positional speeds, changes of local orientation ignore moving origins.
    from scipy.ndimage import maximum_filter1d

    j = landmark_ids(m)
    out = np.zeros(len(q), bool)
    for a, b in m.pieces(q != 2, edge):
        if b - a < 5:
            continue
        delta = rotation_increment(m.local[a:b, j])
        accel = np.diff(delta, axis=0)
        direction = cosine(accel[:-1], accel[1:]) < -0.75
        large = np.minimum(norm(accel[:-1]), norm(accel[1:])) > np.deg2rad(2.0)
        x = direction & large
        out[a + 2 : b - 2] = np.any(x[:-1] & x[1:], axis=1)
        out[a:b] = maximum_filter1d(out[a:b].astype(np.int8), 5, mode="constant") > 0
    return out


def variants(m, *, fresh=False):
    raw = inspect_raw(m)
    decision = fuse_events(raw, quality_scan(raw["features"], "A1"))
    fixed = [e for e in decision if e["module"] != "jitter"]
    q, c = layers(m.frames, decision)
    # Jitter only marks 'review' in fusion. Invalid spans and cuts must not move.
    config = {**SETTINGS, "no_jitter": None}
    if fresh:
        config = {k: SETTINGS.get(k) for k in FRESH_METHODS}
    cache = {}
    data = {}
    for name, budget in config.items():
        tests = new_jitter(raw, q, c, *budget) if budget else []
        z, edge = layers(m.frames, fixed + tests)
        if name == "amp125":
            relaxed = z
        if name == "angular125":
            z = np.where(angular_reversals(m, q, c), q, relaxed).astype(q.dtype)
        if name == "base":
            np.testing.assert_array_equal(z, q)
        np.testing.assert_array_equal(edge, c)
        np.testing.assert_array_equal(q == 2, z == 2)
        if z.tobytes() not in cache:
            f = local(m, z, edge)
            cache[z.tobytes()] = {
                "quality": pack(z == 0),
                "flat": pack((z == 0) & flat_mask(f)),
                "edge": pack(edge | change(f["plane"])),
            }
        data[name] = cache[z.tobytes()]
    return pack(c), data


def observe(job):
    path, member, index, kind, panel = job
    m, _ = load(path, member)
    sites = sites_for(len(m.frames), index) if panel == "originals" else None
    if panel == "fresh":
        sites = new_sites(m.take, len(m.frames), index)
        x = challenge(m, sites, index, kind)
    elif panel == "aligned":
        x, sites = source(path, m.take, kind)
    elif kind.startswith("foot"):
        x = foot(m, sites, float(kind[4:]))
    else:
        x, _ = intervene(m, sites, kind)
    d = np.linalg.norm(x.xyz[:, landmark_ids(x)] - m.xyz[:, landmark_ids(m)], axis=-1)
    edge, masks = variants(x, fresh=panel == "fresh")
    return dict(
        take=m.take,
        source=m.sha256,
        mode=kind,
        panel=panel,
        sites=sites.tolist(),
        peak_mm=[round(float(d[i - 4 : i + 5].max() * 1000), 6) for i in sites],
        edge=edge,
        masks=masks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = p.parse_args()
    names = members(args.archive)
    jobs = [
        (args.archive, name, i, mode, "originals")
        for mode in TRIALS
        for i, name in enumerate(names.values())
    ]
    jobs.extend((args.archive, names[k], None, mode, "aligned") for mode in ALIGNED for k in SOURCE)
    if args.fresh:
        jobs = [
            (args.archive, name, i, mode, "fresh")
            for mode in FRESH
            for i, name in enumerate(names.values())
        ]
    with ProcessPoolExecutor(args.workers) as executor:
        for result in executor.map(observe, jobs):
            print(json.dumps(result, allow_nan=False), flush=True)
