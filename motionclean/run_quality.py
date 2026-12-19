"""Run-only audits of A thresholds, before and after the original frozen B rules.

No synthetic event is passed to the detector as a label. Frequency evidence is
reported separately from invalid frames and review intervals.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from .bridge_report import summarize, validate
from .core import digest, stable_seed, write
from .heel_bridge import CONFIG, force_inputs, propose
from .ingest import basis, forward
from .inventory import environment, load_arrays, parallel
from .kinematics import landmark_ids, norm
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped, table
from .quality_scan import Thresholds, quality_scan, rotation_increment
from .rawclean import Ledger, _jitter, fuse_events, inspect_raw, layers, raw_scan
from .scene_controls import CASES, control_motion
from .scene_scan import classify, scene_scan
from .virtual_foot import foot_ids

SEED = 27301
V3 = {
    "base": Thresholds(),
    **{f"pred{i}": Thresholds(prediction_m=i / 1000) for i in (48, 80, 96)},
    **{
        f"rot{i}": Thresholds(local_step_rad=1.1 * i / 100, local_speed_rad_s=28 * i / 100)
        for i in (75, 125, 150)
    },
}
JITTER = {
    "amp075": (0.75, 0.4608),
    "amp125": (1.25, 0.4608),
    "amp150": (1.5, 0.4608),
    "three": (1.0, 1.0),
}
METHODS = (*V3, *JITTER, "no_jitter", "no_step_rad")
KINDS = ("original", "hidden1", "foot1", "root_side4", "root_up4", "arm8", "arm10", "arm12", "arm15")


def oscillations(m, mask, cuts):
    """Identify locally coherent high-frequency rotational deviations. Hint only.

    Fit a single sinusoid to first differences of local rotation increments. A harmonic displacement of amplitude A gives a second
    difference of amplitude 4 A sin²(π f dt). Work in unwrapped SO(3) increments.
    """
    ids = landmark_ids(m)
    out = np.zeros((len(m.frames), len(ids)), bool)
    rate = 1 / m.dt
    if rate < 29.9 or rate > 30.1:
        return out
    n = 7
    time = np.arange(n) - n // 2
    models = []
    for hz in (10, 11, 12, 13, 14, rate / 2):
        phase = 2 * np.pi * hz * m.dt * time
        design = np.column_stack([np.cos(phase), np.sin(phase)])
        coeff = np.linalg.pinv(design, rcond=1e-8)
        models.append((design, coeff, np.deg2rad(3) * 4 * np.sin(np.pi * hz * m.dt) ** 2))
    for i, j in m.pieces(mask != 2, cuts):
        if j - i < n + 2 or np.max(abs(np.diff(m.time[i:j]) / m.dt - 1)) > 1e-4:
            continue
        delta = np.diff(rotation_increment(m.local[i:j, ids]), axis=0)
        windows = np.lib.stride_tricks.sliding_window_view(delta, n, axis=0)
        values = windows.reshape(-1, 3, n)
        power = np.sum(values * values, axis=(1, 2))
        hit = np.zeros(len(values), bool)
        # Include the (rank-one) Nyquist component.
        for design, proj, limit in models:
            live = (power > 0) & (~hit)
            if not live.any():
                break
            v = values[live]
            fitted = v @ proj.T
            amplitude_sq = np.sum(fitted**2, axis=(1, 2))
            residual = np.sum((v - fitted @ design.T) ** 2, axis=(1, 2))
            hit[live] = (residual <= 0.10 * power[live]) & (amplitude_sq >= limit**2)
        out[i + 4 : j - 4] = hit.reshape(len(windows), len(ids))
    return out


def new_jitter(raw, mask, cut, amp=1.0, fraction=0.4608):
    m = raw["m"]
    ledger = Ledger(m, [])
    for a, b in m.pieces(mask != 2, cut):
        if b - a < 5:
            continue
        ledger.bounds = (a, b)
        _jitter(
            ledger,
            a,
            np.diff(raw["points"][a:b], axis=0),
            raw["names"],
            raw["scale"],
            amplitude=amp,
            min_fraction=fraction,
        )
    return [dict(v, action="review", status="uncertain") for v in ledger.events]


def decisions(m, *, verify=False):
    """Cache measurements only. Replay A1 before fusion for each changed v3 threshold."""
    raw = inspect_raw(m)
    mask_cut = {}
    for name, threshold in V3.items():
        primary = quality_scan(raw["features"], "A1", thresholds=threshold)
        ev = fuse_events(raw, primary)
        mask_cut[name] = layers(m.frames, ev)
        if name == "base":
            original = ev
    mask, cut = mask_cut["base"]
    # In fusion, the jitter module can only mark review. It does not change
    # invalidate, temporal boundaries, other votes or their derivative spans.
    fixed = [e for e in original if e["module"] != "jitter"]
    if verify:
        for source in (fixed + new_jitter(raw, mask, cut), raw_scan(m, "fusion")[0]["events"]):
            q, c = layers(m.frames, source)
            np.testing.assert_array_equal(mask, q)
            np.testing.assert_array_equal(cut, c)
    for k, (amplitude, fraction) in JITTER.items():
        mask_cut[k] = layers(m.frames, fixed + new_jitter(raw, mask, cut, amplitude, fraction))
    mask_cut["no_jitter"] = layers(m.frames, fixed)
    # A final cut-only diagnostic. No earlier quality decision is recalculated.
    mask_cut["no_step_rad"] = layers(
        m.frames, [e for e in original if not (e["reason"] == "step_rad" and e["action"] == "cut")]
    )
    return mask_cut, oscillations(m, mask, cut)


def replay(m, q, c):
    f, _ = scene_scan(m, q, CONFIG, cut_edges=c)
    f.update(classify(f, CONFIG, "fusion"))
    x = force_inputs(m, f)
    x.update(propose(x)[0])
    return x, f


def samples(m, f, baseline):
    """One random near-floor moving location per disjoint block of the source."""
    mask, cut = baseline
    sites = f["sites"][:, foot_ids(f)]
    heights = sites[:, :, 2] - f["plane"][:, None]
    idx = np.arange(1, len(mask) - 1)
    velocity = norm(m.xyz[2:, m.root, :2] - m.xyz[:-2, m.root, :2]) / (2 * m.dt)
    clear = np.convolve(((mask != 0) | cut).astype(int), np.ones(21, dtype=int), mode="same") == 0
    ok = (
        clear[idx] & (velocity > 1.5) & (np.abs(heights[idx]).min(1) <= 0.020) & (f["terrain"][idx] == 1)
    )
    selected = idx[ok]
    rng = np.random.default_rng(stable_seed(m.sha256, SEED))
    blocks = np.linspace(0, len(mask), 21, dtype=int)
    for lo, hi in zip(blocks[:-1], blocks[1:], strict=True):
        positions = selected[(selected >= lo + 50) & (selected < hi - 50)]
        if len(positions):
            pos = int(rng.choice(positions))
            yield pos, int(np.argmin(np.abs(heights[pos])))


def edit(m, j, side, kind):
    if kind not in KINDS or not 5 <= j < len(m.frames) - 5 or m.raw is None:
        raise ValueError("invalid test location")
    if kind == "hidden1":
        changed = m.select(np.arange(len(m.frames)) != j)
        return replace(
            changed, frames=np.arange(len(changed.frames)), time=np.arange(len(changed.frames)) * m.dt
        )
    raw = m.raw.copy()
    sl = slice(j - 4, j + 5)
    w = (-1.0) ** np.arange(9)
    if kind.startswith("root"):
        if m.nodes[m.root].channels[:3] != ("Xposition", "Yposition", "Zposition"):
            raise ValueError("root channel order")
        axis = 2 if kind == "root_up4" else 0
        raw[sl, :3] += 0.004 * w[:, None] * basis(m.up)[axis] / m.scale
    elif kind == "foot1" or kind.startswith("arm"):
        arm = kind.startswith("arm")
        token = landmark_ids(m)[(12 if arm else 5) + side * (3 if arm else 4)]
        channels = [(i, c) for i, n in enumerate(m.nodes) for c in n.channels]
        chan = channels.index((token, "Yrotation"))
        change = 8 * np.cos(2 * np.pi * int(kind[3:]) * np.arange(9) * m.dt) if arm else w
        raw[sl, chan] += change
    xyz, local, world, valid = forward(m.nodes, raw, m.scale, m.up)
    np.testing.assert_array_equal(valid, m.valid)
    return replace(m, raw=raw, xyz=xyz, local=local, world=world)


def inject_trial(m, pos, side):
    j = 49
    clip = m.select(slice(pos - j, pos + j + 1))
    if len(clip.frames) != 2 * j + 1 or not clip.valid.all() or not clip.clock_valid.all():
        raise ValueError("incomplete trial")
    nominal = np.arange(len(clip.frames))
    clip = replace(clip, frames=nominal, time=nominal * m.dt)
    result = []
    for k in KINDS:
        changed = edit(clip, j, side, k)
        masks, osc = decisions(changed)
        if k == "original":
            np.testing.assert_allclose(changed.xyz, clip.xyz, atol=1e-11, rtol=0)
        gap = k == "hidden1"
        sl = slice(j - 1, j + 1) if gap else slice(j - 4, j + 5)
        amplitude = None if gap else float(norm(clip.xyz[sl] - changed.xyz[sl]).max() * 1000)
        joint = 12 + side * 3 if k.startswith("arm") else 5 + side * 4 if k == "foot1" else None
        spectral = bool(osc[sl, joint].any()) if joint is not None else False
        row = dict(
            take=m.take,
            source_frame=int(m.frames[pos]),
            side=side,
            mode=k,
            peak_mm="" if gap else round(amplitude, 5),
            cases=1,
            osc_any=int(osc[sl].any()),
            osc_target=int(spectral),
        )
        for key, (q, c) in masks.items():
            cut = bool(c[j]) if gap else bool(c[j - 4 : j + 6].any())
            hit = bool(q[sl].any() or cut)
            row[key + "_hit"] = int(hit)
            row[key + "_frames"] = int(np.count_nonzero(q[sl]))
            row[key + "_cut"] = int(cut)
        row["augmented"] = int(row["base_hit"] or spectral)
        result.append(row)
    return result


def study_take(job):
    archive, root, r = job
    m, _ = load(archive, r["member"])
    if m.take != r["take"] or m.sha256 != r["sha256"]:
        raise ValueError("changed source")
    frozen = load_arrays(root / "bridge-r1/masks" / (m.take + ".npz"))
    decisions_by_arm, signals = decisions(m, verify=True)
    by_take = []
    cache = {}
    for method, (q, c) in decisions_by_arm.items():
        key = (q.tobytes(), c.tobytes())
        if key not in cache:
            cache[key] = replay(m, q, c)
        x, f = cache[key]
        if method == "base":
            for name, vec in x.items():
                np.testing.assert_array_equal(vec, frozen[name], err_msg=name)
            locations = list(samples(m, f, (q, c)))
        y = x["bridge"]
        by_take.append(
            dict(
                take=m.take,
                method=method,
                review=int((q == 1).sum()),
                invalid=int((q == 2).sum()),
                cuts=int(c.sum()),
                spectral_centers=int(signals.any(1).sum()),
                added=int((y & ~frozen["bridge"]).sum()),
                lost=int((~y & frozen["bridge"]).sum()),
                **summarize(y, x["cuts"], m.dt),
            )
        )
    trials = []
    for j, side in locations:
        trials.extend(inject_trial(m, j, side))
    return by_take, trials


def controls():
    for case in CASES:
        m = control_motion(case, 30)
        outcomes, hint = decisions(m)
        row = dict(case=case, frames=len(m.frames), spectral_centers=int(hint.any(1).sum()))
        for key, (q, c) in outcomes.items():
            row[key + "_frames"] = int(np.count_nonzero(q))
            row[key + "_cut"] = int(c.sum())
        yield row


def study(archive, root, dest, workers):
    if dest.exists() or not 1 <= workers <= 4:
        raise ValueError("output or worker count")
    tic = perf_counter()
    env = environment()
    records = validate(root)
    if members(archive) != {k: r["member"] for k, r in records.items()}:
        raise ValueError("source inventory")
    items = [(archive, root, r) for r in records.values() if r["family"] == "run"]
    by_take = []
    trials = []
    for per, obs in parallel(study_take, items, workers):
        by_take.extend(per)
        trials.extend(obs)
        print(per[0]["take"], len(obs), round(perf_counter() - tic, 2), flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    table(dest, "by_take", by_take)
    table(dest, "summary", grouped(by_take, ("method",), skip=("take",)))
    table(dest, "controls", controls())
    table(dest, "trials", trials)
    table(
        dest, "injections", grouped(trials, ("mode",), skip=("take", "side", "source_frame", "peak_mm"))
    )
    write(
        dest / "receipt.json",
        dict(
            environment=env,
            authority="diagnostic",
            archive_sha256=ARCHIVE_SHA256,
            source=digest(root / "bridge-r1/checksums.json"),
            seed=SEED,
            methods=METHODS,
            modes=KINDS,
            events=len(trials) // len(KINDS),
            workers=workers,
            wall_s=round(perf_counter() - tic, 3),
        ),
    )
    write(dest / "checksums.json", {p.name: digest(p) for p in sorted(dest.iterdir())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "root", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    study(args.archive, args.root, args.dest, args.workers)
