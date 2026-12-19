"""Cross-actor COM sensitivity on four held-out recordings and translated controls.

Translation changes only the measured COM. The segment vectors and their
offsets from the trunk are unchanged. Train once on the other actors before
any edited record is read. No intervention locations enter the fit.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest
from .gait_bank import inputs, restore
from .gait_calibration import REGIONS, correction, features, fit, observed_changes, parameters
from .gait_consistency import assess
from .gait_dynamics import norm
from .gait_replay import sensor, verified
from .gait_sequence_study import metrics
from .inventory import environment, parallel
from .lafan import ARCHIVE_SHA256, load, members
from .lafan_report import grouped
from .run_gait_report import paired, save

CONFIGS = {
    "mass_025": (False, 0.25),
    "moment_025": (True, 0.25),
    "mass_250": (False, 2.5),
    "moment_250": (True, 2.5),
}
TARGETS = ("screen", "selected", "guarded")


def unpack(folder, r):
    return inputs(restore(folder / "measure" / f"{r['index']:05d}.npz", r["measure"]))


def fit_all(items):
    """Use a single vector per recording. No target or current examples choose a prior."""
    for held in items:
        others = [x for x in items if x.actor != held.actor]
        for key in ("reference", *CONFIGS):
            if key == "reference":
                coeff = np.zeros(15)
            else:
                center, alpha = CONFIGS[key]
                coeff = fit(others, held, centers=center, ridge=alpha)
            delta = correction(held, coeff)
            mass, fraction = parameters(held, coeff)
            q = held.target + held.columns @ coeff
            err = norm(q)
            old = norm(held.target)
            shift = norm(delta) * 1000
            values = dict(
                take=held.take,
                actor=held.actor,
                model=key,
                other_actors="+".join(sorted(set(o.actor for o in others))),
                training=sum(len(o.target) for o in others),
                points=len(err),
                free=int((err <= 0.14).sum()),
                large=int((err > 0.45).sum()),
                new_large=int(((err > 0.45) & (old <= 0.45)).sum()),
                smaller=int(((err <= 0.45) & (old > 0.45)).sum()),
                saturated=int((abs(coeff) >= 1 - 1e-6).sum()),
                shift_median_mm=float(np.median(shift)),
                shift_p95_mm=float(np.percentile(shift, 95)),
                error_mean=float(err.mean()),
                error_p95=float(np.percentile(err, 95)),
            )
            values.update({"mass_" + k: float(v) for k, v in zip(REGIONS, mass, strict=True)})
            values.update({"center_" + k: float(v) for k, v in zip(REGIONS, fraction, strict=True)})
            yield held, key, coeff, delta, values


def selections(parts, ratio, deltas):
    t, s, w, local, derived = parts
    for key, delta in deltas.items():
        x, u = (t, w) if key == "reference" else observed_changes(t, w, delta)
        d = assess(x, s, u, local, derived, ratio)
        yield key, {k: d.masks[k] for k in TARGETS}, d.scores["q"]


def real(archive, raw, rows):
    items = {}
    bank = members(archive)
    observations = {}
    sources = []
    for r in rows:
        info = r["info"][0]
        if info["family"] != "run":
            continue
        name = info["take"]
        m, _ = load(archive, bank[name])
        if m.sha256 != info["sha256"]:
            raise ValueError("source order")
        data = unpack(raw, r)
        observations[name] = data
        sources.append(features(m, data[0]))
    if len(sources) != 4 or len({x.actor for x in sources}) != 4:
        raise ValueError("experiment requires four different held actors")
    parameters = []
    deltas = {x.take: {} for x in sources}
    for held, key, coeff, delta, row in fit_all(sources):
        parameters.append(row)
        deltas[held.take][key] = delta
        items[held.take, key] = held.target + held.columns @ coeff
    counts = []
    for held in sources:
        name = held.take
        parts = observations[name]
        t = parts[0]
        baseline = {}
        for key, masks, q in selections(parts, sensor(archive, name), deltas[name]):
            np.testing.assert_allclose(q[held.indices], items[name, key], atol=1e-9, rtol=0)
            if key == "reference":
                baseline = masks
            for label, mask in masks.items():
                counts.append(
                    dict(
                        take=name,
                        model=key,
                        arm=label,
                        **paired(baseline[label], mask, t.cuts, t.f["dt"]),
                    )
                )
    return dict(
        parameters=parameters, by_take=counts, summary=grouped(counts, ("model", "arm"), skip=("take",))
    ), deltas


def trial(job):
    archive, folder, r, deltas = job
    name = r["info"][0]["take"]
    parts = unpack(folder, r)
    t, s = parts[:2]
    data = {}
    for key, masks, _ in selections(parts, sensor(archive, name), deltas):
        data[key] = masks
    # Targets and previously frozen actions are only used by this evaluator.
    out = []
    for row in r["info"]:
        a, b = row["start"], row["end"]
        core = np.zeros_like(t.contact)
        core[a:b] = True
        blank = np.zeros_like(core)
        for arm in TARGETS:
            for key, masks in data.items():
                y = masks[arm]
                f = metrics(
                    t,
                    dict(original=data["reference"][arm], new=y),
                    core,
                    blank,
                    blank,
                    methods=("original", "new"),
                )
                out.append(
                    dict(
                        take=name,
                        index=row["index"],
                        mode=row["mode"],
                        arm=arm,
                        model=key,
                        cases=1,
                        frames=b - a,
                        over_parent=int((core & y & ~s.masks["base"]).sum()),
                        **f,
                    )
                )
    return out


def study(archive, root, dest, workers):
    if dest.exists() or not 1 <= workers <= 6:
        raise ValueError("new destination and 1 to 6 workers required")
    start = perf_counter()
    env = environment()
    raw, _, rows = verified(archive, root, "raw")
    tables, deltas = real(archive, raw, rows)
    batch, _, examples = verified(archive, root, "batch")
    work = [(archive, batch, r, deltas[r["info"][0]["take"]]) for r in examples]
    results = []
    for i, panel in enumerate(parallel(trial, work, workers), 1):
        results.extend(panel)
        if i % 8 == 0 or i == len(work):
            print(i, len(work), round(perf_counter() - start, 1), flush=True)
    tables.update(
        trials=results, controls=grouped(results, ("arm", "model", "mode"), skip=("take", "index"))
    )
    save(
        dest,
        tables,
        dict(
            panel="leave_one_actor_out",
            authority="review_only",
            archive_sha256=ARCHIVE_SHA256,
            raw=digest(raw / "checksums.json"),
            batch=digest(batch / "checksums.json"),
            environment=env,
            workers=workers,
            arms=TARGETS,
            methods=CONFIGS,
            elapsed_s=round(perf_counter() - start, 2),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "root", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--workers", type=int, default=2)
    study(**vars(p.parse_args()))
