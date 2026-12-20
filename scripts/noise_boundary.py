"""Record repeated downward residuals independently of inferred foot contacts.

This is a diagnostic sensitivity test, not part of the released gates. It can
also mark legitimate motion measured with errors. Store no pose data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from motionclean.document_cross import pack
from motionclean.dynamics import G
from motionclean.kinematics import com_prior
from motionclean.lafan import load, members
from motionclean.tolerance_controls import cases
from scripts.noise_bridges import center, pulse
from scripts.noise_contacts import additive
from scripts.noise_loads import CONDITIONS, locate
from scripts.noise_signals import SOURCE, SOURCE_CASES, experiment
from scripts.tolerance_inputs import bits, require

LIMITS = {"pair05": 0.5, "pair10": 1.0, "pair15": 1.5, "pair20": 2.0}
KEYS = ("single10", *LIMITS)


def warnings(z, dt, allowed, edge):
    """A nonnegative ground force requires Z''+g>=0 in the triangular average.

    For the three-point difference, changing each position by at most e
    can correct a discrepancy of at most 4e. Mark the open disagreement
    between two distinct centres 50 to 300 ms apart, including those centres.
    """
    n = len(z)
    if not np.isfinite(z).all() or dt <= 0 or len(allowed) != n or len(edge) != n:
        raise ValueError("invalid samples")
    links = allowed[1:] & allowed[:-1] & ~edge[1:]
    cuts = np.r_[0, np.cumsum(~links)]
    e = np.maximum(0.0, -np.diff(z, n=2) - G * dt**2) * 250
    need = np.r_[0.0, np.where(links[:-1] & links[1:], e, 0), 0.0]
    first = max(2, int(np.ceil(0.05 / dt - 1e-3)))
    last = int(np.floor(0.30 / dt + 1e-3))
    result = {"single10": need > 1.0 + 1e-9}
    # All pairs, not only consecutive threshold crossings. Each marked
    # interval uses two valid, uncut derivative templates on the same plane.
    for name, value in LIMITS.items():
        hit = np.flatnonzero(need > value + 1e-9)
        marker = np.zeros(n + 1, int)
        for s in hit:
            partners = hit[np.searchsorted(hit, s + first) : np.searchsorted(hit, s + last + 1)]
            ok = partners[cuts[partners] == cuts[s]]
            if len(ok):
                marker[s] += 1
                marker[ok[-1] + 1] -= 1
        result[name] = marker[:-1].cumsum() > 0
    return result


def derive(z, dt, record):
    n = len(z)
    valid = bits(record["quality"], n)
    edges = bits(record["edge"], n)
    return {name: pack(m) for name, m in warnings(z, dt, valid, edges).items()}


def raw(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def run(archive, work):
    names = members(archive)
    real = {(r["take"], r["condition"]): r for r in raw(work / "source.jsonl")}
    for name, digest in SOURCE.items():
        motion, _ = load(archive, names[name])
        z = com_prior(motion)[:, 2]
        require(motion.sha256 == digest, "source mismatch")
        for key in SOURCE_CASES:
            row = real[name, key]
            loc, dz = experiment(name, len(z), key)
            require(
                row["source"] == digest and row["starts"] == loc and row["dt"] == motion.dt,
                "different clock",
            )
            r = row["methods"]["base"]
            alerts = derive(z + dz, motion.dt, dict(quality=r["allowed"], edge=r["edge"]))
            yield dict(take=name, condition=key, source=digest, alerts=alerts)
    loads = {(r["group"], r["kind"]): r for r in raw(work / "loads.jsonl")}
    for job in cases():
        if job[0] != "forces":
            continue
        yield load_alerts(job, loads[job[-1], job[1]])


def load_alerts(job, row):
    m, zone, info = additive(*job[1:])
    z = com_prior(m)[:, 2]
    a, b = locate(zone)
    hz = job[2]
    require(
        (row["start"], row["end"], row["delta_mm"]) == (a, b, round(info["com_mm"], 6)),
        "different force history",
    )
    alerts = {}
    for key in CONDITIONS:
        current = z.copy()
        if key != "clean":
            j = center(a, b) - hz // 2
            current[j : j + hz + 1] += pulse(key, hz)
        alerts[key] = derive(current, m.dt, row["results"][key])
    return dict(group=job[-1], kind=job[1], alerts=alerts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("work", type=Path)
    args = p.parse_args()
    for row in run(args.archive, args.work):
        print(json.dumps(row, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
