"""Counterfactual labels with known support times, never read by a source gate.

Report the required per-coordinate COM correction before and after simulated
measurement error. The two clocks, foot positions and flanking samples match.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from motionclean.gait_timing import phase_windows
from motionclean.kinematics import com_prior
from motionclean.tolerance_controls import cases
from scripts.noise_bridges import center, pulse
from scripts.noise_contacts import additive, bounds
from scripts.noise_loads import CONDITIONS, locate
from scripts.tolerance_inputs import require


def certify(spec):
    _, kind, hz, phase, gap, airtime, index = spec
    m, target, meta = additive(*spec[1:])
    t = com_prior(m)
    a, b = locate(target)
    margin = round(hz / 10)
    i, j = a - margin, b + margin
    support = phase_windows(len(t), 12 * hz / 30, (12 - airtime) * hz / 30, phase)
    sub = support[i : j - 1]
    origin = center(a, b) - hz // 2
    scores = {}
    for key in CONDITIONS:
        x = t.copy()
        if key != "clean":
            x[origin : origin + hz + 1, 2] += pulse(key, hz)
        lo, hi = bounds(x[i:j], m.dt, sub, ideal=True)
        require(0 <= lo <= hi, "invalid temporal bounds")
        if kind == "zero":
            require(hi <= (2 if key == "clean" else 3000002), "known arc has an explicit witness")
        scores[key] = [lo, hi]
    return dict(
        group=index,
        kind=kind,
        hz=hz,
        phase=phase,
        start=a,
        end=b,
        margin=margin,
        delta_mm=round(meta["com_mm"], 6),
        nm=scores,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 9))
    args = p.parse_args()
    jobs = [job for job in cases() if job[0] == "forces"]
    with ProcessPoolExecutor(args.workers) as pool:
        for val in pool.map(certify, jobs):
            print(json.dumps(val, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
