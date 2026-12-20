"""Change the clearance of ONE repeated-force check, keeping the original masks.

The diagnostic starts with the frozen pressure0 arm and only proposes complete
additional connections. A solved proposal uses a common translational witness on
the new full clip. The scorer receives no intervention times or load labels.
"""

from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

from motionclean.core import ranges
from motionclean.document_cross import pack
from motionclean.gait_bounds import pressure
from motionclean.gait_tolerance import MAIN, Review, envelope
from motionclean.lafan import load, members
from motionclean.run_flight import trace
from motionclean.run_intervention import rooted
from motionclean.tolerance_controls import cases, replay
from motionclean.tolerance_verify import pressure_check, solution
from scripts.noise_boundary import warnings
from scripts.noise_contacts import additive
from scripts.noise_heldout import jobs as followup
from scripts.noise_loads import CONDITIONS, shifted
from scripts.noise_signals import SOURCE, experiment
from scripts.tolerance_inputs import require

ARMS = ("base", "adjacent", "offset", "removed")
NOISE = ("clean", "slow_3", "rapid_3", "permuted_3", "raised_3", "lowered_3")


def review_peaks(t, q, echo, alert):
    """Only the repeated-peak test sees a lower clearance.

    Offset challenges the previous 1 mm band with a 3 mm measurement
    allowance. Adjacent additionally keeps the old veto unless both ends
    have a supported peak and the interior carries little unexplained load.
    """
    view = copy.copy(t)
    view.low = t.low - 0.003
    offset = pressure(view, q)["spaced"]
    require(not (offset & ~echo).any(), "clearance test is not nested")
    adjacent = echo.copy()
    for a, b in ranges(echo, cut_edges=t.cuts):
        if offset[a:b].any() or alert[a:b].any():
            continue
        # The peaks may have been measured while weight-bearing at
        # takeoff and landing. No full-interval support is inferred here.
        peak = np.flatnonzero(abs(q[a:b, 2]) > 0.45) + a
        if len(peak) < 2 or peak[0] != a or peak[-1] != b - 1:
            continue
        if not (t.contact[peak] & (q[peak, 2] > 0) & (t.low[peak] <= 0.004 + 1e-9)).all():
            continue
        flight = ~t.contact[a:b]
        if flight.any() and np.all(np.linalg.norm(q[a:b][flight], axis=1) <= 0.14 + 1e-9):
            adjacent[a:b] = False
    return dict(base=echo, adjacent=adjacent, offset=offset, removed=np.zeros_like(echo))


def study(m):
    t, d = replay(m)
    r = Review(t, d)
    veto = pressure_check(t, r.field(10), minimum=0)
    base = r.pre["echo"]
    q = d.scores["q"]
    alert = warnings(t.com[:, 2], m.dt, t.f["quality"] == 0, t.cuts)["pair10"]
    terms = review_peaks(t, q, base, alert)
    deny = r.detect(MAIN)
    cold = None
    initial = None
    masks = {}
    cache = {}
    diag = {}
    for key in ARMS:
        alt = copy.copy(r)
        alt.pre = dict(r.pre, echo=terms[key])
        active = alt.reopen(deny | envelope(alt, "practical"))
        # Replay the original order once. For each further addition retain
        # earlier decisions and include the pressure veto before re-solving.
        if key == "base":
            first = active
            old = r.current
        else:
            first = r.connect(np.zeros(r.n, bool), ~active | veto)
            require(not (initial & ~first).any(), "lost previous decision")
            old = initial
        diag[key] = pack(first)
        if (first & ~old).any():
            if cold is None:
                cold = trace(m)
                for f in ("com", "cuts", "contact", "side", "z"):
                    np.testing.assert_array_equal(getattr(cold, f), getattr(t, f))
            signature = (key == "base", first.tobytes())
            if signature not in cache:
                cache[signature] = solution(cold, first, old)
            passed = cache[signature]
        else:
            passed = old
        if key == "base":
            initial = r.connect(np.zeros(r.n, bool), ~passed | veto)
            passed = initial
        require(not (passed & ~initial & (~r.safety | veto)).any(), "unprotected addition")
        masks[key] = pack(passed)
    return dict(
        edge=pack(t.cuts),
        pressure=pack(veto),
        echo=pack(base),
        current=pack(r.current),
        unrestricted=pack(r.unrestricted),
        masks=masks,
        before=diag,
    )


def jobs(archive):
    names = members(archive)
    for key, name in product(NOISE, SOURCE):
        yield "source", (archive, names[name], name, key)
    for batch, tests in (("load", cases()), ("followup", followup())):
        for job in tests:
            if job[0] == "forces":
                yield batch, job


def run(entry):
    batch, spec = entry
    if batch == "source":
        archive, member, name, key = spec
        m, _ = load(archive, member)
        require(m.sha256 == SOURCE[name], "wrong take")
        _, z = experiment(name, len(m.frames), key)
        delta = np.zeros((len(z), 3))
        delta[:, 2] = z
        return dict(
            batch=batch,
            take=name,
            condition=key,
            sha=m.sha256,
            record=study(rooted(m, 0, len(z), delta)),
        )
    m, zone, _ = additive(*spec[1:])
    record = {k: study(m if k == "clean" else shifted(m, zone, k)) for k in CONDITIONS}
    return dict(batch=batch, group=spec[-1], kind=spec[1], record=record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for item in pool.map(run, jobs(args.archive)):
            print(json.dumps(item, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
