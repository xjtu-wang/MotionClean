"""Check an ambiguous origin shift without treating it as evidence of valid support.

The paired controls have the same observations under two different measurement
errors. All alternative masks are advisory and use no intervention labels.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from motionclean.document_cross import pack
from motionclean.gait_tolerance import Review, variants
from motionclean.kinematics import landmark_ids
from motionclean.lafan import load, members
from motionclean.run_flight import trace
from motionclean.run_intervention import rooted
from motionclean.tolerance_controls import control, relative_review, replay
from motionclean.tolerance_verify import pressure_check, solution
from scripts.document_chain import settings
from scripts.document_hold import more_observable
from scripts.noise_controls import NOISE, generate, perturb, tests
from scripts.noise_signals import CROSS_CASES, SOURCE, experiment
from scripts.tolerance_inputs import require


def translation(m, quality, edge):
    """A rigid up-and-back episode in world coordinates, independent of derived floor cuts.

    Only negative evidence. No candidate ever joins pieces across a cut.
    Overlapping windows must cover a still interval and both surrounding
    lower witnesses must lie on the same continuous valid source timeline.
    """
    n = len(m.frames)
    x = m.xyz[:, landmark_ids(m)[[0, 5, 6, 9, 10]]]
    count = max(3, int(np.ceil(0.2 / m.dt - 1e-9)))
    look = int(3.5 / m.dt)
    result = np.zeros(n, bool)
    for a, b in m.pieces(quality != 2, edge):
        if b - a < 3 * count:
            continue
        windows = sliding_window_view(x[a:b], count, axis=0)
        span = np.ptp(windows, axis=-1)
        quiet = (np.linalg.norm(span[:, :, :2], axis=2).max(1) <= 0.005 + 1e-9) & (
            span[:, :, 2].max(1) <= 0.006 + 1e-9
        )
        idx = np.flatnonzero(quiet)
        if len(idx) < 3:
            continue
        p = np.median(windows[idx], axis=-1)
        for j, i in enumerate(idx):
            u, v = np.searchsorted(idx, [i - look, i + look + 1])
            if u == j or v <= j + 1:
                continue
            delta = p[j] - p[u:v]
            dz = delta[:, :, 2]
            synced = (dz.min(1) > 0.009 + 1e-9) & (np.ptp(dz, axis=1) <= 0.006 + 1e-9)
            fixed = np.linalg.norm(delta[:, :, :2], axis=2).max(1) <= 0.010 + 1e-9
            anchors = idx[u:v][synced & fixed]
            if len(anchors) > 1 and anchors[0] + count <= i and i + count <= anchors[-1]:
                result[a + i : a + i + count] = True
    return result


def twins(hz, mm):
    """World 1 is at rest. World 2 is elevated. Both measurements share every sample."""
    a, z, _ = control(("hold", "still", hz, 0, 2.0))
    b, t, _ = control(("hold", "still", hz, 2 * mm, 2.0))
    np.testing.assert_array_equal(t, z)
    a = more_observable(a, hz)
    b = more_observable(b, hz)
    x, _, _ = control(("hold", "still", hz, mm, 2.0))
    x = more_observable(x, hz)
    np.testing.assert_array_equal(x.local, a.local)
    np.testing.assert_array_equal(x.local, b.local)
    np.testing.assert_allclose(x.xyz, (a.xyz + b.xyz) * 0.5, atol=1e-12, rtol=0)
    for original in (a, b):
        d = x.xyz - original.xyz
        np.testing.assert_allclose(d[:, :, :2], 0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(abs(d[z, original.root, 2]), mm * 0.001, atol=1e-12, rtol=0)
        require(np.abs(d).max() <= 0.001 * mm + 1e-12, "excess error")
    return x, z


def revised(m):
    q, edge = settings(m)["base"]
    warning = translation(m, q, edge)
    t, d = replay(m)
    np.testing.assert_array_equal(q, t.f["quality"])
    r = Review(t, d)
    veto = pressure_check(t, r.field(10), minimum=0)
    raw = trace(m)
    for k in ("contact", "side", "cuts", "com", "z"):
        np.testing.assert_array_equal(getattr(t, k), getattr(raw, k))
    solved = solution(raw, variants(r)["practical"], r.current)

    def guard(w):
        return r.connect(np.zeros(r.n, bool), ~w | veto)

    old = guard(solved)
    candidate = relative_review(r, d, "both")
    offer = guard(candidate)
    # Keep the original LP checks. Require the new combined span (and
    # each further addition) to have a witness. Retain the old decision
    # when a rejoined span fails the same test.
    extra = solution(raw, old | offer, old) if (offer & ~old).any() else old
    require(not (extra & ~old & ~r.safety).any(), "unsafe addition")
    return dict(
        n=r.n,
        dt=r.dt,
        cuts=pack(t.cuts),
        shift=pack(warning),
        old=pack(old),
        applied=pack(offer),
        tentative=pack(candidate),
        guard=pack(veto),
        wide=pack(extra),
        before=pack(solved),
        distance=pack(r.pre["support_distance"]),
        a=pack(q == 0),
    )


def run(job):
    case, j, key, archive = job
    if case == "source":
        take = list(SOURCE)[j]
        m, _ = load(archive, members(archive)[take])
        require(m.sha256 == SOURCE[take], "source mismatch")
        _, dz = experiment(take, len(m.frames), key)
        delta = np.zeros((len(dz), 3))
        delta[:, 2] = dz
        x = rooted(m, 0, len(delta), delta)
        tag = dict(take=take, source=m.sha256)
    elif case == "twins":
        x, z = twins(j, key)
        tag = dict(zone=pack(z))
    else:
        spec = list(tests())[j]
        m, z, _ = generate(spec)
        x, _ = perturb(m, z, j, key)
        tag = dict(zone=pack(z))
    return dict(case=case, index=j, condition=key, **tag, **revised(x))


def jobs(archive):
    for j in range(len(SOURCE)):
        for key in ("clean", *CROSS_CASES):
            yield "source", j, key, archive
    for j in range(len(list(tests()))):
        for key in NOISE:
            yield "scene", j, key, archive
    for hz in (30, 60, 120):
        for mm in (2, 2.5, 3):
            yield "twins", hz, mm, archive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(run, jobs(args.archive)):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
