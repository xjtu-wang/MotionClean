"""Known target intervals under the same reordered vertical offsets as the Run set.

Each imposed source error is a measurement of an otherwise unchanged trajectory.
The original synthetic labels remain fixed and are not provided to the filters.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from motionclean.document_cross import pack
from motionclean.gait_controls import sequence
from motionclean.scene_controls import _motion
from motionclean.tolerance_controls import control
from scripts.document_chain import rebuild, settings
from scripts.document_hold import more_observable
from scripts.noise_signals import PROFILES, WINDOW, waveform
from scripts.tolerance_inputs import bits

NOISE = ("clean", *(name + "_3" for name in PROFILES))
TIERS = ("incomplete", "pressure0", "practical_solved5")


def tests():
    for shape, v, phase, mm in product(
        ("box", "curb", "stair"), (1.15, 2.15), (0, 0.37, 0.72), (-170, -80, -30, 30, 80, 170)
    ):
        yield ("height", shape, 30, phase, v, mm / 1000)
    for mm, duration in product((0, 3, 5, 9, 15, 30, 50, 150), (0.5, 2.0)):
        yield ("hold", "still", 30, mm, duration)
    for kind, v, phase in product(("gravity", "stall"), (1.15, 2.15), (0, 0.37, 0.72)):
        yield ("air", kind, 30, phase, v)
    for kind in (
        "wall",
        "table_hands",
        "push",
        "pull",
        "rear_seat",
        "hover",
        "jump_up",
        "ballistic",
        "slide",
        "squat",
    ):
        yield ("scene", kind, 30)


def generate(spec):
    family, kind, hz, *args = spec
    if family == "air":
        phase, v = args
        c = sequence(
            kind,
            fps=hz,
            speed=v,
            phase=phase,
            stride=10 if v > 2 else 12,
            airtime=4,
            clearance=0.14,
            steep=True,
            com_height=0.795,
        )
        return c.motion, c.air, dict(phase=phase, v=v)
    m, z, fields = control(spec)
    if family == "hold":
        m = more_observable(m, hz)
    return m, z, fields


def perturb(m, target, j, key):
    n = len(m.frames)
    positions = np.flatnonzero(target)
    if not len(positions) or n < WINDOW:
        raise ValueError("empty target or short clock")
    start = int(np.clip((positions[0] + positions[-1]) // 2 - WINDOW // 2, 0, n - WINDOW))
    raw = m.raw.copy()
    dz = np.zeros(n)
    dz[start : start + WINDOW] = waveform(key, j % 48)
    raw[:, 2] += dz
    y = _motion(m, m.nodes, raw, 30)
    # Synthetic scenes include a world origin and may have a separate prop.
    human = np.zeros(len(m.nodes), bool)
    human[m.root] = True
    for k in range(m.root + 1, len(human)):
        parent = m.nodes[k].parent
        human[k] = parent is not None and parent >= 0 and human[parent]
    np.testing.assert_array_equal(y.xyz[:, ~human], m.xyz[:, ~human])
    np.testing.assert_allclose(
        y.xyz[:, human], m.xyz[:, human] + dz[:, None, None] * [0, 0, 1], atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(m.local, y.local)
    np.testing.assert_array_equal(m.valid, y.valid)
    return y, start


def score(job):
    j, spec, key = job
    original, zone, meta = generate(spec)
    m, start = perturb(original, zone, j, key)
    decisions = settings(m)
    n = len(zone)
    out = {}
    seen = {}

    def observe(y, cuts):
        return pack(y), pack(cuts)

    for name in ("doc", "base", "angular125"):
        q, edge = decisions[name]
        out[name] = observe(q == 0, edge)
        if name == "doc":
            continue
        k = q.tobytes(), edge.tobytes()
        if k not in seen:
            seen[k] = rebuild(m, q, edge)
        result = seen[k]
        for gate in TIERS:
            y = bits(result["keep"][gate], n)
            if (y & (q != 0)).any():
                raise ValueError("source decisions ignored")
            out[gate if name == "base" else name + "_" + gate] = observe(y, bits(result["edge"], n))
    return dict(
        index=j,
        panel=spec[0],
        kind=spec[1],
        **meta,
        condition=key,
        start=start,
        zone=pack(zone),
        n=n,
        target_frames=int(zone.sum()),
        overlap=int(zone[start + 16 : start + 105].sum()),
        score=out,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = ap.parse_args()
    jobs = [(j, spec, k) for j, spec in enumerate(tests()) for k in NOISE]
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(score, jobs):
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
