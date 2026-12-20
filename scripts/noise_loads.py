"""Same-foot gravity versus extra loads, before and after centred measurement errors.

These known labels never enter the score function. All perturbations are added
after constructing the physical controls. No retargeting or policy is involved.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from motionclean.document_cross import pack
from motionclean.kinematics import com_prior
from motionclean.scene_controls import _motion
from motionclean.tolerance_controls import cases
from motionclean.tolerance_verify import compare
from scripts.noise_bridges import PANEL, TIERS, center, pulse
from scripts.noise_contacts import additive

METHODS = ("incomplete", *TIERS)
CONDITIONS = ("clean", *PANEL)


def locate(target):
    i, j = np.flatnonzero(target)[[0, -1]]
    if not target[i : j + 1].all():
        raise ValueError("disconnected challenge")
    return int(i), int(j + 1)


def shifted(m, zone, key):
    a, b = locate(zone)
    hz = round(1 / m.dt)
    i = center(a, b) - hz // 2
    signal = np.zeros(len(zone))
    signal[i : i + hz + 1] = pulse(key, hz)
    raw = m.raw.copy()
    raw[:, 2] += signal
    x = _motion(m, m.nodes, raw, hz)
    np.testing.assert_array_equal(x.local, m.local)
    np.testing.assert_array_equal(x.xyz[:, 0], m.xyz[:, 0])
    np.testing.assert_allclose(
        x.xyz[:, 1:], m.xyz[:, 1:] + signal[:, None, None] * [0, 0, 1], rtol=0, atol=1e-12
    )
    return x


def run(spec):
    _, kind, hz, p, gap, airtime, index = spec
    m, z, meta = additive(*spec[1:])
    a, b = locate(z)
    # The synthetic feet are horizontal, with a known 8 cm ankle height.
    feet = np.stack([m.xyz[:, m.names.index(s + "Ankle_tip"), 2] for s in ("Left", "Right")], axis=1)
    np.testing.assert_allclose(
        feet,
        np.stack([m.xyz[:, m.names.index(s + "Ankle"), 2] - 0.08 for s in ("Left", "Right")], axis=1),
        atol=1.0e-10,
    )
    h = feet[z].min(1)
    if not (h > 0).all() or abs(hz * m.dt - 1) > 1e-9:
        raise ValueError("wrong physical interval")
    sample = com_prior(m)
    outputs = {}
    for k in CONDITIONS:
        x = m if k == "clean" else shifted(m, z, k)
        if k != "clean":
            np.testing.assert_allclose(
                com_prior(x)[z, 2] - sample[z, 2], (x.xyz - m.xyz)[z, m.root, 2], atol=1.0e-12, rtol=0
            )
        t, ys = compare(x)
        outputs[k] = dict(
            edge=pack(t.cuts),
            quality=pack(t.f["quality"] == 0),
            **{name: pack(ys[name]) for name in METHODS},
        )
    return dict(
        group=index,
        kind=kind,
        hz=hz,
        phase=p,
        gap_mm=round(gap * 1000),
        airtime=airtime,
        n=len(z),
        start=a,
        end=b,
        above3=pack(h > 0.003 + 1e-9),
        delta_mm=round(meta["com_mm"], 6),
        results=outputs,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(run, [s for s in cases() if s[0] == "forces"]):
            print(json.dumps(r, allow_nan=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
