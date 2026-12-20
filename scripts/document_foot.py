"""Separate observed endpoint motion from the assumption of load.

The test has two horizontal traces. Both footprints sliding on the floor
is a kinematic conflict under no-slip. A lifted foot passing the stance foot
by 3--30 mm is a counterexample to an unconditional velocity veto.
"""

from __future__ import annotations

import json
from itertools import product

import numpy as np

from motionclean.document_cross import quality_pair
from motionclean.run_gait_report import long_mask
from motionclean.scene_controls import _motion, _ramp, control_motion
from scripts.document_stress import native_views


def pair(hz, speed, mode, gap_mm, phase):
    if mode not in ("both", "single", "swing") or ((mode == "swing") != (gap_mm > 0)):
        raise ValueError("invalid contact specification")
    base = control_motion("static", hz)
    t = base.time - 3 - phase / hz
    raw = base.raw.copy()
    raw[:, 2] = 0.84
    # Continuous ramp up to the stated horizontal speed with 0.42 s at speed.
    s = np.abs(t)
    d = np.minimum(np.maximum(s - 0.21, 0), 0.15)
    shift = speed * np.sign(t) * (np.minimum(s, 0.21) + d - 0.5 * d * d / 0.15)
    lift = gap_mm * 0.001 * (_ramp(t, -0.64, 0.22) - _ramp(t, 0.42, 0.22))
    channels = [(node.name, ch) for node in base.nodes for ch in node.channels]
    for sign in ("Left", "Right"):
        active = sign == "Left" or mode == "both"
        a = shift * active
        z = 0.08 + lift * active
        h = raw[:, 2] - z
        theta = np.rad2deg(np.arctan2(a, h))
        phi = np.rad2deg(np.arccos(np.hypot(a, h) / 0.86))
        for joint, angle in (("Hip", theta + phi), ("Knee", -2 * phi), ("Ankle", phi - theta)):
            raw[:, channels.index((sign + joint, "Xrotation"))] = angle
    m = _motion(base, base.nodes, raw, hz)
    for name in ("Left", "Right"):
        active = name == "Left" or mode == "both"
        p = m.xyz[:, m.names.index(name + "Ankle")]
        tip = m.xyz[:, m.names.index(name + "Ankle_tip")]
        np.testing.assert_allclose(
            p[:, 1:], np.c_[shift * active, 0.08 + lift * active], atol=1e-11, rtol=0
        )
        np.testing.assert_allclose(tip[:, 1:], p[:, 1:] + [0.16, -0.08], atol=1e-11, rtol=0)
    return m, np.abs(t) < 0.12


def experiments():
    for hz, v, phase in product((30, 60, 120), (0.20, 0.32, 0.45, 0.70), (0.0, 0.43)):
        for kind, mm in (
            ("both", 0),
            ("single", 0),
            ("swing", 3),
            ("swing", 10),
            ("swing", 15),
            ("swing", 30),
        ):
            m, idx = pair(hz, v, kind, mm, phase)
            masks, events, old = quality_pair(m)
            native_views(m, masks, old)
            low = np.zeros(len(idx), bool)
            for key, intervals in events.items():
                if key.startswith("doc/review/slip/"):
                    for a, b in intervals:
                        low[a:b] = True
            scores = {}
            for k in ("doc", "now", "doc_nogate", "doc_native", "now_flat"):
                edge = masks[k[:3] + "_cut"].copy()
                if k == "now_flat":
                    edge |= masks["floor_change"]
                y = masks[k]
                lo = long_mask(y, edge, m.dt)
                scores[k] = [int(y[idx].sum()), int(lo[idx].sum()), int(lo.sum())]
            yield dict(
                hz=hz,
                speed=v,
                phase=phase,
                kind=kind,
                mm=mm,
                n=len(idx),
                target=int(idx.sum()),
                raw_slip=int(low[idx].sum()),
                score=scores,
            )


if __name__ == "__main__":
    for result in experiments():
        print(json.dumps(result, allow_nan=False), flush=True)
