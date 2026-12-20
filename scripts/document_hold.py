"""Controlled repeat and elevation effects. Exact channel equality is the only intervention."""

from __future__ import annotations

import json
from itertools import product

import numpy as np

from motionclean.document_cross import quality_pair
from motionclean.kinematics import com_prior
from motionclean.run_gait_report import long_mask
from motionclean.scene_controls import _motion
from motionclean.tolerance_controls import control
from motionclean.tolerance_verify import compare
from scripts.document_stress import native_views


def more_observable(m, fps):
    channels = [(node.name, key) for node in m.nodes for key in node.channels]
    raw = m.raw.copy()
    raw[:, channels.index(("Head", "Zrotation"))] += 0.075 * np.sin(2.109 * m.time + 0.14)
    new = _motion(m, m.nodes, raw, fps)
    for side in ("Left", "Right"):
        for end in ("Ankle", "Ankle_tip"):
            j = m.names.index(side + end)
            np.testing.assert_array_equal(new.xyz[:, j], m.xyz[:, j])
    np.testing.assert_allclose(com_prior(new), com_prior(m), atol=1e-10, rtol=0)
    return new


def diagnostic(m, target):
    masks, e, old = quality_pair(m)
    native_views(m, masks, old)
    t, test = compare(m)
    out = {}
    for key in ("doc", "now", "doc_nogate", "doc_native", "now_flat", "incomplete", "practical_solved5"):
        if key in masks:
            y = masks[key]
            c = masks[key[:3] + "_cut"].copy()
            if key == "now_flat":
                c |= masks["floor_change"]
        else:
            y = test[key]
            c = t.cuts
        out[key] = [int(y[target].sum()), int(long_mask(y, c, m.dt)[target].sum()), int(y.sum())]
    hit = {}
    for label, spans in e.items():
        v = np.zeros(len(target), bool)
        for i, j in spans:
            v[i:j] = True
        if (v & target).any():
            hit[label] = int((v & target).sum())
    return out, hit


def experiments():
    for hz, mm in product((30, 60, 120), (0, 2.95, 3, 3.5, 5, 9, 15, 30, 40, 45, 50, 52, 60, 80, 150)):
        m, target, _ = control(("hold", "still", hz, mm, 2.0))
        for k, x in (("fixed", m), ("head", more_observable(m, hz))):
            out, e = diagnostic(x, target)
            yield dict(
                hz=hz, mm=mm, kind=k, n=len(target), frames=int(target.sum()), score=out, alerts=e
            )


if __name__ == "__main__":
    for r in experiments():
        print(json.dumps(r, allow_nan=False), flush=True)
