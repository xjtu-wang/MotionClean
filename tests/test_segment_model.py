from dataclasses import replace

import numpy as np
import pytest

from motionclean.scene_controls import control_motion
from motionclean.scene_scan import scene_features
from motionclean.segment_model import PRIOR_NAMES, estimate, landmarks, prior_inputs, segment_geometry


def inputs(m, cut=None):
    return scene_features(m, np.zeros(len(m.frames), np.int8), cut_edges=cut)[0]


def test_body_inertias_axes_zero_tip_and_force_baseline():
    m = control_motion("static", 30)
    a, b = landmarks(m)
    nodes = m.xyz.copy()
    for k in (7, 13):
        nodes[:, b[k]] = nodes[:, a[k]]
    m = replace(m, xyz=nodes)
    x = segment_geometry(m, slice(None))
    assert x.length[7] == x.length[13] == 0.0
    assert x.extended_length[7] == pytest.approx(0.17)
    expected = x.extended / np.linalg.norm(x.extended, axis=-1)[:, :, None]
    actual = np.einsum("tsij,sj->tsi", x.rotations, x.local_axes)
    np.testing.assert_allclose(expected, actual, atol=1e-10)
    for name in PRIOR_NAMES:
        pos, weights, tensor = prior_inputs(x, name)
        assert (np.linalg.eigvalsh(tensor) > 0).all()
        assert abs(weights.sum() - 1) < 0.001
        if name == "reference":
            np.testing.assert_allclose(pos[:, 7], nodes[:, a[7]])
    f = inputs(m)
    out = estimate(m, f)
    d = out["reference"]
    assert d["quiet"].sum() == len(m.frames) - 10
    assert np.isnan(d["ldot"][:5]).all()
    np.testing.assert_allclose(d["ldot"][d["angular"]], 0, atol=1e-8)
    assert out["long_filter"]["angular"].sum() < d["angular"].sum()


def test_spin_orbit_and_rigid_rotation_invariance():
    m = control_motion("rear_seat", 60)
    angle = 0.81
    rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1.0]])
    other = replace(m, xyz=m.xyz @ rot.T + [1.0, 2.0, 0.3], world=rot @ m.world)
    x = estimate(m, inputs(m))
    y = estimate(other, inputs(other))
    q = x["reference"]
    assert np.nanmax(q["spin_rate"]) > 0.02 and np.nanmax(q["orbit_rate"]) > 0.1
    assert np.nanmax(np.linalg.norm(q["ldot"], axis=-1)) > 0.1
    # Slower smoothing and changed inertia are separate tests.
    np.testing.assert_allclose(
        q["ldot"] - x["spin_half"]["ldot"], 0.5 * (x["spin_double"]["ldot"] - q["ldot"]), atol=1e-9
    )
    for k in PRIOR_NAMES:
        v = x[k]["angular"] & y[k]["angular"]
        assert v.sum() > len(m.frames) // 2
        for field in ["acc", "ldot"]:
            np.testing.assert_allclose(x[k][field][v] @ rot.T, y[k][field][v], atol=1e-9)


def test_estimation_and_axis_fit_do_not_cross_a_source_cut():
    m = control_motion("squat", 60)
    mid = len(m.frames) // 2
    d = estimate(m, inputs(m, [mid]), ["reference"])
    for start, stop in ((0, mid), (mid, len(m.frames))):
        sl = slice(start, stop)
        chunk = m.select(sl)
        single = estimate(chunk, inputs(chunk), ["reference"])
        for k in d["reference"]:
            np.testing.assert_allclose(d["reference"][k][sl], single["reference"][k], atol=1e-10)
    assert not d["reference"]["angular"][mid - 5 : mid + 5].any()
