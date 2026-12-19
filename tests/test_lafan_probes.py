from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from motionclean.dynamics import Contact, G, solve_frame
from motionclean.ingest import Node
from motionclean.lafan_probes import _rescan, force_distance, heel_support
from motionclean.lafan_scan import analyze
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig
from motionclean.terrain_audit import _sustain, crate_witness, witnesses


def toe_motion():
    m = control_motion("static", 30)
    n = len(m.frames)
    xyz = m.xyz.copy()
    nodes = list(m.nodes)
    for side in ("Left", "Right"):
        i = m.names.index(side + "Ankle")
        nodes[i] = replace(nodes[i], name=side + "Foot")
        j = m.names.index(side + "Ankle_tip")
        nodes[j] = replace(nodes[j], name=side + "ToeBase")
        nodes.append(Node(side + "ToeBase_tip", j, (0, 0, 0), ()))
        xyz = np.concatenate((xyz, xyz[:, j : j + 1]), axis=1)
    return replace(
        m,
        nodes=tuple(nodes),
        xyz=xyz,
        local=np.tile([0.0, 0.0, 0.0, 1.0], (n, len(nodes), 1)),
        world=np.tile(np.eye(3), (n, len(nodes), 1, 1)),
    )


def test_force_distance_against_independent_solver():
    acc = np.random.default_rng(8302).normal(size=(109, 3)) * G
    acc[0] = [0, 0, -2 * G]
    for mu, on in product((0, 0.35, 0.60, 0.90), (True, False)):
        pts = [Contact(np.zeros(3), mu=mu)] if on else []
        force = force_distance(acc, np.full(len(acc), on), mu)
        slow = [solve_frame(np.array([0.0, 0.0, 1]), a, None, pts, 1.7)["residual"] for a in acc]
        np.testing.assert_allclose(force, slow, atol=1e-13)
    with pytest.raises(ValueError):
        force_distance(acc, [False] * len(acc), -1)


def test_diagnostic_virtual_heel_never_learns_through_cut():
    m = toe_motion()
    n = len(m.frames)
    f = dict(span=np.r_[np.zeros(9), np.ones(n - 9)], cut_edges=m.frames == 9, plane=np.zeros(n))
    out = heel_support(m, f, SceneConfig())
    for v in out.values():
        assert v[:9].sum() == 0 and v[9:].all()
    m.xyz[30, -1, 2] += 0.01
    with pytest.raises(ValueError, match="one toe"):
        heel_support(m, f, SceneConfig())


def test_split_contact_requires_two_feet_respects_clock_and_speed():
    m = toe_motion()
    assert not any(v.any() for v in witnesses(m).values())
    m.xyz[:, [m.names.index("LeftFoot"), m.names.index("LeftToeBase")], 2] += 0.13
    z = witnesses(m)
    assert z["split_raw_35_10"].all() and not z["split_raw_35_15"].any()
    assert not _sustain(np.ones(4, bool), 3, [2]).any()
    m.xyz[50, m.names.index("LeftFoot"), 0] += 0.2
    assert not witnesses(m)["split_raw_35_10"][49]


def test_crate_split_and_gap_are_disjoint_and_need_visible_brackets():
    m = toe_motion()
    n = len(m.frames)
    nodes = [Node("Z_UP_WORLD_ORIGIN", -1, (0, 0, 0), ())]
    nodes.extend(
        Node(side + "Sole" + k + "_Estimated", 0 if k == "Hips" else 1, (0, 0, 0), ())
        for side, k in [("", "Hips"), *product(("Left", "Right"), ("Heel", "Toe"))]
    )
    nodes[1] = replace(nodes[1], name="Hips")
    nodes.append(Node("Crate_Low", 0, (0, 0, 0), ()))
    nodes.extend(Node(f"box{i}_corner_tip", 6, (0, 0, 0), ()) for i in range(8))
    xyz = np.zeros((n, len(nodes), 3))
    xyz[:, 7:] = list(product((-0.2, 0.2), (-0.2, 0.2), (0, 0.3)))
    xyz[10:16, 2:6, 2] = 0.16
    xyz[16:, 2:6, 2] = 0.3
    xyz[30:40, 4:6, 2] = 0
    m = replace(
        m,
        nodes=tuple(nodes),
        xyz=xyz,
        local=np.tile([0.0, 0.0, 0.0, 1.0], (n, len(nodes), 1)),
        world=np.tile(np.eye(3), (n, len(nodes), 1, 1)),
    )
    out = crate_witness(m)
    assert np.array_equal(np.flatnonzero(out["crate_change"]), np.arange(10, 16))
    assert np.array_equal(np.flatnonzero(out["crate_mixed"]), np.arange(30, 40))
    assert out["crate_union"].sum() == 16
    m.xyz[13, -1, 2] = np.nan
    assert not crate_witness(m)["crate_change"].any()


@pytest.mark.parametrize("mode", ["global", "local"])
def test_same_source_rescan_checks_frozen_masks(mode):
    cfg = SceneConfig(terrain_mode=mode)
    m = control_motion("stairs", 30)
    data = analyze(m, cfg)[0]
    _rescan(m, data, cfg)
    data["fusion"][4] ^= True
    with pytest.raises(AssertionError):
        _rescan(m, data, cfg)


def test_full_lafan_clean_scan_never_calls_training_metrics(monkeypatch):
    from motionclean import benchmark_b, training

    def forbidden(*a, **kw):
        raise AssertionError("training logic was consulted during cleaning")

    monkeypatch.setattr(benchmark_b, "window_cost", forbidden)
    monkeypatch.setattr(benchmark_b, "center_mask", forbidden)
    monkeypatch.setattr(training, "starts", forbidden)
    values, _, _, _ = analyze(toe_motion(), SceneConfig())
    assert {"fusion", "raw_kept", "legacy_kept", "a_pass", "b_only"} <= values.keys()
    assert not any("center" in name or "windows" in name for name in values)
