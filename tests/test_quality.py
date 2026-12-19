from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motionclean.core import count, ranges, union
from motionclean.evaluate import FAULTS, event_metrics, inject, match_events, routing_metrics
from motionclean.ingest import forward, load_bvh, parse_channels, skeleton
from motionclean.quality_scan import angle_step, calibration_row, features, fit_calibration, quality_scan


def test_original_pulse_and_raw_immutability(original):
    before = original.xyz.copy()
    f = features(original)
    a = quality_scan(f)
    np.testing.assert_array_equal(np.flatnonzero(a["mask"]), [145])
    assert a["events"][0]["evidence"] == [143, 148]
    assert not quality_scan(f, "A0")["mask"].any()
    np.testing.assert_equal(original.xyz, before)
    assert original.raw[145, 1] == 0.27


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_quaternion_sign_euler_wrap_rotation_and_mirror(clean, hz):
    # Exact same physical samples at the requested rate. Neither sign nor axes are alarms.
    m = clean.select(slice(None, None, 120 // hz))
    m = replace(m, frames=np.arange(len(m.time)), dt=1 / hz)
    m.local[1::2] *= -1
    m.xyz[:] = m.xyz @ Rotation.from_euler("z", 0.7).as_matrix()
    m.xyz[:, :, 1] *= -1
    m.xyz[:, :, 2] += 4.2
    assert not quality_scan(features(m), "A4sim")["mask"].any()
    rot = Rotation.from_euler("Z", [179.9, -179.9], degrees=True).as_quat()
    assert np.isclose(angle_step(rot)[0], np.deg2rad(0.2))
    p, _ = inject(m, "pulse", 32, start=hz)
    assert quality_scan(features(p))["mask"][hz] == 2


def test_units_coordinate_and_several_end_sites():
    nodes = skeleton("""HIERARCHY ROOT Z_UP_WORLD_ORIGIN { OFFSET 0 0 0 CHANNELS 0
    JOINT Hips { OFFSET 0 0 0 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    End Site { OFFSET 0 100 0 } End Site { OFFSET 0 0 100 } } }""")
    v = np.array([[100.0, 200.0, 300.0, 90.0, 0.0, 0.0]])
    p = forward(nodes, v, 0.01, "Z")[0]
    assert nodes[-1].name == "Hips_tip2"
    np.testing.assert_allclose(p[0, 2], [0.0, 2.0, 3.0], atol=1e-12)
    np.testing.assert_allclose(forward(nodes, v, 0.01, "Y")[0], p[:, :, [0, 2, 1]] * [1, -1, 1])
    assert not np.allclose(p[0, 1], p[0, 0])


@pytest.mark.parametrize("content", ["", "<html>", "version https://git-lfs.github.com/spec/v1"])
def test_bad_payload(tmp_path, content):
    path = tmp_path / "bad.bvh"
    path.write_text(content)
    with pytest.raises(ValueError, match="payload"):
        load_bvh(path)


def test_unequal_rows_and_gaps(original):
    v = parse_channels("1 2\nbroken\n3 4", 3, 2)
    assert np.isnan(v[1]).all() and v[2, 0] == 3
    with pytest.raises(ValueError):
        parse_channels("1 2\n3 4", 3, 2)
    m = original.select(np.r_[0:145, 146:360])
    f = features(m)
    assert np.isnan(f["residual"][145:147]).all()
    assert quality_scan(f, "A0")["events"][0]["start"] == 145
    assert list(m.pieces()) == [(0, 145), (145, 359)]
    assert list(ranges([True, True, True], time=[0, 1, 5], dt=1)) == [(0, 2), (2, 3)]
    assert count([(0, 3), (2, 6), (7, 8)]) == 7
    assert union([(0, 2), (2, 4)]) == [(0, 4)]


@pytest.mark.parametrize("kind", FAULTS)
def test_single_injection_preserves_parent_and_clock(clean, kind):
    saved = clean.xyz.copy()
    m, t = inject(clean, kind, 123, start=95)
    assert t["start"] == 95
    assert t["affected_end"] >= t["end"]
    assert t["seconds"] == pytest.approx(t["samples"] * m.dt)
    assert m.sha256 == clean.sha256 and m.raw is None
    np.testing.assert_equal(clean.xyz, saved)
    a = quality_scan(features(m), "A4sim")
    if kind in ("pulse", "step", "drop1", "drop3", "drop6", "wrist", "knee"):
        assert any(e["start"] == 95 and e["end"] == t["end"] for e in a["events"])
    if kind.startswith("freeze"):
        assert any(e["reason"] == "freeze_catchup" for e in a["events"])


def test_adaptive_fit_separation(clean):
    f = features(clean)
    with pytest.raises(ValueError):
        calibration_row("test", "id", f)
    r = calibration_row("calibration", "id", f)
    assert not fit_calibration([r] * 3)
    cal = fit_calibration([dict(r, parent=str(i)) for i in range(3)])
    assert quality_scan(f, "A2", calibration=cal)["adaptive_active"]
    assert not quality_scan(f, "A3", calibration=cal)["adaptive_active"]
    assert not quality_scan(f, "A4", calibration={})["adaptive_active"]


def test_static_and_repetition_are_not_faults(still):
    a = quality_scan(features(still), "A4sim")
    assert all(e["reason"] == "repetition_only" for e in a["events"])
    assert not a["mask"].any()


def test_metrics_match_once_and_no_label_fabrication():
    t = dict(start=10, end=11, peak=10, matching="peak")
    p = dict(start=13, end=14, peak=13)
    assert len(match_events([t, t], [p], 0.01)) == 1
    assert not match_events([t], [p], 0.01, tolerance=0.02)
    assert not match_events([dict(t, matching="iou")], [p], 0.01)
    m = event_metrics([t], [t], (0, 100), 0.01, (2, 3))
    assert m["normal_lost_s"] == pytest.approx(0.05) and m["missed_s"] == 0
    out = routing_metrics([None, None], ["unassessed", "flat"], 0.1)
    assert out["R"] is None and out["F"] is None and out["pollution"] is None and out["U"] == 0.5


def test_height_hints_are_diagnostic_and_translation_invariant(still):
    f = features(still)
    f["height"][:] = 0.03
    f["height"][40:52] = 0.52
    f["height"][60:65] = -0.1
    f["hip"][90:105, 2] = 0.35
    a = quality_scan(f)
    assert not a["mask"].any()
    assert {e["part"] for e in a["hints"]} == {"feet", "pelvis"}
    assert len(a["hints"]) == 3 and not a["events"]
    f["hip"][:, 2] += 100
    f["height"] += 100
    b = quality_scan(f)
    assert [e["start"] for e in b["hints"]] == [40, 60, 90]
    assert np.allclose([e["offset_m"] for e in a["hints"]], [e["offset_m"] for e in b["hints"]])
    assert quality_scan(f, "A0")["hints"] == []


def test_synchronized_leg_swing_is_not_an_isolated_flip(still):
    from motionclean.quality_scan import Thresholds

    with pytest.raises(ValueError):
        Thresholds(jump_m=-1)
    # Same peak per-joint speed. The coordinated control is never a confirmed corrupt cut.
    joints = [i for i in still.human if still.names[i].startswith("Left") and still.nodes[i].channels]
    assert len(joints) >= 2
    still.local[70, joints[0]] = Rotation.from_euler("x", 2.3).as_quat()
    assert quality_scan(features(still))["mask"][70] == 2
    still.local[70, joints[1]] = Rotation.from_euler("x", 1.9).as_quat()
    assert quality_scan(features(still))["mask"][70] == 1
