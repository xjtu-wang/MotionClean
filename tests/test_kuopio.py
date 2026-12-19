import numpy as np
import pytest
from openpyxl import Workbook

from motionclean.dynamics import G
from motionclean.kuopio import calibrate, clocks, match_force, participants, predict_markers, read_c3d


def test_invalid_trials_and_privacy(tmp_path):
    path = tmp_path / "info.xlsx"
    book = Workbook()
    book.active.append(["ID", "Age", "Invalid_trials", "Mass"])
    book.active.append([1, 49, "r_comf_01,l_slow_03", 65])
    book.active.append([18, 40, None, 50])
    book.save(path)
    assert participants(path) == {1: (65.0, {"r_comf_01", "l_slow_03"})}


def test_distinct_clocks():
    t, a = clocks(100, 1000, 35, 350, 13, 130)
    assert len(a) == 10 * len(t) and t[0] == a[0] == 0.35
    with pytest.raises(ValueError):
        clocks(100, 1000, 0, 1, 13, 130)


def sensor_control():
    t, a = clocks(100, 1000, 0, 0, 100, 1000)
    feet = np.zeros((100, 2, 2, 3))
    feet[:, 1, :, 0] = 0.8
    feet[:, 0, :, 2] = 0.20
    feet[25:75, 0, :, 2] = 0.02
    m = predict_markers(t, feet)
    static = np.zeros((1, len(a), 3))
    static[0, :, 2] = -70 * G
    e = dict(
        time=a,
        corners=np.array([[[-0.25, -0.25, 0], [0.25, -0.25, 0], [0.25, 0.25, 0], [-0.25, 0.25, 0]]]),
        force=static,
        cop=np.zeros((1, 1000, 3)),
    )
    return m, e


def test_covered_swing_weight_cop():
    pred, e = sensor_control()
    cal = calibrate(e, 70.0)
    with pytest.raises(ValueError, match="weight"):
        calibrate(e, 35.0)
    assert cal["sign"] == -1
    e["force"][0, :250] = 0
    e["force"][0, 750:] = 0
    e["cop"][0, 260:270, 0] = 0.4
    r = match_force(pred, e, cal)[0]
    assert r["cop_n"] == 490 and len(r["onset_error_s"]) == 1 and len(r["offset_error_s"]) == 1
    assert r["measured_vertical_N"]["p95"] == pytest.approx(70 * G)
    assert r["predicted_grf_error"] is None
    pred["center"][:, :, 0] = 3.0
    assert match_force(pred, e, cal)[0]["status"] == "insufficient_labels"


def test_unloaded_gate_and_wrong_orientation():
    pred, e = sensor_control()
    cal = calibrate(e, 70.0)
    assert match_force(pred, e, cal)[0]["status"] == "insufficient_labels"
    e["corners"] = e["corners"][:, :, [2, 1, 0]]
    with pytest.raises(ValueError, match="orientation"):
        calibrate(e, 70.0)


def test_real_ezc3d_file_api_rejects_missing_forces(tmp_path):
    import ezc3d

    path = tmp_path / "markers.c3d"
    c = ezc3d.c3d()
    c["parameters"]["POINT"]["RATE"]["value"] = [100.0]
    c["parameters"]["POINT"]["UNITS"]["value"] = ["mm"]
    c["parameters"]["POINT"]["LABELS"]["value"] = ["LHEE", "LTOE", "RHEE", "RTOE"]
    c["data"]["points"] = np.ones((3, 4, 10))
    c.write(str(path))
    with pytest.raises(ValueError, match="sample rates|measurements"):
        read_c3d(path)


def test_c3d_with_analog_plate_round_trip(tmp_path):
    import ezc3d

    c = ezc3d.c3d()
    p = c["parameters"]
    p["POINT"]["RATE"]["value"] = [100.0]
    p["POINT"]["UNITS"]["value"] = ["mm"]
    p["POINT"]["LABELS"]["value"] = ["LHEE", "LTOE", "RHEE", "RTOE"]
    c["data"]["points"] = np.ones((3, 4, 100)) * 50.0
    p["ANALOG"]["RATE"]["value"] = [1000.0]
    p["ANALOG"]["LABELS"]["value"] = ["Fx", "Fy", "Fz", "Mx", "My", "Mz"]
    p["ANALOG"]["UNITS"]["value"] = ["N"] * 3 + ["Nmm"] * 3
    c["data"]["analogs"] = np.zeros((1, 6, 1000))
    c["data"]["analogs"][0, 2, :] = -690
    f = p["FORCE_PLATFORM"]
    f["USED"]["value"] = np.array([1])
    f["TYPE"]["value"] = np.array([2])
    f["CORNERS"]["value"] = np.array(
        [[250.0, 250.0, 0], [-250.0, 250.0, 0], [-250.0, -250.0, 0], [250.0, -250.0, 0]]
    ).T[:, :, None]
    f["ORIGIN"]["value"] = np.array([[0.0], [0.0], [-39.0]])
    f["CHANNEL"]["value"] = np.arange(1, 7)[:, None]
    c.write(str(tmp_path / "analog.c3d"))
    m, e = read_c3d(str(tmp_path / "analog.c3d"))
    assert len(m["time"]) == 100 and e["force"].shape == (1, 1000, 3)
    assert calibrate(e, 70.0)["sign"] == -1
    np.testing.assert_allclose(m["feet"], 0.05)


def test_missing_second_foot_cannot_increase_coverage():
    pred, e = sensor_control()
    cal = calibrate(e, 70.0)
    e["force"][0, :250] = e["force"][0, 750:] = 0
    feet = np.repeat(pred["center"][:, :, None, :], 2, axis=2)
    feet[:, :, :, 1] = np.array([-0.105, 0.105])[:, None]
    feet[:, 0, :, 0] = -0.10
    feet[28:72, 1, :, 0] = 0.10
    feet[28:72, 1, :, 2] = 0.02
    before = match_force(predict_markers(pred["time"], feet), e, cal)[0]
    assert (before["covered_n"], before["cop_n"]) == (560, 60)
    feet[28:72, 1, 1] = np.nan
    after = match_force(predict_markers(pred["time"], feet), e, cal)[0]
    assert after["covered_n"] <= 560 and after["cop_n"] <= 60 and after["missing_marker_n"] >= 440
    pred["contact"][42:45, 0] = False
    out = match_force(pred, e, cal)[0]
    for name in ("onset", "offset"):
        assert out["event_counts"][name] == dict(predicted=2, reference=1, matched=1, missed=0, extra=1)


@pytest.mark.parametrize("offset", [0.0, 0.002])
def test_partial_foot_on_plate_veto(offset):
    pred, e = sensor_control()
    cal = calibrate(e, 70.0)
    e["force"][0, :250] = e["force"][0, 750:] = 0
    feet = pred["endpoints"]
    feet[:, 0, :, 0] = -0.10
    feet[28:72, 1, :, 0] = 0.10
    feet[28:72, 1, :, 1] = np.array([0.144, 0.354]) + offset
    feet[28:72, 1, :, 2] = 0.02
    r = match_force(predict_markers(pred["time"], feet), e, cal)[0]
    assert (r["covered_n"], r["cop_n"]) == (560, 60)
    assert r["opposite_segment_ambiguous_n"] == (440 if offset else 0)
