from dataclasses import replace

import numpy as np
import pytest

from motionclean.build_views import flat_mask
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig, classify, replay_dynamics, scene_scan
from motionclean.wrench_ablation import run_arms


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_unsampled_zero_contact_hole_must_not_imply_a_contact_or_ballistic_arc(fps):
    cfg = SceneConfig()
    strict = replace(cfg, verify_empty=True)
    m = control_motion("static", fps)
    if fps == 30:
        # Use the original rounded LAFAN1 frame clock (stride three).
        m = replace(m, dt=0.033333, time=m.frames * 0.033333)
    f, _ = scene_scan(m, np.zeros(len(m.frames)), cfg)
    ids = np.arange(len(m.frames))
    hidden = (ids >= 2 * fps) & (ids < 2 * fps + round(0.133 * fps))
    f["active"] = f["active"].copy()
    f["active"][hidden] = False
    old = dict(f, **replay_dynamics(f, cfg))
    old.update(classify(old, cfg, "fusion"))
    with pytest.raises(ValueError, match="schedule change"):
        classify(old, strict, "fusion")
    checked = dict(f, **replay_dynamics(f, strict))
    checked.update(classify(checked, strict, "fusion"))
    assert not checked["contact_gap"][hidden].any()
    assert not checked["flight"][hidden].any()
    # In the four-frame 30Hz gap only the third sample misses the switches.
    if fps == 30:
        assert np.flatnonzero(hidden & flat_mask(old)).tolist() == [62]
    assert (hidden & flat_mask(old)).any()
    assert not (hidden & flat_mask(checked)).any()
    assert np.all(checked["d_status"][hidden] == "flight_check")
    np.testing.assert_allclose(checked["dynamic"][hidden], 1, atol=1e-9)
    np.testing.assert_array_equal(checked["dynamic"][~hidden], old["dynamic"][~hidden])
    np.testing.assert_array_equal(flat_mask(old)[~hidden], flat_mask(checked)[~hidden])
    assert np.array_equal(classify(old, cfg, "G")["support"], classify(checked, strict, "G")["support"])


def test_all_no_contact_including_flight_get_solved_locally_only():
    m = control_motion("ballistic", 60)
    cfg = SceneConfig(verify_empty=True)
    f, _ = scene_scan(m, np.zeros(len(m.frames)), cfg, cut_edges=[75])
    f.update(classify(f, cfg, "fusion"))
    valid = f["derivative_ok"] & (f["span"] >= 0) & np.isfinite(f["plane"])
    focus = ~f["grounded"].any(1) & valid
    assert focus.any() and f["flight"].any()
    assert np.isfinite(f["dynamic"][focus]).all()
    assert not np.isfinite(f["dynamic"][~valid]).any()
    assert flat_mask(f)[f["flight"]].any()
    r = run_arms(m, f, cfg, priors=("reference",), sweep=False)
    assert np.array_equal(r.masks["reference", "toe", "source", "force"], flat_mask(f))


def test_reuse_resolves_empty_frames_in_both_caches(tmp_path, fixture_path):
    from motionclean.core import rows
    from motionclean.inventory import inventory, load_arrays
    from motionclean.pipeline import scan, verify_snapshot

    run = tmp_path / "x"
    root = fixture_path.parent
    inventory("synthetic", root, run)
    scan(root, run, "initial")
    cfg = SceneConfig(verify_empty=True)
    for tag, prev in (("recheck", "initial"), ("full", None)):
        out = scan(root, run, tag, config=cfg, previous=prev)
        assert out["status"] == {"passed": 1}
        verify_snapshot(run / "scans" / tag)
    reused, full = (run / "scans" / tag for tag in ("recheck", "full"))
    assert next(rows(reused / "results.jsonl"))["reused_geometry"]
    assert (reused / "views.jsonl").read_bytes() == (full / "views.jsonl").read_bytes()
    for pattern in ("*.b.npz", "*.b_only.npz"):
        path = next((reused / "cache").glob(pattern))
        d = load_arrays(path)
        g = load_arrays(full / "cache" / path.name)
        assert d["d_verify_empty"]
        for key in ("d_status", "dynamic", "support", "conflict", "cut_edges"):
            np.testing.assert_array_equal(d[key], g[key])


@pytest.mark.parametrize("ballistic", [True, False])
def test_additional_probe_cannot_override_earlier_review_in_one_way_mode(ballistic):
    from motionclean.scene_controls import _motion

    m = control_motion("static", 60)
    raw = m.raw.copy()
    x = np.clip((m.time - 2) / 0.4, 0, 1)
    raw[:, 2] += 0.5 * 9.81 * 0.4**2 * x * (1 - x) if ballistic else 0.075 * np.sin(np.pi * x) ** 2
    m = _motion(m, m.nodes, raw, 60)
    results = []
    for cfg in (
        SceneConfig(),
        SceneConfig(verify_empty=True),
        SceneConfig(verify_empty=True, guard_empty=True),
    ):
        f, _ = scene_scan(m, np.zeros(len(m.frames)), cfg)
        f.update(classify(f, cfg, "fusion"))
        results.append(flat_mask(f))
        if cfg.guard_empty:
            t = run_arms(m, f, cfg, priors=("reference",), sweep=False)
            np.testing.assert_array_equal(t.masks["reference", "toe", "source", "force"], results[-1])
    old, recheck, guard = results
    np.testing.assert_array_equal(guard, old & recheck)
    if ballistic:
        assert guard[124:141].all()
    else:
        assert not f["flight"].any()
        assert recheck[131:134].all()
        assert not guard[131:134].any()
        assert (f["dynamic"][131:134] < 0.14).all()


def test_guard_accounting_distinguishes_resolved_and_unknown_islands():
    from motionclean.empty_audit import guards, metrics

    base = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1], bool)
    source = np.array([1, 1, 0, 0, 1, 0, 0, 0, 1], bool)
    dense = np.array([1, 0, 1, 1, 0, 1, 1, 0, 1], bool)
    empty = np.array([1, 0, 1, 0, 1, 1, 1, 0, 1], bool)
    flight = np.array([0, 0, 0, 0, 0, 1, 1, 0, 0], bool)
    direct = np.where(empty, dense, source)
    y = guards(base, source, dense, direct, source & direct, empty, flight)
    assert y["guard"].sum() == 3 and y["dense_on_gain"].sum() == 3
    assert y["guard_dense_on_gain"].sum() == 2
    assert y["allow_new_flight"].sum() == 5
    data = {v["mode"]: v for v in metrics(y, base, empty & False, empty, flight, empty & False)}
    assert data["verify"]["vs_source_gain_no_arc"] == 1
    assert data["verify"]["vs_source_loss_no_arc"] == 1
    assert data["verify"]["vs_source_gain"] == 3
    assert data["source"]["gained_despite_dense"] == 1
    with pytest.raises(AssertionError):
        guards(base, source, dense, direct, source, empty, flight)


def test_shift_control_moves_all_or_only_rear_sites():
    from motionclean.foot_controls import heel_rock
    from motionclean.transfer_probe import impulse_rows

    m, _, _ = heel_rock(30, gap=0.003)
    cfg = SceneConfig(verify_empty=True)
    f, _ = scene_scan(m, np.zeros(len(m.frames)), cfg)
    log = []
    data = impulse_rows(m, f, cfg, abs(m.frames - 90) <= 1, (3,), shifts=log)
    assert len(log) == 16
    assert all(r["shared"] + r["lost"] == r["before"] == 3 for r in log)
    assert all(r["shared"] + r["gained"] == r["after"] for r in log)
    assert all(r["after"] == 0 for r in log if r["shifted"] == "all")
    assert log[0]["after"] == data[2]["within20"]
