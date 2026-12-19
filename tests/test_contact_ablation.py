"""All traces are generated, with no external datasets or inferred labels."""

from dataclasses import replace

import numpy as np
import pytest

from motionclean import contact_ablation as ca
from motionclean.core import digest, encode, read, rows
from motionclean.dynamics import G


def inspect(case, fps=60, setting="default", *, terrain="local"):
    trace = ca.make_trace(case, fps)
    cfg = replace(ca.SETTINGS[setting], terrain_mode=terrain)
    f = ca.infer(trace, cfg)
    return trace, f, list(ca.frame_rows(trace, f, cfg, setting))


@pytest.mark.parametrize("fps", ca.RATES)
def test_generated_coordinates_agree_with_independent_contact_schedule(fps):
    for case in ca.CASES:
        trace = ca.make_trace(case, fps)
        np.testing.assert_array_equal(trace.touching, np.isclose(trace.sites[:, :, 2], 0, atol=1e-12))
        assert np.all(trace.sites[:, :, 2] >= -1e-13)
        assert np.isfinite(trace.com).all()
        if "handoff" in case:
            assert trace.touching.any(1).all()
            np.testing.assert_allclose(trace.required_cop[:, 1], 0.04 * np.sign(0.6 - trace.time))
        if case in ("jump", "short_jump"):
            air = ~trace.touching.any(1)
            np.testing.assert_allclose(trace.acc[air, 2], -G)
            np.testing.assert_allclose(np.diff(trace.com[:, 2], n=2)[air[1:-1]] * fps**2, -G, atol=1e-10)


def test_reference_labels_and_angular_input_never_change_g():
    tr = ca.make_trace("jump", 60)
    changed = replace(
        tr,
        case="hidden",
        touching=~tr.touching,
        ldot=None,
        within_patch=None,
        required_cop=np.zeros_like(tr.required_cop),
    )
    cfg = ca.SETTINGS["default"]
    a, b = (ca.infer(t, cfg) for t in (tr, changed))
    for k in ("grounded", "plane", "speed", "active", "availability", "dynamic", "d_status"):
        np.testing.assert_equal(a[k], b[k])
    assert ca._markers(tr).sha256 == ca._markers(changed).sha256


@pytest.mark.parametrize(
    "case,cop,feasible",
    [
        ("rear_offset", -0.25, False),
        ("braking", 0.0, True),
        ("forward_start", -0.2, False),
        ("angular_balance", 0.0, True),
    ],
)
def test_planar_witness_and_force_only_loss_of_identifiability(case, cop, feasible):
    tr, f, r = inspect(case, 30)
    middle = r[len(r) // 2]
    np.testing.assert_allclose(middle["cop_xy_m"], [cop, 0.0], atol=1e-12)
    assert middle["force_only"]["known"]["exact_fit"]
    assert middle["force_only"]["known"]["moment"] is None
    assert middle["known_moment"]["expected_fit"] is feasible
    assert middle["known_moment"]["known"]["exact_fit"] is feasible
    assert middle["known_moment"]["delta"] == pytest.approx(0.0)
    assert (middle["strict_static"]["status"] == "paired") == (case == "rear_offset")
    for q in r:
        if q["observed"] == "observed":
            assert q["force_only"]["inferred"]["residual"] == pytest.approx(f["dynamic"][q["frame"]])
        assert q["known_moment"]["known"]["exact_fit"] is q["known_moment"]["expected_fit"]


def test_low_friction_and_yaw_are_independent_factors():
    _, _, records = inspect("angular_balance", 30, "low_friction")
    center = records[len(records) // 2]
    assert not center["known_moment"]["expected_fit"]
    assert not center["known_moment"]["known"]["exact_fit"]
    snapshots = []
    for case in ("aligned_limit", "rotated_limit"):
        _, _, records = inspect(case, 30)
        snapshots.append(records[len(records) // 2])
    circular = (0.735 - 0.60) / np.hypot(1, 0.6)
    for q in snapshots:
        assert q["force_only"]["known"]["residual"] == pytest.approx(circular, abs=1e-12)
        assert not q["known_moment"]["expected_fit"]
        assert q["known_moment"]["delta"] == pytest.approx(0.0)
    # Current eight-ray full wrench approximation can cross the threshold.
    # This is solver sensitivity, not contact error.
    assert not snapshots[0]["known_moment"]["known"]["conflict"]
    assert snapshots[1]["known_moment"]["known"]["conflict"]


def test_no_inertia_is_not_zero_moment_and_no_plane_is_not_free_flight():
    tr, _, r = inspect("unknown_inertia", 30)
    assert tr.ldot is None and tr.within_patch is None
    assert all(x["cop_xy_m"] is None for x in r)
    assert all(x["known_moment"] == x["strict_static"] == {"status": "unknown_inertia"} for x in r)
    assert any(x["force_only"]["status"] == "paired" for x in r)
    tr, f, r = inspect("no_plane", 30)
    errors = ca._site_errors(tr, f)
    assert errors["observed"] == 0 and errors["sites"]["foot"]["precision"] is None
    assert all(x["inferred"] is None and x["missing"] is None for x in r)
    assert all(x["force_only"]["known"]["residual"] == 1.0 for x in r)
    q = ca._mode_stats(r, "known_moment")
    assert q["known_n"] == q["unpaired_n"] == len(r)
    assert q["paired_n"] == 0 and q["conflict"]["flip_fraction"] is None
    assert q["mean_delta"] is None and q["status"] == {"no_plane": len(r)}


@pytest.mark.parametrize("fps", ca.RATES)
def test_global_plane_one_frame_gap_at_fast_transfer_and_no_gap_in_slow_control(fps):
    for case, count in (("fast_handoff", 1), ("slow_handoff", 0)):
        tr, f, r = inspect(case, fps, terrain="global")
        assert tr.touching.any(1).all()
        assert f["contact_gap"].sum() == count
        assert ca._site_errors(tr, f)["no_site_when_touching"] == count
        for mode in ("force_only", "known_moment"):
            s = ca._mode_stats(r, mode)
            assert s["known_vs_analytic"] == 0 and s["conflict"]["added"] == count
            assert s["conflict"]["lost"] == 0
            if count:
                k = round(0.6 * fps)
                assert r[k][mode]["delta"] == pytest.approx(1.0)
                assert r[k][mode]["inferred"]["status"] == "flight_check"
                assert r[k]["inferred"].size == 0


@pytest.mark.parametrize("case", ["jump", "short_jump"])
def test_impulses_are_anchored_to_script_and_not_scored_as_instantaneous(case):
    tr, f, r = inspect(case)
    for i in tr.events:
        assert all(r[i][mode] == {"status": "impulse_only"} for mode in ca.MODES)
    impacts = list(ca.impact_rows(tr, f, ca.SETTINGS["default"], "default"))
    assert len(impacts) == 4
    assert all(q["known"]["exact_fit"] and q["inferred"]["exact_fit"] for q in impacts)
    launch, land = tr.events
    for q in impacts:
        # Contact impulse plus gravity in the stance portion of the window.
        expected = G * ((land - launch) / tr.fps + q["duration_s"]) / 2
        assert q["required_normal_ns_per_kg"] == pytest.approx(expected, abs=1e-10)
        assert (
            q["start"] < q["frame"] < q["end"] and q["known_site_samples"] != q["inferred_site_samples"]
        )
    if case == "short_jump":
        flight = r[launch + 1 : land]
        assert all(len(x["known"]) == 0 and len(x["extra"]) > 0 for x in flight)
        assert all(x["known_moment"]["delta"] == pytest.approx(0.0) for x in flight)
    encode(impacts)


def test_height_tolerance_and_unavailable_denominator():
    for case in ("raised_palms", "ground_palms", "ground_knees"):
        tr, f, r = inspect(case, 30)
        _, _, tight = inspect(case, 30, "tight_height")
        s = ca._mode_stats(r, "known_moment")
        assert s["paired_n"] > 0 and s["known_vs_analytic"] == 0
        missed = s["paired_n"] if case == "raised_palms" else 0
        assert s["conflict"]["lost"] == missed
        assert ca._mode_stats(r, "force_only")["conflict"]["lost"] == 0
        assert ca._mode_stats(tight, "known_moment")["conflict"]["lost"] == 0
        assert ca._site_errors(tr, f)["sites"]["palm"]["extra"] == 2 * missed
    _, _, base = inspect("low_hover", 60, terrain="global")
    _, _, tight = inspect("low_hover", 60, "tight_height", terrain="global")
    assert ca._mode_stats(base, "force_only")["conflict"]["lost"] > 0
    stats = ca._mode_stats(tight, "force_only")
    assert stats["paired_n"] == 0 and stats["conflict"]["flip_fraction"] is None
    assert stats["status"] == {"unresolved_terrain": len(tight)}


def test_only_the_common_slide_contradicts_fixed_ground_work():
    for case in ("anchored_slide", "common_slide"):
        trace, f, r = inspect(case)
        assert np.all(trace.within_patch)
        assert np.all(f["grounded"][:, ca.FEET])
        assert ca._mode_stats(r, "known_moment")["known_vs_analytic"] == 0
        assert not ca._static_windows(trace).any()
        if case == "common_slide":
            alert = f["slide_review"]
            assert alert.any() and np.min(trace.work_min[alert]) > 0.019
        else:
            assert not f["slide_review"].any()
            assert np.max(trace.work_min) <= 0.0


def test_wrong_height_improves_only_if_independent_geometry_is_ignored():
    controls = list(ca._controls((30,)))
    ref = [q for q in controls if q["source"] == "controlled_substitution"]
    assert len(ref) == 10
    for q in ref:
        assert q["admitted"] == (q["case"] == "rear")
        if q["mode"] == "force_only":
            assert q["flat"] == q["gated"] == q["ungated"] == 0.0
        elif q["case"] == "rear":
            assert q["flat"] > 0.07 and q["gated"] < 1e-9
        else:
            assert q["flat"] == q["gated"] > 0.07
            if q["case"] == "wrong_height":
                assert q["ungated"] < 1e-9
            if q["case"] == "wrong_side":
                assert q["ungated"] > 0.07
    fk = [q for q in controls if q["source"] == "constructed_fk_static_geometry"]
    assert len(fk) == 2 and all(q["dynamic_truth"] is q["measured_load"] is None for q in fk)


def test_solver_failure_does_not_count_as_a_pass(monkeypatch):
    tr = ca.make_trace("standing", 30)
    cfg = ca.SETTINGS["default"]
    f = ca.infer(tr, cfg)
    base = ca.solve_frame

    def fail(com, acc, ldot, contacts, height):
        if ldot is not None:
            return dict(status="solver_failed", residual=None)
        return base(com, acc, ldot, contacts, height)

    monkeypatch.setattr(ca, "solve_frame", fail)
    r = list(ca.frame_rows(tr, f, cfg, "default"))
    s = ca._mode_stats(r, "known_moment")
    assert s["status"] == {"known_solver_failure": len(r)}
    assert s["known_n"] == s["paired_n"] == 0 and s["max_abs_delta"] is None
    assert ca._mode_stats(r, "force_only")["paired_n"] > 0
    encode(r)


def test_experiment_is_replayable_and_accounts_for_every_input(tmp_path):
    out = tmp_path / "diagnosis"
    options = dict(
        rates=(30,),
        cases=("jump", "unknown_inertia", "no_plane", "fast_handoff"),
        settings=("default", "tight_height"),
    )
    summary = ca.experiment(out, **options)
    assert read(out / "summary.json") == summary
    assert all(digest(out / k) == v for k, v in read(out / "checksums.json").items())
    assert len(list(rows(out / "impacts.jsonl"))) == 8
    records = list(rows(out / "paired.jsonl"))
    assert len(records) == 8
    n = sum(r["frames"] for r in records)
    assert len(list(rows(out / "frames.jsonl"))) == n
    assert summary["real_frames"] == summary["measured_load_frames"] == 0
    for r in records:
        assert sum(r["observability"].values()) == r["frames"]
        for mode in ca.MODES:
            z = r[mode]
            assert z["paired_n"] + z["unpaired_n"] == sum(z["status"].values()) == r["frames"]
        for s in r["sites"].values():
            assert s["proposed"] == s["matched"] + s["extra"]
            assert s["known"] == s["matched"] + s["missed"]
    with np.load(out / "traces" / "unknown_inertia-30.npz", allow_pickle=False) as x:
        assert "ldot_per_kg" not in x
        assert "default_grounded" in x and "tight_height_plane" in x
        assert all(x[k].dtype.kind != "O" for k in x.files)
    with pytest.raises(FileExistsError):
        ca.experiment(out, **options)
    with pytest.raises(ValueError, match="unsupported"):
        ca.experiment(out, rates=(30, 30))


def test_matched_sensitivity_distinguishes_lost_observations_from_corrected_flips():
    _, _, base = inspect("low_hover", 60)
    _, _, tight = inspect("low_hover", 60, "tight_height")
    change = ca._matched_settings(base, tight, "known_moment")
    assert (
        change["shared"] == change["gained"] == change["default_flips"] == change["variant_flips"] == 0
    )
    assert change["lost_default_flips"] > 0 and change["lost"] + change["neither"] == len(base)
    _, _, base = inspect("raised_palms", 30)
    _, _, tight = inspect("raised_palms", 30, "tight_height")
    change = ca._matched_settings(base, tight, "known_moment")
    assert change["default_flips"] == change["shared"] == change["changed_inferred"] > 0
    assert change["changed_known"] == change["lost"] == change["variant_flips"] == 0
    with pytest.raises(ValueError, match="unpaired"):
        ca._matched_settings(base, tight[::-1], "known_moment")


@pytest.mark.parametrize("fps", ca.RATES)
def test_local_handoff_requires_observable_return_to_ground(fps):
    # At opposite clip ends a foot is stationary 16 cm above the floor.
    # True contact is scripted on a flat surface but these observations alone
    # admit a split-level explanation. Preserve that loss in the denominator.
    for case, gap in (("fast_handoff", 1), ("slow_handoff", 0)):
        tr, f, r = inspect(case, fps)
        assert tr.touching.any(1).all()
        assert f["contact_gap"].sum() == gap
        assert f["mixed_support"].any()
        assert ca._site_errors(tr, f)["observed"] == 0
        for mode in ("force_only", "known_moment"):
            stats = ca._mode_stats(r, mode)
            assert stats["paired_n"] == 0 and stats["unpaired_n"] == len(tr.time)
            assert stats["status"] == {"unresolved_terrain": len(tr.time)}
            assert stats["conflict"]["flip_fraction"] is None


def test_local_hover_at_tight_tolerance_has_no_resolved_ground():
    _, f, tight = inspect("low_hover", 60, "tight_height")
    assert f["level_drift"].all() and not np.isfinite(f["plane"]).any()
    stats = ca._mode_stats(tight, "force_only")
    assert stats["paired_n"] == 0 and stats["status"] == {"no_plane": len(tight)}


def test_explicit_terrain_selection_roundtrips_on_synthetic_protocol(tmp_path):
    for key in ("global", "local"):
        out = tmp_path / key
        ca.experiment(out, rates=(30,), cases=("fast_handoff",), settings=("default",), terrain_mode=key)
        assert read(out / "protocol.json")["settings"]["default"]["terrain_mode"] == key
        entry = next(rows(out / "paired.jsonl"))
        assert entry["force_only"]["paired_n"] == (33 if key == "global" else 0)
