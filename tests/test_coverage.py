"""Coverage checks use generated inputs only. No blind records or measured labels."""

import json
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motionclean.core import encode
from motionclean.coverage import Coverage, extract, fit_grid, sample_comparison
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import scene_scan


def _record(case="stairs", fps=60, key=None, split="development", family=None):
    m = control_motion(case, fps)
    uid = key or case
    meta = dict(m.metadata(), id=uid, take=uid, parent_take=uid, split=split, family=family or case)
    b, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    x = extract(m, b)
    return meta, x, x["valid"]


def _row(stats, view, metric="position", part="wrists", bins=64, weight="seconds", split="development"):
    return next(
        r
        for r in stats.rows()
        if r["split"] == split
        and r["view"] == view
        and r["metric"] == metric
        and r["part"] == part
        and (bins is None or r["bins"] == bins)
        and r["weight"] == weight
    )


def test_pelvis_axes_and_object_free_cache_roundtrip():
    m = control_motion("static", 30)
    b, _ = scene_scan(m, np.zeros(len(m.time), np.int8))
    x = extract(m, b)
    assert x["parts"].tolist() == ["left_wrist", "right_wrist", "left_ankle", "right_ankle"]
    # Forward, left, up. World +X is right on the synthetic skeleton.
    np.testing.assert_allclose(
        x["position"][0],
        [[0, 0.24, -0.05], [0, -0.24, -0.05], [0, 0.125, -0.86], [0, -0.125, -0.86]],
        atol=1e-12,
    )
    assert np.all(x["velocity"][1:-1] == 0) and np.all(x["acceleration"][1:-1] == 0)
    assert np.isnan(x["velocity"][[0, -1]]).all()
    assert not x["transition_observed"][0]
    buf = BytesIO()
    np.savez_compressed(buf, **x)
    buf.seek(0)
    with np.load(buf, allow_pickle=False) as data:
        for k, v in x.items():
            np.testing.assert_equal(data[k], v)
    with pytest.raises(ValueError, match="timelines"):
        extract(m, {**b, "time": b["time"] + 0.1})


def test_rigid_body_translation_and_time_varying_rotation_do_not_create_motion():
    m = control_motion("static", 60)
    b, _ = scene_scan(m, np.zeros(len(m.time), np.int8))
    angles = np.column_stack((m.time, m.time**2, np.sin(m.time)))
    rot = Rotation.from_euler("xyz", angles).as_matrix()
    moved = replace(
        m,
        xyz=m.xyz @ rot.transpose(0, 2, 1) + angles[:, None, :],
        world=rot[:, None] @ m.world,
        raw=None,
    )
    base = extract(m, b)
    actual = extract(moved, b)
    for field in ("position", "velocity", "acceleration"):
        np.testing.assert_allclose(actual[field], base[field], atol=1e-8, equal_nan=True)


def test_unequal_time_three_point_derivatives_and_cuts():
    m = control_motion("static", 60)
    t = m.time.copy()
    t[1::2] += 0.1 * m.dt
    p = m.xyz.copy()
    wrist = m.names.index("LeftHand")
    p[:, wrist, 1] += 0.4 * t**2 + 0.5 * t
    p[180:, wrist, 1] += 9
    m = replace(m, time=t, xyz=p, clock="measured")
    q = np.zeros(len(t), np.int8)
    q[80] = 2
    b, _ = scene_scan(m, q, cut_edges=[180])
    f = extract(m, b)
    bad = [0, 79, 80, 81, 179, 180, len(t) - 1]
    ok = np.ones(len(t), bool)
    ok[bad] = False
    assert np.isnan(f["velocity"][bad]).all() and np.isnan(f["acceleration"][bad]).all()
    np.testing.assert_allclose(f["velocity"][ok, 0, 0], 0.8 * t[ok] + 0.5, atol=1e-8)
    np.testing.assert_allclose(f["acceleration"][ok, 0, 0], 0.8, atol=1e-8)
    assert np.isfinite(f["position"][80]).all()  # raw pose remains in the original denominator
    assert f["phase"][80] == -1 and not f["transition_observed"][180]
    for a, z in ((0, 80), (81, 180), (180, len(t))):
        take = m.select(slice(a, z))
        other, _ = scene_scan(take, np.zeros(z - a, np.int8))
        side = extract(take, other)
        for field in (
            "position",
            "velocity",
            "acceleration",
            "phase",
            "transition",
            "transition_observed",
        ):
            np.testing.assert_equal(f[field][a:z], side[field])


def test_explicit_missing_frame_breaks_stencil_and_phase():
    m = control_motion("static", 30).select(np.r_[0:80, 81:180])
    b, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    f = extract(m, b)
    assert f["cut_edges"][80]
    assert np.isnan(f["velocity"][79:81]).all()
    assert f["transition"][80] == -1


def test_contact_directions_and_selection_do_not_join_across_removed_samples():
    m = control_motion("static", 30)
    b, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    foot = b["kinds"] == "foot"
    left = foot & (b["sides"] == "Left")
    right = foot & (b["sides"] == "Right")
    b["grounded"][:] = False
    b["grounded"][20:60, left] = True
    b["grounded"][60:80, right] = True
    b["grounded"][80:100, foot] = True
    b["terrain"][110] = 0
    x = extract(m, b)
    np.testing.assert_equal(x["phase"][[18, 21, 61, 85, 102, 110]], [0, 1, 2, 3, 0, -1])
    np.testing.assert_equal(x["transition"][[20, 60, 80, 100]], [1, 6, 11, 12])
    assert not x["transition_observed"][110:112].any()
    meta, _, valid = _record("static", 30)
    table = Coverage(fit_grid([(meta, x, valid)]))
    selected = valid.copy()
    selected[59] = False
    table.add(meta, x, {"all": valid, "cut": valid, "missing": selected}, cuts={"cut": [60]})
    for view in ("cut", "missing"):
        r = _row(table, view, "transition", "feet", 16, "frames")
        assert r["reference_weight"] == 4 and r["selected_weight"] == 3
        assert r["spatial_coverage"] == pytest.approx(0.75)
    speed = _row(table, "cut", "speed", "ankles", 32, "frames")
    assert speed["reference_weight"] - speed["selected_weight"] == 4
    assert speed["selected_guard"] == speed["reference_guard"] + 4
    assert _row(table, "cut")["overlap"] == pytest.approx(1)


def test_two_rates_equal_time_and_distinct_frame_weighting():
    # Disjoint source supports with equal duration but a 4:1 frame ratio.
    slow = _record("static", 30, "slow")
    fast = _record("static", 120, "fast")
    fast[1]["position"][:, :, 0] += 0.50
    records = [slow, fast]
    grid = fit_grid(records)
    table = Coverage(json.loads(encode(grid)))
    for meta, x, valid in records:
        view = valid & (meta["id"] == "slow")
        table.add(meta, x, {"slow": view, "all": valid, "empty": ~valid})
    for weight, expected in (("seconds", 0.5), ("frames", 0.2)):
        r = _row(table, "slow", weight=weight)
        assert r["reference_s"] == 12 and r["selected_s"] == 6
        assert r["reference_cells"] == 4 and r["selected_cells"] == 2
        assert r["spatial_coverage"] == pytest.approx(0.5)
        assert r["mass_coverage"] == pytest.approx(expected)
        assert r["overlap"] == pytest.approx(expected)
        assert r["reference_outside"] == 0
        empty = _row(table, "empty", weight=weight)
        assert empty["mass_coverage"] == 0 and empty["overlap"] is None
    assert _row(table, "all", part="left_wrist", bins=16)["reference_cells"] == 2
    assert _row(table, "all", part="right_ankle", bins=8)["reference_cells"] == 2
    for r in table.rows():
        if r["view"] == "all" and r["reference_cells"] > 0:
            assert r["spatial_coverage"] == pytest.approx(1)
            assert r["mass_coverage"] == pytest.approx(1)
            assert r["overlap"] == pytest.approx(1)


def test_occupancy_mass_and_overlap_are_distinct():
    meta, x, valid = _record("static", 30)
    n = len(valid)
    x["position"][n // 3 :, :, 0] += 0.3
    # Both cells occur in the view, with the reference proportions reversed.
    keep = np.arange(n) < n // 2
    grid = fit_grid([(meta, x, valid)])
    table = Coverage(grid)
    table.add(meta, x, {"view": keep})
    r = _row(table, "view")
    assert r["spatial_coverage"] == 1 and r["mass_coverage"] == 1
    assert r["overlap"] == pytest.approx(2 / 3)


def test_calibration_overflow_counted_without_moving_grid():
    dev = _record("static", 30)
    meta, x, valid = _record("slide", 30, split="calibration")
    x["position"][:90, :, 0] += 2
    grid = fit_grid([dev])
    frozen = encode(grid)
    table = Coverage(grid)
    table.add(meta, x, {"all": valid, "outside": np.arange(len(valid)) < 90})
    assert encode(grid) == frozen
    r = _row(table, "all", split="calibration")
    assert r["reference_outside"] == pytest.approx(6)
    assert r["selected_outside"] == pytest.approx(6)
    assert r["mass_coverage"] == 1 and r["overlap"] == 1
    assert r["mass_lower_bound"] == pytest.approx(0.5)
    assert r["overlap_lower_bound"] == pytest.approx(0.5)
    o = _row(table, "outside", split="calibration")
    assert o["selected_cells"] == 0 and o["overlap"] is None and o["mass_coverage"] == 0


def test_groups_tail_and_unknown_family_are_distinct():
    cases = [
        _record(case, 30, key=case, family="common" if i < 3 else "rare" if i == 3 else "unspecified")
        for i, case in enumerate(("static", "slide", "stairs", "jump_up", "push"))
    ]
    grid = fit_grid(cases)
    assert grid["tail_families"] == ["rare"] and grid["family_parents"] == {"common": 3, "rare": 1}
    s = Coverage(grid)
    for meta, x, valid in cases:
        s.add(meta, x, {"selected": valid & (meta["family"] != "rare")})
    family = _row(s, "selected", "family", "all", None)
    assert family["spatial_coverage"] == pytest.approx(0.5)
    assert family["mass_coverage"] == pytest.approx(21 / 27)
    assert _row(s, "selected", "tail_family", "all", None)["mass_coverage"] == 0
    d = {r["family"]: r for r in s.family_rows()}
    assert d["rare"]["tail"] and not d["unspecified"]["known"]
    assert d["common"]["reference_parents"] == 3
    assert d["common"]["parent_coverage"] == 1
    assert d["rare"]["retained_s_fraction"] == 0
    encode(s.rows())
    encode(s.family_rows())


def test_split_and_cache_guardrails():
    meta, x, valid = _record("static", 30)
    g = fit_grid([(meta, x, valid)])
    with pytest.raises(ValueError, match="development"):
        fit_grid([(dict(meta, split="calibration"), x, valid)])
    with pytest.raises(ValueError, match="blind"):
        Coverage(g).add(dict(meta, split="test"), x, {"full": valid})
    for edit in (dict(parent_take="mirror"), dict()):
        with pytest.raises(ValueError, match="parent"):
            Coverage(g).add(dict(meta, split="calibration", **edit), x, {"full": valid})
    with pytest.raises(ValueError, match="stale"):
        Coverage(g).add(dict(meta, sha256="bad"), x, {"full": valid})
    with pytest.raises(ValueError, match="boolean"):
        Coverage(g).add(meta, x, {"partial": np.array([True])})
    s = Coverage(g)
    s.add(meta, x, {"selected": valid})
    with pytest.raises(ValueError, match="duplicate"):
        s.add(meta, x, {"selected": valid})


def _search_inputs(cases):
    for meta, x, valid in cases:
        yield meta, x, valid, None


def test_sampling_matches_independent_mask_replay_and_is_reproducible():
    cases = [
        _record(case, 30)
        for case in ("stairs", "squat_reach", "jump_up", "static", "slide", "push", "ground_hands")
    ]
    grid = fit_grid(cases)
    options = dict(budget_s=21, searches=2, random_trials=4, iterations=35, seed=113)
    r = sample_comparison(grid, _search_inputs(cases), **options)
    assert r["same_reference_as_grid"] and r["status"] == "passed"
    assert len(r["runs"]) == 8 and set(r["best"]) == {"document", "extended"}
    assert encode(r) == encode(sample_comparison(grid, _search_inputs(cases), **options))
    for run in r["runs"]:
        assert abs(run["seconds"] - 21) < 0.5 and run["matched"]
        assert len(set(c["parent_take"] for c in run["selection"])) == run["segments"]
        assert sum(c["seconds"] for c in run["selection"]) == pytest.approx(run["seconds"])
    for method, winner in r["best"].items():
        s = Coverage(grid)
        for meta, x, valid in cases:
            selected = np.zeros_like(valid)
            for clip in winner["selection"]:
                if clip["id"] == meta["id"]:
                    selected |= (x["frame"] >= clip["start"]) & (x["frame"] < clip["end"])
            s.add(meta, x, {"chosen": selected})
        comparison = {
            (row["metric"], row["part"], row["bins"]): row
            for row in r["comparisons"]
            if row["method"] == method
        }
        for row in s.rows():
            if row["weight"] != "seconds" or not row["reference_cells"]:
                continue
            other = comparison[row["metric"], row["part"], row["bins"]]
            for k in ("spatial_coverage", "mass_coverage", "overlap"):
                if row[k] is None:
                    assert other[k] is None
                else:
                    assert other[k] == pytest.approx(row[k], abs=1e-10)


def test_sampling_keeps_whole_runs_and_duplicate_exclusions_are_transitive():
    a = _record("static", 30, "a")
    b = _record("slide", 30, "b")
    c = _record("slide", 30, "copy")
    d = _record("ground_hands", 30, "unrelated")
    # Same parent links a + b, identical file links b + copy.
    b[0]["parent_take"] = "a"
    cases = [a, b, c, d]
    grid = fit_grid(cases)

    def records():
        for meta, x, valid in cases:
            yield meta, x, valid, [90]

    options = dict(budget_s=6, searches=1, random_trials=2, iterations=8)
    result = sample_comparison(grid, records(), **options)
    assert result["groups"] == 2 and result["candidates"] == 8
    assert result["maximum_s"] == pytest.approx(6)
    for run in result["runs"]:
        assert run["segments"] == 2
        assert "unrelated" in {c["id"] for c in run["selection"]}
        for clip in run["selection"]:
            assert (clip["start"], clip["end"]) in {(0, 90), (90, 180)}
    blocked = sample_comparison(grid, records(), exclude=["a"], **options)
    assert blocked["excluded_segments"] == 6 and blocked["groups"] == 1
    assert blocked["status"] == "insufficient_eligible_duration"
    assert blocked["maximum_s"] == pytest.approx(3)
    assert not blocked["best"] and not blocked["runs"]


def test_sampling_budget_failures_and_reference_mismatch_remain_visible():
    meta, x, valid = _record("static", 30)
    grid = fit_grid([(meta, x, valid)])
    args = dict(budget_s=4, iterations=6, searches=1, random_trials=2)
    r = sample_comparison(grid, [(meta, x, valid, None)], **args)
    assert r["status"] == "no_budget_match" and not r["comparisons"]
    assert all(run["delta_s"] == 2 and not run["matched"] for run in r["runs"])
    empty = sample_comparison(grid, [(meta, x, ~valid, None)], **args)
    assert empty["status"] == "empty_candidates"
    stale = {**x, "velocity": x["velocity"] + 1}
    mismatch = sample_comparison(grid, [(meta, stale, valid, None)], **args)
    assert mismatch["status"] == "reference_mismatch" and not mismatch["best"]
    with pytest.raises(ValueError, match="development"):
        sample_comparison(grid, [(dict(meta, split="calibration"), x, valid, None)], **args)
    with pytest.raises(ValueError, match="budget"):
        sample_comparison(grid, [], budget_s=0)
    encode(r)


def test_sampling_missing_contact_transitions_do_not_become_an_observed_zero_overlap():
    moving = _record("stairs", 30)
    still = _record("static", 30)
    grid = fit_grid([moving, still])
    r = sample_comparison(
        grid,
        [(moving[0], moving[1], ~moving[2], None), (*still, None)],
        budget_s=6,
        iterations=3,
        random_trials=2,
        searches=1,
    )
    rows = [v for v in r["comparisons"] if v["metric"] == "transition"]
    assert len(rows) == 3
    assert all(
        v["mass_coverage"] == 0 and v["overlap"] is None and v["overlap_trials"] == 0 for v in rows
    )
    encode(r)


def test_twenty_fragmented_views_conserve_exposure_for_every_metric():
    rng = np.random.default_rng(6)
    cases = [
        _record(case, 60, family="common" if i < 3 else "unspecified" if i == 4 else case)
        for i, case in enumerate(
            (
                "stairs",
                "squat_reach",
                "rear_seat",
                "push",
                "slide",
                "ballistic",
                "alternating_lift",
                "tangential",
                "wall",
            )
        )
    ]
    grid = fit_grid(cases)
    stats = Coverage(grid)
    for meta, x, valid in cases:
        gap = rng.integers(0, 8, len(valid))
        edges = rng.uniform(size=len(valid)) < 0.07
        views = {str(i): gap != i % 8 for i in range(20)}
        stats.add(meta, x, views, reference=valid, cuts={v: edges for v in views})
    rows = stats.rows()
    assert len(rows) == 840 and all(r.keys() == rows[0].keys() for r in rows)
    for row in rows:
        multiplicity = 2 if row["part"] in ("wrists", "ankles") else 1
        for prefix in ("reference", "selected"):
            exposure = sum(
                row[prefix + "_" + key]
                for key in ("weight", "outside", "guard", "missing", "steady", "not_applicable")
            )
            duration = row[prefix + ("_s" if row["weight"] == "seconds" else "_frames")]
            assert exposure == pytest.approx(multiplicity * duration)
        for key in (
            "spatial_coverage",
            "mass_coverage",
            "overlap",
            "mass_lower_bound",
            "overlap_lower_bound",
        ):
            assert row[key] is None or 0 <= row[key] <= 1


def test_equal_pose_and_phase_histograms_do_not_erase_transition_direction():
    m = control_motion("static", 30)
    b, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    feet = b["kinds"] == "foot"
    records = []
    for start_side, end_side in (("Left", "Right"), ("Right", "Left")):
        b["grounded"][:] = False
        b["grounded"][:90, feet & (b["sides"] == start_side)] = True
        b["grounded"][90:, feet & (b["sides"] == end_side)] = True
        x = extract(m, b)
        meta = dict(m.metadata(), id=start_side, split="development", family="foot_change")
        records.append((meta, x, x["valid"]))
    stats = Coverage(fit_grid(records))
    for meta, x, valid in records:
        stats.add(meta, x, {"left_first": valid & (meta["id"] == "Left")})
    assert _row(stats, "left_first")["overlap"] == pytest.approx(1)
    assert _row(stats, "left_first", "phase", "feet", 4)["overlap"] == pytest.approx(1)
    changes = _row(stats, "left_first", "transition", "feet", 16)
    assert changes["reference_cells"] == 2 and changes["selected_cells"] == 1
    assert changes["overlap"] == pytest.approx(0.5)
