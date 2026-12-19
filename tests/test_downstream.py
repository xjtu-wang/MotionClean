from dataclasses import replace

import numpy as np
import pytest

from motionclean.core import read
from motionclean.inventory import inventory
from motionclean.pipeline import scan
from motionclean.policy import cohorts, commands, duration, paired_cluster, plan
from motionclean.robot_eval import (
    RobotConfig,
    align,
    attribute,
    common_interior,
    evaluate_track,
    missing,
)


def reference():
    cfg = RobotConfig("synthetic", "ref", "fixture", "args", "fixed", "meter", 1.0, "test")
    t = np.arange(20) * 0.01 + 0.25
    p = np.zeros((20, 2, 3))
    q = np.zeros((20, 2, 4))
    q[:, :, 3] = 1
    s = dict(frame=np.arange(25, 45), time=t, xyz=p.copy(), expected_target=p.copy())
    target = dict(
        kind="target",
        time=t,
        names=["a", "b"],
        xyz=p.copy(),
        quat=q,
        stance=np.ones((20, 2), bool),
        floor_z=np.zeros(20),
    )
    robot = dict(
        kind="robot_fk",
        time=t,
        names=["a", "b"],
        xyz=p.copy(),
        quat=-q,
        contact=np.ones((20, 2), bool),
        sole_z=np.full((20, 2), -0.01),
        q=np.full((20, 3), 0.7),
        qmin=np.zeros(3),
        qmax=np.full(3, 0.6),
        qd=np.zeros((20, 3)),
        vmax=np.ones(3),
        tau=np.ones((20, 3)),
        taumax=np.full(3, 0.5),
    )
    return cfg, s, target, robot


def test_time_alignment_and_synthetic_robot_only():
    cfg, s, t, r = reference()
    r["xyz"][8, 1, 0] = 0.06
    r["time"] = r["time"].copy()
    r["time"][10] += 0.004
    result = evaluate_track(s, t, r, cfg)
    assert result["paired_n"] == 19
    m = result["metrics"]
    assert m["position_m"]["worst_s"] == pytest.approx(0.33)
    assert m["position_m"]["n"] == 38
    assert m["orientation_deg"]["worst"] == 0
    assert m["stance_drift_m"]["worst"] == pytest.approx(0.06)
    assert m["penetration_m"]["median"] == 0.01
    assert m["joint_limit_rad"]["worst"] == pytest.approx(0.1)
    assert m["joint_torque_excess_Nm"]["worst"] == 0.5
    assert m["collision_depth_m"] is None
    assert missing(dict(id="test", sha256="xx"))["metrics"] is None
    with pytest.raises(ValueError):
        align([0, 0.2], [0, 0.001], 0.01)
    with pytest.raises(ValueError):
        evaluate_track(s, t, dict(r, kind="human_fk"), cfg)


def test_boundary_and_diagnosis():
    cfg, s, t, r = reference()
    cut = dict(r, xyz=r["xyz"].copy())
    cut["xyz"][0, 0, 2] = 1.0
    pair = common_interior(s, (t, r), (t, cut), cfg, cfg, 2)
    assert pair["common_interior"]["cut"]["metrics"]["position_m"]["worst"] == 0
    assert pair["boundary"]["cut"]["metrics"]["position_m"]["worst"] == 1.0
    with pytest.raises(ValueError):
        common_interior(s, (t, r), (t, cut), cfg, replace(cfg, scale=0.8), 2)
    assert attribute(True, False, False) == "axis_or_scale"
    assert attribute(True, True, False) == "morphology_or_solver"
    assert attribute(True, True, True, policy_ok=False) == "controller_or_termination"


def test_cohorts_equal_budget_and_cluster_inference():
    views = [
        dict(
            view=v,
            family="run",
            difficulty="fast",
            center_start=5,
            center_end=stop,
            dt=0.01,
            split="development",
        )
        for v, stop in zip(["minimum", "quality_pool", "b_only", "flat_candidate"], [120, 90, 108, 75])
    ]
    d, match = cohorts(views + [dict(views[0], split="test")], 44)
    assert match[0]["target_s"] == pytest.approx(0.7)
    for mode in ("equal_random", "matched"):
        assert all(abs(sum(map(duration, r)) - 0.7) < 0.01 for r in d[mode].values())
        assert all(r["split"] == "development" for v in d[mode].values() for r in v)
    simulated = [
        dict(arm=arm, seed=s, cluster=c, value=float(arm == "b") + 0.1 * s)
        for s in range(3)
        for c in ["u", "v"]
        for arm in ["a", "b"]
    ]
    rs = paired_cluster(simulated, "a", "b", "value")
    assert rs["delta"] == pytest.approx(1.0) and rs["status"] == "passed"
    assert paired_cluster(simulated[:-1], "a", "b", "value")["status"] == "insufficient_labels"


def test_downstream_does_not_invent_results(tmp_path, fixture_path):
    run = tmp_path / "fixture"
    inventory("synthetic", fixture_path.parent, run)
    scan(fixture_path.parent, run, "one")
    jobs = plan(run, "one", run / "plans", {})
    assert len(jobs) == 36
    assert all(r["status"] == "missing_data" and r["metrics"]["SR"] is None for r in jobs)
    assert not read(run / "plans/preflight.json")["training_launched"]
    assert len(commands({}, run, 1, tmp_path)) == 3


def test_triplet_render_uses_only_aligned_supplied_tracks(tmp_path):
    from motionclean.render import probe, triplet

    _, source, target, robot = reference()
    for i, track in enumerate((source, target, robot)):
        track.update(names=["a", "b"], parents=[-1, 0], root=0)
        track["xyz"][:, 1, 2] = 0.5 + i / 10
    out = tmp_path / "synthetic-triplet.mp4"
    triplet(source, target, robot, out)
    assert probe(out) == 20
    maps = read(out.with_suffix(".json"))
    assert maps["source_frames"] == list(range(25, 45))
    assert maps["robot_indices"] == maps["target_indices"] == list(range(20))
    with pytest.raises(ValueError):
        triplet(source, target, dict(robot, time=robot["time"] + 0.003), tmp_path / "invalid.mp4")
    with pytest.raises(ValueError):
        triplet(source, target, dict(robot, kind="human_fk"), tmp_path / "unsupported.mp4")


def test_robot_selection_reapplies_context_without_mutating_AB():
    from motionclean.policy import robot_increment

    v = dict(
        take="a",
        sha256="s",
        view="flat_candidate",
        split="development",
        start=50,
        end=150,
        center_start=53,
        center_end=146,
        t_start_s=0.5,
        t_end_s=1.5,
        dt=0.01,
        windows=dict(history=2, future=3, derivative=1),
        family="walk",
        difficulty="active",
    )
    row = dict(
        take="a",
        sha256="s",
        robot_sha256="r",
        parameters_sha256="cfg",
        initialization="default",
        target_convention="m",
        scale=1,
        start=63,
        end=81,
        decision="viable",
    )
    chosen = robot_increment([v], [row, dict(row, start=81, end=120, decision="unknown")], "r")
    assert (chosen[0]["center_start"], chosen[0]["center_end"]) == (66, 77)
    assert chosen[0]["t_start_s"] == pytest.approx(0.63)
    assert (v["start"], v["end"]) == (50, 150)
    with pytest.raises(ValueError, match="unpaired"):
        robot_increment([v], [dict(row, sha256="wrong")], "r")
    with pytest.raises(ValueError, match="drift"):
        robot_increment([v], [row, dict(row, scale=2)], "r")
    with pytest.raises(ValueError, match="overlapping"):
        robot_increment([v], [row, row], "r")
    views = [dict(v, view=name) for name in ("minimum", "quality_pool", "b_only", "flat_candidate")]
    tables, groups = cohorts(views, 25, chosen)
    assert "AB_robot" in tables["matched"] and groups[0]["target_s"] == pytest.approx(0.11)


def test_equal_pool_sampling_and_missing_hard_takes():
    views = [
        dict(
            view=v,
            parent_take=f"t{i}",
            split="development",
            family="walk",
            difficulty="slow",
            center_start=30,
            center_end=1234 if v != "flat_candidate" else 478,
            dt=0.01,
        )
        for v in ["minimum", "quality_pool", "b_only", "flat_candidate"]
        for i in range(4)
    ]
    pools, _ = cohorts(views, 45)
    for mode in ("equal_random", "matched"):

        def ids(arm):
            return [(r["parent_take"], r["center_start"], r["center_end"]) for r in pools[mode][arm]]

        assert ids("minimum") == ids("A") == ids("B")
    cells = [
        dict(arm=arm, seed=s, cluster=k, value=(0.5 if arm == "a" else (0.65 if k < 2 else 0.0)))
        for s in range(3)
        for k in range(3)
        for arm in ("a", "b")
    ]
    assert paired_cluster(cells, "a", "b", "value")["delta"] == pytest.approx(-1 / 15)
    for row in cells:
        if row["cluster"] == 2:
            row["value"] = None
    assert paired_cluster(cells, "a", "b", "value")["missing"] == 6
    assert (
        paired_cluster([r for r in cells if r["value"] is not None], "a", "b", "value", planned=cells)[
            "delta"
        ]
        is None
    )


def test_equal_finite_points_and_target_identity():
    cfg, s, t, r = reference()
    r["xyz"][9, 0, 0] = 0.07
    cut = dict(r, xyz=r["xyz"].copy())
    cut["xyz"][9, 0] = np.nan
    pair = common_interior(s, (t, r), (t, cut), cfg, cfg, 2)["common_interior"]
    assert pair["full"]["paired_points"] == pair["cut"]["paired_points"] == 31
    assert pair["coverage"]["full_only"] == 1 and pair["cut"]["status"] == "insufficient_labels"
    other = common_interior(
        s, (t, r), (dict(t, xyz=t["xyz"] + 0.5), dict(r, xyz=r["xyz"] + 0.5)), cfg, cfg, 2
    )["common_interior"]
    assert other["coverage"]["target_changed"] == 32 and other["full"]["paired_points"] == 0
    with pytest.raises(ValueError, match="names"):
        common_interior(s, (t, r), (dict(t, names=["x", "b"]), dict(r, names=["x", "b"])), cfg, cfg, 2)
