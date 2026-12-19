from motionclean.ablate import experiment
from motionclean.controls import dependency, synthetic_controls
from motionclean.core import read, rows
from motionclean.inventory import inventory
from motionclean.pipeline import scan


def test_controls_reject_arbitrary_loads():
    r = {x["case"]: x for x in synthetic_controls()}
    assert len(r) == 9
    assert (
        r["hand_ground"]["known_contact_residual"]
        < 1e-6
        < r["hand_ground"]["incomplete_contact_residual"]
    )
    assert r["traction"]["joint_phase_max"] < 1e-5
    assert r["contact_without_load"]["result"] == "compatible"
    assert dependency([0.2], [0], [0.2], trusted=False, duration_s=1) == "uncertain"
    assert dependency([0.2], [0], [0.001], trusted=True, duration_s=1) == "uncertain"


def test_no_heldout_tuning(tmp_path, fixture_path):
    run = tmp_path / "run"
    out = run / "exp"
    inventory("synthetic", fixture_path.parent, run)
    scan(fixture_path.parent, run, "initial")
    experiment(run, fixture_path.parent, "initial", out)
    report = read(out / "summary.json")
    assert report["injections"] == 11 and report["held_out_used_for_selection"] == 0
    assert len(list(rows(out / "B_paired.jsonl"))) == 15
    assert all(r["R"] is None and r["F"] is None for r in rows(out / "B_paired.jsonl"))
    assert len(list(rows(out / "B_sensitivity.jsonl"))) == 8


def test_disputed_execution_includes_context_but_respects_a():
    import numpy as np

    from motionclean.ablate import execution_mask, interaction_effects

    f = dict(
        frame=np.arange(30), time=np.arange(30) / 100, span=np.r_[np.zeros(14), -1, np.ones(15)], dt=0.01
    )
    mask = execution_mask(f, f["frame"] == 13, 0.05)
    assert np.array_equal(np.flatnonzero(mask), np.arange(8, 14))
    g = np.array([0, 1, 1, 1, 0, 1])
    d = np.array([0, 2, 1, 2, 1, 1])
    v = np.array([0, 1, 2, 2, 2, 1])
    combined = np.array([0, 2, 2, 2, 2, 2])
    effects = interaction_effects(g, d, v, combined, 0.1)
    assert all(t == 0.1 for t in effects.values())


def test_route_checks_same_candidate_risks_as_exports():
    import numpy as np

    from motionclean.ablate import _decision, execution_mask
    from motionclean.build_views import flat_mask

    n = 9
    data = dict(
        frame=np.arange(n),
        time=np.arange(n) * 0.01,
        dt=0.01,
        span=np.arange(n) // 3,
        quality=np.zeros(n, int),
        support=np.full(n, 2),
        terrain=np.ones(n, int),
        interaction_bits=np.zeros(n, int),
        plane=np.zeros(n),
        asset_review=np.arange(n) == 1,
        policy_review=np.arange(n) == 2,
        interaction_observed=np.arange(n) >= 3,
    )
    data["support"][3] = 0
    data["terrain"][4] = 0
    data["plane"][5] = np.nan
    data["interaction_bits"][6] = 1
    r = _decision(data, data["quality"])
    assert r.tolist() == [
        "flat",
        "review",
        "review",
        "unassessed",
        "review",
        "review",
        "reject",
        "flat",
        "flat",
    ]
    assert np.array_equal(r == "flat", flat_mask(data))
    # Span numbers can change even when the quality mask has no invalid pose.
    assert np.flatnonzero(execution_mask(data, data["frame"] == 2, 0.15)).tolist() == [0, 1, 2]


def test_warm_diagnostic_projects_cold_compute_by_verified_module(tmp_path, fixture_path):
    from motionclean.ablate import cost_lineage, module_costs
    from motionclean.scene_scan import SceneConfig

    root = fixture_path.parent
    run = tmp_path / "run"
    (meta,) = inventory("synthetic", root, run)
    scan(root, run, "full")
    scan(root, run, "warm", previous="full")
    scan(root, run, "new_mu", previous="warm", config=SceneConfig(friction=0.35))
    costs, inputs = module_costs(cost_lineage(run / "scans/new_mu"), meta["id"], meta["sha256"])
    assert inputs == {"centroidal": "full", "D": "new_mu", "V": "full"}
    assert all(v > 0 for v in costs.values())
    experiment(run, root, "new_mu", run / "exp")
    arms = {(r["variant"], r["schedule"]): r for r in rows(run / "exp/B_paired.jsonl")}
    assert arms["G+D+V", "off"]["projected_extra_s"] == 0
    assert arms["G+D+V", "all"]["projected_extra_s"] > 0
    assert arms["G+D+V", "all"]["projected_sources"] == inputs
    assert arms["G+D+V", "disputed"]["projected_extra_s"] <= arms["G+D+V", "all"]["projected_extra_s"]
    assert read(run / "scans/new_mu/summary.json")["module_s"]["V"] == 0
