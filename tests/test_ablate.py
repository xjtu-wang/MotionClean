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
