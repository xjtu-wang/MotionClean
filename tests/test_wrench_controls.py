import numpy as np
import pytest

from motionclean.build_views import flat_mask
from motionclean.foot_controls import heel_rock
from motionclean.pendulum import pendulum, rows
from motionclean.scene_scan import SceneConfig, classify, scene_scan
from motionclean.wrench_ablation import run_arms
from motionclean.wrench_controls import _control, cadence_row, control_cases


def test_fixed_point_reaction_beats_wrong_zero_on_rigid_pendulum():
    data = list(rows(2))
    assert len(data) == 18
    for fps in (30, 60, 120):
        m, t, c, a, lrate, inertia, height = pendulum(fps)
        assert inertia > 0 and height > 1
        assert np.isfinite(lrate).all() and np.max(abs(lrate)) > 0.10
        x = next(
            r for r in data if r["fps"] == fps and r["filter"] == "reference" and r["noise_mm"] == 0
        )
        assert x["max_mm"] < 1 and x["known_wrong_zero_max_mm"] > 20 and x["required_mu"] < 0.6


def test_fixed_and_densified_partition_of_all_added_and_lost_samples():
    m, core, z = heel_rock(30, gap=0.003)
    f, _ = scene_scan(m, np.zeros(len(m.frames)))
    f.update(classify(f, SceneConfig(), "fusion"))
    y = flat_mask(f)
    trial = run_arms(m, f, SceneConfig(), sweep=False)
    for k in ("heel", "screened"):
        r = cadence_row(trial, f, k)
        assert r["added_same_time"] + r["added_new_skip"] + r["added_reprobe"] == r["added"]
        for name in ("added", "lost"):
            assert sum(v for key, v in r.items() if key.startswith(name + "_dense_")) == r[name]
        assert r["reference_len60"] <= y.sum()


@pytest.mark.parametrize(
    "case",
    [
        ("step", 30, True, 0.08, False),
        ("slope", 30, 0.02, True),
        ("rock", 30, 0.12, 8.0, 12, True),
        ("rear_seat", 30),
        ("squat", 30),
    ],
)
def test_synthetic_evaluation_tracks_original_and_interior(case):
    assert case in list(control_cases())
    points, mid = _control(case)
    assert len(points) == 40
    for row in points:
        assert row["kept"] == row["original"] + row["gained"] - row["lost"]
        assert row["core_kept"] == row["core_original"] + row["core_gained"] - row["core_lost"]
        assert row["core_kept"] <= row["kept"]
    if case[0] == "rock":
        assert mid["heel_z_mm"] < 3
        assert (
            next(
                x
                for x in points
                if x["contact"] == "heel" and x["check"] == "wrench" and x["cadence"] == "source"
            )["gained"]
            == 3
        )
