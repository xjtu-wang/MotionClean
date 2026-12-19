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


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_dynamics_cannot_identify_an_unmeasured_sole_thickness(fps):
    """One measured pose, two unobserved contact geometries, known zero plane."""
    from scipy.optimize import brentq

    from motionclean.dynamics import human_segments
    from motionclean.rawclean import layers, raw_scan
    from motionclean.scene_scan import replay_dynamics

    i = 3 * fps

    def motion(y):
        return heel_rock(fps, 0.18, 15, 0, hold_s=0.16, pelvis_y=y)[0]

    def error(y):
        centers, weights = human_segments(motion(y), slice(i, i + 1))
        return weights @ centers[0, :, 1] / weights.sum() + 0.04

    # Place the model COM directly over the nominal heel line.
    m = motion(brentq(error, -0.1, -0.02))
    for side in ("Left", "Right"):
        k = m.names.index(side + "Ankle")
        pos, rot = m.xyz[i, k], m.world[i, k]
        thick = pos + rot @ np.array([0, -0.04, -0.08])
        thin = pos + rot @ np.array([0, -0.04, -0.068])
        np.testing.assert_allclose(thick[1:], [-0.04, 0], atol=1e-10)
        assert thin[2] == pytest.approx(0.012 * np.cos(np.deg2rad(15)))
        assert m.xyz[i, m.names.index(side + "Ankle_tip"), 2] > 0.05
    a, _ = raw_scan(m, "fusion")
    q, cuts = layers(m.frames, a["events"])
    assert q[i] == 0 and not cuts.any()
    cfg = SceneConfig()
    f, _ = scene_scan(m, q, cfg, cut_edges=cuts)
    # Hold terrain fixed, isolate only the contact/force assumption.
    f["plane"] = np.zeros_like(f["plane"])
    f.update(replay_dynamics(f, cfg))
    f.update(classify(f, cfg, "fusion"))
    np.testing.assert_allclose(f["com"][i, :2], [0, -0.04], atol=1e-10)
    np.testing.assert_allclose(f["acc"][i], 0, atol=1e-9)
    trial = run_arms(m, f, cfg, priors=("reference",), sweep=False)
    assert not trial.masks["reference", "toe", "dense", "force"][i]
    assert trial.signals["heel_strict"][i].all()
    for cadence in ("source", "dense"):
        assert trial.masks["reference", "screened", cadence, "wrench_cop20"][i]


@pytest.mark.parametrize("gap,expected", [(0, 0), (3, 3), (4, 3), (12, 0)])
def test_whole_gap_pressure_is_not_a_contact_certificate(gap, expected):
    rows, _ = _control(("rock", 30, 0.12, 8.0, gap, False))
    r = next(x for x in rows if x["check"] == "gap_whole" and x["cadence"] == "source")
    assert r["frames"] == 3 and r["original"] == 0 and r["gained"] == expected
