"""Known translation, single nominal mistake and whole-recording ambiguity."""

from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.gait_dynamics import MODELS, norm, required
from motionclean.gait_mass_controls import choices, measure, physical_track, reconstruct


def test_gravity_with_different_whole_recording_prior():
    spec = (30, 8, 4, 3.1, "mass_a", "all")
    m, air, target, stats = reconstruct(spec)
    assert stats["positive"] and stats["infeasible"] == 0 and stats["reference_bad"] == 0
    assert stats["span_um"] == 3370
    a = required(physical_track(m, "mass_a"), m.dt)
    b = required(physical_track(m, "reference"), m.dt)
    assert norm(a[air[1:-1]]).max() < 1e-7
    assert 0.174 < norm(b[target[1:-1]]).max() < 0.175
    controls = {r["arm"]: r for r in measure(spec)["cases"]}
    assert controls["joint_strict"]["long"] == 0
    assert controls["opposite_half"]["long"] > 150
    assert controls["both_halves"]["first"] == controls["both_halves"]["second"] == "mass_a"


def test_momentary_perturbation_cannot_pick_the_body_model():
    spec = (30, 8, 4, 3.1, "mass_a", "one")
    controls = {r["arm"]: r for r in measure(spec)["cases"]}
    assert not controls["joint_strict"]["case_long"]
    assert controls["any_prior"]["case_long"]
    assert not controls["both_halves"]["case_long"]
    assert not controls["opposite_half"]["case_long"]
    assert controls["opposite_half"]["first"] == controls["opposite_half"]["second"] == "reference"


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_one_model_all_angles_and_support_anchors(fps):
    m, air, target, stats = reconstruct((fps, 8, 4, 2.4, "combined", "one"))
    raw, _, _, _ = reconstruct((fps, 8, 4, 2.4, "reference", "all"))
    np.testing.assert_array_equal(m.xyz[~target], raw.xyz[~target])
    np.testing.assert_allclose(m.local, raw.local, atol=0, rtol=0)
    assert (air & target).any() and not stats["positive"]


def test_cut_or_erasure_disables_arc_vote():
    n = 34
    t = SimpleNamespace(
        keep=np.ones(n, bool),
        contact=np.ones(n, bool),
        low=np.full(n, 0.03),
        z=np.full((n, 4), 0.03),
        cuts=np.zeros(n, bool),
        f={"valid": np.ones(n, bool), "quality": np.zeros(n), "dt": 1 / 30},
    )
    t.contact[4:7] = False
    tracks = np.zeros((len(MODELS), n, 3))
    tracks[:, :, 2] = -4.905 * (np.arange(n) / 30) ** 2
    assert choices(t, tracks)[1]["possible"] == 1
    t.cuts[7] = True
    assert not choices(t, tracks)[1]["available"]
    t.cuts[7] = False
    tracks[0, 7] = np.nan
    assert not choices(t, tracks)[1]["available"]
