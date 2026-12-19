from itertools import product

import numpy as np
import pytest

from motionclean.build_views import flat_mask
from motionclean.foot_controls import heel_rock
from motionclean.lafan_wrench import pack, unpack
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig, classify, replay_dynamics, scene_scan
from motionclean.virtual_foot import augment, heels
from motionclean.wrench_ablation import BASE, run_arms


def scan(m, **kwargs):
    cfg = SceneConfig()
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8), cfg)
    f.update(classify(f, cfg, "fusion"))
    return f, run_arms(m, f, cfg, **kwargs)


@pytest.mark.parametrize("name", ["static", "rear_seat", "squat", "stairs", "ballistic", "slide"])
def test_decisions_replay_after_real_site_reconstruction(name):
    m = control_motion(name, 30)
    f, t = scan(m, priors=("reference",), sweep=False)
    cfg = SceneConfig()
    h = heels(m, f, cfg)
    for contact, cadence in product(("toe", "heel", "screened"), ("source", "dense")):
        g = dict(f) if contact == "toe" else augment(f, h, screened=(contact == "screened"))
        g.update(replay_dynamics(g, cfg, cadence == "dense"))
        g.update(classify(g, cfg, "fusion"))
        key = ("reference", contact, cadence)
        np.testing.assert_array_equal(t.masks[(*key, "force")], flat_mask(g))
        assert not (t.masks[(*key, "wrench")] & ~t.masks[(*key, "force")]).any()
    for check in ("force", "wrench", "wrench_cop20"):
        assert not (
            t.masks["reference", "heel", "source", check]
            & ~t.masks["reference", "patch", "source", check]
        ).any()


def test_remote_calibration_can_reverse_heel_assessment():
    ref, _, _ = heel_rock(30)
    alt, _, _ = heel_rock(30, tilted=True)
    sl = (ref.time >= 2.25) & (ref.time <= 3.75)
    np.testing.assert_array_equal(ref.xyz[sl], alt.xyz[sl])
    f, normal = scan(ref)
    g, other = scan(alt)
    np.testing.assert_allclose(f["plane"], g["plane"], atol=1e-9)
    k = ("reference", "screened", "source", "gap_cop20")
    assert not normal.masks[k][90] and other.masks[k][90]
    assert abs(normal.signals["heel_offset"][90, 0] - 0.012) < 1e-9
    assert abs(other.signals["heel_offset"][90, 0]) < 0.003


def test_known_gap_stress_and_lossless_serialization(tmp_path):
    m, _, _ = heel_rock(30, gap=0.003)
    f, run = scan(m)
    assert len(run.masks) == 214
    for k, v in run.masks.items():
        assert not (v & f["edge"]).any()
        if k[3].startswith("gap"):
            b = run.masks["reference", "toe", k[2], "force"]
            assert not (b & ~v).any()
            assert not (v & ~b & ~f["contact_gap"]).any()
    assert not run.masks[BASE][89:92].any()
    assert run.masks["reference", "screened", "source", "gap_whole"][89:92].all()
    p = tmp_path / "sample.npz"
    pack(p, run)
    recovered = unpack(p)
    assert recovered.masks.keys() == run.masks.keys()
    for k, v in run.masks.items():
        np.testing.assert_array_equal(recovered.masks[k], v)
    with pytest.raises(FileExistsError):
        pack(p, run)
