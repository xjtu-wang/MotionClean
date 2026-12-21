import numpy as np
import pytest

from motionclean.gait_controls import sequence
from motionclean.run_flat import exception, limits, shelf, signals
from motionclean.tolerance_controls import prescribe


def test_repeated_impulse_vs_single_sample():
    c = sequence(
        "gravity", fps=30, phase=0.35, speed=1.07, stride=12, airtime=4, low_gap=0.021, clearance=0.105
    )
    q = np.zeros((c.air.sum(), 3))
    for count in (0, 1, 2):
        if count:
            q[[0, -1][count - 1], 2] = 2.35
        d, e = signals(prescribe(c, q).motion)
        met = limits(d)
        assert met["pair"] == (count == 2)
        assert exception(met, e, paired=False)
        assert exception(met, e) == (count != 2)
    d["plane"][0] = np.nan
    assert limits(d) is None


@pytest.mark.parametrize("kind", ["box", "stair", "curb", "stall", "gravity"])
def test_fast_terrain_and_hover(kind):
    m = sequence(
        kind,
        0.08 if kind in ("box", "stair", "curb") else 0,
        fps=30,
        stride=9,
        airtime=4,
        speed=2.35,
        phase=0.56,
        steep=True,
        clearance=0.23,
        com_height=0.795,
    ).motion
    d, e = signals(m)
    assert exception(limits(d), e) == (kind == "gravity")


def test_refitted_short_level_does_not_hide_lift():
    plane = np.zeros(150)
    plane[45:76] = 0.08
    d = dict(
        plane=plane, valid=np.ones(150, bool), z=np.zeros((150, 4)), com=np.zeros((150, 3)), dt=1 / 30
    )
    assert shelf(d)[45:76].all()
    plane[45:76] = 0.003
    assert not shelf(d).any()
