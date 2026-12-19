from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.gait_controls import sequence
from motionclean.gait_register import interior, record_clips, routes
from motionclean.gait_rigid import axes, detect, evaluate


def test_recording_never_pools_across_a_change_height():
    t = SimpleNamespace(
        f={"dt": 1 / 30, "plane": np.array([0.2, 0.2, 0.0, 0.0, 0.0, 0.0])}, cuts=np.arange(6) == 2
    )
    mask = np.ones(6, bool)
    clips = list(record_clips(t, mask, {}))
    assert [(r["start"], r["end"], r["shift_z_m"]) for r in clips] == [(0, 2, -0.2), (2, 6, 0.0)]
    t.cuts[:] = False
    with pytest.raises(ValueError, match="changing height"):
        list(record_clips(t, mask, {}))


def test_missing_neighbour_has_no_centroidal_vote():
    n = 9
    known = np.ones(n, bool)
    t = SimpleNamespace(
        keep=known,
        contact=~known,
        cuts=np.arange(n) == 4,
        low=np.full(n, 0.11),
        low_min=np.full(n, 0.09),
        z=np.full((n, 4), 0.11),
        f={"dt": 1 / 30, "valid": known, "quality": np.zeros(n)},
    )
    tracks = np.zeros((6, n, 3))
    tracks[1, 7, 1] = np.nan
    x = interior(t, tracks)
    np.testing.assert_array_equal(np.flatnonzero(x["shared45"]), [1, 2, 5])
    t.f["quality"][1] = 1
    np.testing.assert_array_equal(np.flatnonzero(interior(t, tracks)["center"]), [5])


def test_candidate_is_separate_from_all_manual_opportunities():
    m = sequence("gravity", stride=8, airtime=4, com_height=0.84, speed=2.4).motion
    t, s, d = detect(m)
    evaluate(t, s, d, axes(m), d.scores["tracks"])
    views, _ = routes(t, s, d)
    assert views["bounded_foot"].any()
    assert not (views["consensus"] & ~views["bounded_foot"]).any()
    assert not (views["bounded_foot"] & ~views["check_fit"]).any()
