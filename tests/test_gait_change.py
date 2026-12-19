"""Reject only contradictory plane edges, on their own side of a cut."""

from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.gait_change import ARMS, edges, measure, summarize
from motionclean.gait_replay import suite


def flight():
    t = SimpleNamespace(
        keep=np.ones(20, bool),
        f=dict(
            dt=1 / 30,
            plane=np.repeat([0.0, 0.05], 10),
            valid=np.ones(20, bool),
            quality=np.zeros(20, int),
            cut_edges=np.zeros(20, bool),
        ),
        cuts=np.arange(20) == 10,
        z=np.zeros((20, 2)),
        side=np.ones(20, int),
    )
    h = np.zeros(20)
    h[[7, 8, 9, 13]] = 0.007
    t.z[[10, 11]] = -0.005
    return t, h


def test_orientation_and_first_settled_sample():
    t, h = flight()
    r = edges(t, h)
    assert np.flatnonzero(r["above"]).tolist() == [7, 8, 9]
    assert np.flatnonzero(r["below"]).tolist() == [10, 11]
    assert np.flatnonzero(r["settled"]).tolist() == list(range(7, 12))
    assert np.flatnonzero(r["two_samples"]).tolist() == [8, 9, 10, 11]
    h[9] = np.nan
    t.z[10, 0] = 0
    assert not edges(t, h)["settled"].any()


@pytest.mark.parametrize("key", ["quality", "raw", "no_plane", "constant"])
def test_not_a_level_pair(key):
    t, h = flight()
    if key == "quality":
        t.f["quality"][9] = 1
    if key == "raw":
        t.f["cut_edges"][10] = True
    if key == "no_plane":
        t.f["plane"][10] = np.nan
    if key == "constant":
        t.f["plane"][:] = 0
    assert not edges(t, h)["settled"].any()


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_inclusive_both_sides(hz):
    rows = measure((hz, 50, 0.35, 0.0))["cases"]
    x = {k["arm"]: k for k in rows}
    assert tuple(x) == ARMS == suite("change")[0]
    assert x["propagate"]["affected"] > 0
    assert x["settled"]["affected"] == x["settled"]["collateral"] == 0
    with pytest.raises(ValueError, match="incomplete"):
        summarize(rows)
