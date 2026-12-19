"""Recording boundaries, missing calibration and regression contrasts."""

from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.gait_anchor import brackets
from motionclean.gait_replay import suite
from motionclean.gait_truncation import ARMS, boundaries, cropped, measure, summarize, trials


@pytest.mark.parametrize("what", ["cut", "plane", "missing", "quality", "hand"])
def test_only_source_ends_qualify(what):
    n = 80
    t = SimpleNamespace(
        keep=np.ones(n, bool),
        f=dict(plane=np.zeros(n), dt=0.05, quality=np.zeros(n), valid=np.ones(n, bool)),
        z=np.ones((n, 4)) * 0.009,
        speed=np.zeros((n, 4)),
        cuts=np.zeros(n, bool),
        side=np.zeros(n, int),
    )
    up = np.broadcast_to([0.0, 0.0, 1.0], (n, 2, 3))
    t.z[[13, 36, 65]] = 0.0
    t.side[[13, 36, 65]] = 3
    assert np.isnan(brackets(t, up)[0][0.06][8])
    assert brackets(t, up, at_edges=True)[0][0.06][8] == pytest.approx(0.009)
    assert np.isnan(brackets(t, up, at_edges=True)[0][0.06][40])
    assert brackets(t, up, at_edges=True)[0][0.06][75] == pytest.approx(0.009)
    t.z[[4, 19, 20, 59, 60], 2] = np.nan
    _, unknown = boundaries(t)
    assert np.flatnonzero(unknown).tolist() == [4, 19, 60]
    if what == "cut":
        t.cuts[5] = True
    if what == "plane":
        t.f["plane"][:5] = 0.2
    if what == "missing":
        t.f["valid"][4] = False
    if what == "quality":
        t.f["quality"][4] = 1
    if what == "hand":
        t.side[4] = 4
    assert np.isnan(brackets(t, up, at_edges=True)[0][0.06][8])
    assert not boundaries(t)[0][8]


@pytest.mark.parametrize(
    "side,margin,kind,mm,expect",
    [
        ("head", 12, "run", 7.0, 0),
        ("tail", 5, "run", 7.0, 0),
        ("head", 9, "still", 9.0, 0),
        ("tail", 5, "still", 9.0, 0),
        ("head", 9, "long_toe", 5.0, 29),
        ("tail", 5, "still", 3.0, 29),
    ],
)
def test_cropped_and_control(side, margin, kind, mm, expect):
    run = kind == "run"
    spec = (
        kind,
        30,
        8 if run else 0,
        3.1 if run else 0.0,
        0.0,
        mm,
        4 if run else 20,
        50 if kind == "long_toe" else 0,
        side,
        margin,
    )
    m, sel = cropped(spec)
    rows = {r["arm"]: r for r in measure(spec)["cases"]}
    assert tuple(rows) == ARMS == suite("end")[0]
    b = rows["incomplete"]
    assert b["first"] == m.frames[0] and b["end"] == m.frames[-1] + 1
    assert b["hit"] == expect and b["target"] == sel.sum()
    if run and side == "tail":
        assert b["missing"] == 5 and rows["truncated"]["hit"] > 0
    assert b["retained"] <= rows["bracketed_low"]["retained"]


def test_grid_is_unique_and_must_be_complete():
    assert len(set(trials())) == len(list(trials())) == 1044
    with pytest.raises(ValueError):
        summarize([])


@pytest.mark.parametrize("clearance", [0.0, 3.0, 3.5, 5.0, 7.0])
def test_known_heel_survives_loss_of_other_heel(clearance):
    from motionclean.gait_visibility import measure as partial

    rows = partial(("run", 30, 8, 3.1, 0.0, clearance, -12, 0, "tail", 5))["cases"]
    assert [r["hit"] for r in rows] == [3, 3, 0, 3 if clearance <= 3 else 0]
    assert all(r["missing"] == 5 and r["long_hit"] == 0 for r in rows)


@pytest.mark.parametrize("changed", ["speed", "side", "height", "nan"])
def test_slow_known_heel_must_be_supported(changed):
    from motionclean.gait_truncation import heel_support

    t = SimpleNamespace(
        side=np.array([1]),
        z=np.array([[0.02, 0.22, 0.003, np.nan]]),
        speed=np.array([[0.15, 0.42, 0.12, np.nan]]),
    )
    assert heel_support(t)[0]
    if changed == "side":
        t.side[0] = 2
    if changed == "height":
        t.z[0, 2] = -0.0035
    if changed == "nan":
        t.z[0, 2] = np.nan
    if changed == "speed":
        t.speed[0, 2] = 0.121
    assert not heel_support(t)[0]
