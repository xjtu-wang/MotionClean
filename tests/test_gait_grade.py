"""The grade audit flags drift and never changes decisions."""

import numpy as np
import pytest

from motionclean.gait_controls import sequence
from motionclean.gait_grade import coherent, measure, signals, summarize, trials
from motionclean.gait_incline import score


def test_intercepts_and_backtracking():
    u = np.arange(14) * 0.4
    xy = np.column_stack([u, u * 0])
    heights = 0.002 * u + (np.arange(14) % 2) * 0.006
    assert coherent(xy, heights) and coherent(xy, -heights)
    assert coherent(xy[::-1], heights[::-1])
    assert not coherent(xy, heights - 0.002 * u)
    xy[5] = xy[0]
    assert not coherent(xy, heights)


@pytest.mark.parametrize(
    "kind,rise,positive",
    [
        ("flat", 0.0, False),
        ("grade", 1.0, True),
        ("grade", -2.5, True),
        ("drift", 1.0, True),
        ("toe", 10.0, False),
    ],
)
def test_geometry_or_drift(kind, rise, positive):
    part = {r["arm"]: r for r in measure((kind, 30, 1.15, 0.57, rise, 1, 0))["cases"]}
    assert (part["sole14"]["long_hits"] > 0) == positive
    if kind == "toe":
        assert part["toe"]["long_hits"] > 0
    assert len({r["kept"] for r in part.values()}) == 1


@pytest.mark.parametrize("boundary", ["cut", "missing", "quality"])
def test_grade_does_not_span_discontinuity(boundary):
    c = sequence(
        "ramp",
        rise=0.00115,
        speed=1.15,
        com_height=0.795,
        fps=30,
        phase=0.57,
        airtime=4,
        steep=True,
        clearance=0.14,
        running_slope=True,
    )
    t, _ = score(c.motion)
    assert signals(t)[0]["sole14"].any()
    if boundary == "cut":
        t.cuts[89] = True
    if boundary == "missing":
        t.f["valid"][89] = False
    if boundary == "quality":
        t.f["quality"][89] = 1
    assert not signals(t)[0]["sole14"].any()


def test_grid():
    assert len(set(trials())) == 480
    with pytest.raises(ValueError):
        summarize([])
