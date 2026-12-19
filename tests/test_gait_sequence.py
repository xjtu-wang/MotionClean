"""Same floating COM, multiple foot geometries and same feet with different loads."""

from types import SimpleNamespace

import numpy as np
import pytest

from motionclean.gait_contrasts import generate
from motionclean.gait_controls import sequence
from motionclean.gait_dynamics import required
from motionclean.gait_sequence import agreement, groups, variants
from motionclean.gait_sequence_study import ik, metrics, reduce_rows
from motionclean.run_flight import trace
from motionclean.run_gait import plan


def test_unanimous_requires_the_same_record():
    entries = [
        dict(start=2, end=7, votes=5, support="111110"),
        dict(start=4, end=9, votes=5, support="011111"),
        dict(start=6, end=8, votes=6, support="111111"),
    ]
    assert np.array_equal(np.flatnonzero(agreement(entries, 6, 10)), [6, 7])
    assert np.array_equal(np.flatnonzero(agreement(entries, 4, 10)), np.arange(2, 9))


def test_same_foot_timing():
    def row(a, b, side=1):
        return dict(start=a, end=b, side=side)

    s = SimpleNamespace(periods=[row(3, 12), row(7, 16, 2), row(12, 21), row(16, 25), row(21, 36)])
    assert [chunk[0]["start"] for chunk in groups(s, 2)] == [3]
    assert list(groups(s, 3)) == []
    assert len(list(groups(s, 3, variable=True))) == 1
    with pytest.raises(ValueError):
        list(groups(s, 0))


@pytest.mark.parametrize("kind", ["scale", "rotate", "vary"])
def test_local_forces_and_commanded_feet(kind):
    opts = dict(stride=11, airtime=5, low_gap=0.021, clearance=0.09)
    value = 0.5 if kind == "scale" else 0.2
    normal = sequence(fps=30, **opts)
    changed = generate((kind, "tilt", value, 30, 0.0, opts))
    np.testing.assert_allclose(normal.toe, changed.toe, atol=1e-10)
    np.testing.assert_allclose(normal.heel, changed.heel, atol=1e-10)
    t = trace(changed.motion)
    q = required(t.com, 1 / 30)[normal.air[1:-1]]
    if kind == "scale":
        np.testing.assert_allclose(q[:, 2], 0.5, atol=2e-8)
    else:
        np.testing.assert_allclose(np.linalg.norm(q[:, :2], axis=1), 0.20, atol=2e-8)
    s = plan(changed.motion, t)
    masks, w, rows = variants(changed.motion, t, s, multi=True)
    assert not masks["signed"][changed.air].any()
    assert not masks["phase"][changed.air].any()
    assert all(len(row["support"]) == 6 and row["votes"] == row["support"].count("1") for row in rows)
    assert not (masks["signed"] & ~masks["union"]).any()
    assert not (masks["union"] & ~masks["union_no_heel"]).any()
    assert not (masks["union_all"] & ~masks["union"]).any()
    assert not (masks["union"] & w["danger"]).any()


@pytest.mark.parametrize("kind", ["alternating", "tilt", "bow"])
def test_two_distinct_samples_of_consistent_sign(kind):
    row = ik(
        (
            "vary",
            kind,
            0.22 if kind == "tilt" else 0.45,
            30,
            0,
            dict(stride=11, airtime=3, low_gap=0.021),
        )
    )
    assert row["frames"] == 2
    assert not row["signed_kept"] and not row["phase_kept"]


@pytest.mark.parametrize(
    "kind,n,h,phase",
    [
        ("aligned", 3, 0.03, 0.0),
        ("squat", 3, 0.03, 0.24),
        ("steps", 4, -0.03, 0.24),
        ("steps", 2, 0.05, 0.47),
        ("steps", 3, 0.08, 0.47),
    ],
)
def test_equal_toes_do_not_prove_level_support(kind, n, h, phase):
    options = dict(align_toes=True)
    name = "curb"
    if kind == "steps":
        options.update(repeats=2, count=n)
        name = "box"
    row = ik((kind, name, h, 30, phase, options))
    assert row["original_kept"]
    assert row["phase_kept"] == row["phase_wrong"] == 0
    assert row["signed_kept"] == row["signed_wrong"] == 0


def test_velocity_and_complete_clip_metrics():
    row = ik(("scale", "ballistic", 1.0, 30, 0.0, dict(stride=11, airtime=5, low_gap=0.021)))
    assert row["phase_full"] == row["signed_full"] == 1
    out = reduce_rows([row, row], ("kind", "value"))[0]
    assert out["cases"] == out["phase_full"] == 2 and out["phase_kept"] == 2 * row["frames"]
    with pytest.raises(ValueError):
        metrics(None, {}, np.zeros(4, bool), None, None)
