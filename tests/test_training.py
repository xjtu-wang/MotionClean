import copy

import numpy as np
import pytest

from motionclean.build_views import build_views, unique_seconds
from motionclean.core import digest, lines, rows
from motionclean.scene_scan import scene_scan
from motionclean.training import (
    MODES,
    Windows,
    adapt,
    archival_views,
    center_mask,
    center_seconds,
    export,
    source_reads,
    starts,
)


def test_clean_spans_independent_of_training_and_do_not_stitch(still, tmp_path):
    m = still
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    f.update(support=np.full(360, 2), terrain=np.ones(360), plane=np.zeros(360))
    f["plane"][2:] = 0.25
    f["cut_edges"][[1, 22]] = True
    f["quality"][20] = 1
    f["quality"][80] = 2
    meta = dict(m.metadata(), family="test", difficulty="unknown", split="development")
    views = build_views(meta, f)
    clips = [r for r in views if r["view"] == "flat_candidate"]
    golden = copy.deepcopy(views)
    assert all(not {"windows", "guard", "center_start", "center_end"} & v.keys() for v in views)
    assert all(v["status"] == "candidate" for v in views)
    assert [(r["start"], r["end"]) for r in clips] == [
        (0, 1),
        (1, 2),
        (2, 20),
        (21, 22),
        (22, 80),
        (81, 360),
    ]
    assert [r["translation_z_m"] for r in clips] == [0.0, 0.0, -0.25, -0.25, -0.25, -0.25]
    assert unique_seconds(clips) == pytest.approx(358 * m.dt)
    source = tmp_path / "views.jsonl"
    lines(source, views)
    before = digest(source)
    for mode in MODES:
        out = tmp_path / mode
        r = export(source, out, mode)
        training = list(rows(out / "starts.jsonl"))
        assert len(training) == len(views)
        assert all(row["status"] == "candidate" for row in training)
        assert all(row["center_start"] is None for row in training if row["view"] == "review")
        assert (
            sum(row["center_start"] is None for row in training if row["view"] == "flat_candidate")
            == r["views"]["flat_candidate"]["without_start"]
        )
        eligible = center_mask(f, f["quality"] == 0, constant_plane=True, mode=mode)
        assert eligible.sum() * m.dt == pytest.approx(center_seconds(adapt(clips, mode=mode)))
        assert r["views"]["flat_candidate"]["center_s"] == pytest.approx(eligible.sum() * m.dt)
    assert center_seconds(adapt(clips, Windows(700, 900, 50))) == 0
    assert next(archival_views(clips))["status"] == "context_only"
    assert views == golden == build_views(meta, f)
    assert digest(source) == before


def test_clip_reads_reset_future_and_return_tail():
    w = Windows(3, 4, 2)
    assert starts(10, 12, w, "strict") is None
    assert starts(10, 12, w, "two_steps") is None
    assert starts(10, 12, w, "return") == (10, 11)
    assert starts(10, 20, w, "return") == (10, 18)
    assert source_reads(10, 20, 17, w, "return", reset_at=16).tolist() == [
        16,
        16,
        16,
        17,
        18,
        19,
        19,
        19,
    ]
    assert source_reads(10, 11, 10, w, "return").tolist() == [10] * 8
    assert source_reads(10, 22, 15, w).tolist() == list(range(10, 22))
    assert source_reads(10, 22, 15, w, "past").tolist() == list(range(10, 18))
    with pytest.raises(ValueError):
        source_reads(10, 20, 18, w, "return")
    with pytest.raises(ValueError):
        source_reads(10, 20, 12, w, "clamp", reset_at=9)
    with pytest.raises(ValueError):
        Windows.from_seconds(0)
    with pytest.raises(ValueError):
        Windows.from_seconds(0.03, future=-0.03)


def test_all_read_footprints_are_within_one_clip():
    rng = np.random.default_rng(900)
    for _ in range(50):
        w = Windows(*rng.integers(0, 10, 3).tolist())
        i = int(rng.integers(20, 100))
        j = i + int(rng.integers(1, 50))
        for mode in MODES:
            c = starts(i, j, w, mode)
            if c:
                for k in range(*c):
                    ids = source_reads(i, j, k, w, mode)
                    assert ids.min() >= i and ids.max() < j and k in ids


@pytest.mark.parametrize("end", [14, 19, 189])
@pytest.mark.parametrize("mode", MODES)
def test_robot_reapplies_requested_sampler(end, mode):
    from motionclean.policy import robot_increment

    v = dict(
        view="flat_candidate",
        take="w",
        sha256="abc",
        split="development",
        start=10,
        end=end + 1,
        t_start_s=0.33,
        dt=0.033,
    )
    r = dict(
        take="w",
        sha256="abc",
        robot_sha256="robot",
        parameters_sha256="h",
        initialization="reset",
        target_convention="m",
        scale=1,
        start=12,
        end=end,
        decision="viable",
    )
    w = Windows(9, 4, 0)
    out = robot_increment(adapt([v], w, mode=mode), [r, dict(r, start=200, end=220)], "robot")
    expected = starts(12, end, w, mode)
    if expected:
        assert len(out) == 1 and out[0]["sampling_mode"] == mode
        assert (out[0]["center_start"], out[0]["center_end"]) == expected
        assert out[0]["shorter_than_three"] == (end - 12 < 3)
    else:
        assert not out
