import numpy as np
import pytest

from motionclean.sample_audit import Dependencies, exposure, segment_stats
from motionclean.training import MODES, Windows, source_reads, starts


@pytest.mark.parametrize("mode", MODES)
def test_dependencies_respect_all_short_clips_resets_and_level_breaks(mode):
    for seed in range(12):
        rng = np.random.default_rng(seed)
        w = Windows(*map(int, rng.integers(0, 8, 3)))
        n = 180
        offset = np.unique(np.r_[0, rng.integers(n, size=15), n])
        pieces = [(int(a), int(b)) for a, b in zip(offset, offset[1:]) if a % 3]
        view = Dependencies.of(n, pieces, w, mode)
        ref = rng.random(n) < 0.25
        expected = np.zeros(n, int)
        allowed = np.zeros(n, bool)
        for a, b in pieces:
            centers = starts(a, b, w, mode)
            if not centers:
                continue
            for c in range(*centers):
                allowed[c] = True
                ids = np.unique(source_reads(a, b, c, w, mode))
                expected[c] = int(ref[ids].sum())
                assert np.array_equal(ids, np.arange(view.left[c], view.right[c]))
                if mode not in ("strict", "past"):
                    assert set(source_reads(a, b, c, w, mode, reset_at=c)) <= set(ids)
        np.testing.assert_array_equal(view.centers, allowed)
        np.testing.assert_array_equal(view.overlap(ref), expected)


def test_only_neighbor_touches_and_short_cut_preserved():
    w = Windows(1, 1, 0)
    before = Dependencies.of(5, [(0, 3), (3, 4)], w, "strict")
    after = Dependencies.of(5, [(0, 4)], w, "strict")
    r = exposure(np.arange(5) == 3, before, after)
    assert r["new_center"] == 0
    assert r["gained_touch"] == r["added_centers_touch"] == r["adjacent_touch"] == 1
    assert before.no_start == 1 and segment_stats(before.lengths, 1 / 30)["frames"] == 4
    with pytest.raises(ValueError):
        Dependencies.of(5, [(0, 3), (2, 4)], w, "strict")
