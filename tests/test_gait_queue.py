import itertools

import numpy as np
import pytest

from motionclean.gait_queue import (
    Piece,
    best,
    blocks,
    count,
    random_expectation,
    sections,
    standalone,
)


def test_optimal_and_random_against_exhaustive_enumeration():
    rng = np.random.default_rng(1201)
    for _ in range(100):
        pieces = []
        for source in ["alpha", "beta"]:
            pos = 0
            for j in range(int(rng.integers(1, 7))):
                end = pos + int(rng.integers(3, 82))
                pieces.append(Piece(source, pos, end, bool(j and rng.uniform() < 0.8)))
                pos = end + int(rng.integers(1, 6))
        keys = standalone(pieces, 61)
        choices = best(pieces, 61, list(range(len(keys) + 1)))
        for k, queue in choices.items():
            brute = []
            for js in itertools.combinations(keys, k):
                kept = 0
                for source in ("alpha", "beta"):
                    mask = np.zeros(600, bool)
                    for j, p in enumerate(pieces):
                        if p.take == source:
                            mask[pieces[j - 1].end if j in js else p.start : p.end] = True
                    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
                    kept += sum(b - a for a, b in zip(edges[::2], edges[1::2]) if b - a >= 61)
                brute.append(kept)
            assert len(queue) <= k
            assert count(pieces, queue, 61) == max(brute)
            assert random_expectation(pieces, 61, k) == pytest.approx(np.mean(brute))


def test_threshold_interaction():
    pieces = [
        Piece("a", 0, 20, False),
        Piece("a", 21, 40, True),
        Piece("a", 41, 61, True),
        Piece("b", 0, 61, False),
        Piece("b", 62, 63, True),
    ]
    choices = best(pieces, 61, [1, 2])
    assert choices == {1: [4], 2: [1, 2]}
    assert count(pieces, choices[2], 61) == 122
    assert tuple(blocks(pieces, [1, 2])) == ((0, 2, 61), (3, 3, 61), (4, 4, 1))


def test_review_cannot_cross_boundaries_or_admit_a_partial_hole():
    y = np.ones(260, bool)
    y[[10, 50, 51, 101, 104]] = False
    permitted = np.ones_like(y)
    permitted[51] = False
    cuts = np.zeros_like(y)
    cuts[[10, 102, 175]] = True
    pieces = sections("m", y, permitted, cuts)
    assert [p.can_join for p in pieces] == [False, False, False, False, True, False]
    assert best(pieces, 61, [3])[3] == [4]
    with pytest.raises(ValueError):
        count(pieces, [3], 61)
    with pytest.raises(ValueError):
        best([Piece("a", 1, 4, True)], 2, [1])
    with pytest.raises(ValueError):
        sections("m", permitted, y, cuts)
    with pytest.raises(ValueError):
        random_expectation(pieces, 61, 2)
    assert random_expectation([], 61, 0) == 0
