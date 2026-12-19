from __future__ import annotations

import itertools
import random

import pytest

from scripts import bridge_budget as bb


def example(name, lengths, gaps, offset=0):
    a = offset + lengths[0]
    out = []
    for left, gap, right in zip(lengths, gaps, lengths[1:]):
        out.append(
            dict(
                take=name,
                start=a,
                end=a + gap,
                frames=gap,
                left=left,
                right=right,
            )
        )
        a += gap + right
    return out


def simulate(fragments, gaps, chosen):
    """Enumerate source positions and segment on each missing frame."""
    data = [True] * fragments[0]
    for j, width in enumerate(gaps):
        data += [j in chosen] * width
        data += [True] * fragments[j + 1]
    return sum(n for flag, g in itertools.groupby(data) if flag and (n := len(list(g))) * 0.033333 >= 2)


def test_joining_both_can_be_the_only_source_of_extra_duration():
    rows = example("a", [20, 20, 20], [1, 1])
    parts = bb.chains(rows)
    best = bb.solve(rows, parts)
    assert [best[k][0] for k in (0, 1, 2)] == [0, 0, 62]
    assert bb.expected(rows, parts, 1) == 0
    assert bb.expected(rows, parts, 2) == 62


def test_adjacent_but_separate_strict_clips_are_never_linked():
    rows = example("a", [20, 19], [1]) + example("a", [20, 19], [1], 40) + example("b", [25, 30], [1])
    parts = bb.chains(rows)
    assert parts == [[0], [1], [2]]
    assert bb.solve(rows, parts)[3][0] == 0
    with pytest.raises(ValueError, match="overlap"):
        bb.chains([rows[0], dict(rows[1], left=21)])


def test_optima_and_uniform_draws_against_exhaustive_source_timelines():
    rng = random.Random(1291)
    for _ in range(40):
        rows, base = [], []
        for name in ("one", "two"):
            gaps = [rng.randint(1, 6) for _ in range(rng.randint(1, 4))]
            lengths = [
                rng.choice((1, 2, 8, 19, 27, 30, 59, 60, 61, 62, 90)) for _ in range(len(gaps) + 1)
            ]
            base.append((len(rows), lengths, gaps, simulate(lengths, gaps, ())))
            rows.extend(example(name, lengths, gaps))
        parts = bb.chains(rows)
        best = bb.solve(rows, parts)
        n = len(rows)
        for k in range(n + 1):
            brute = {}
            for selection in itertools.combinations(range(n), k):
                brute[selection] = sum(
                    simulate(lengths, gaps, {i - offset for i in selection}) - old
                    for offset, lengths, gaps, old in base
                )
            ids = tuple(sorted(bb.selected_ids(n, best[k][1])))
            assert len(ids) == k
            assert best[k][0] == brute[ids] == max(brute.values())
            assert bb.expected(rows, parts, k) == pytest.approx(sum(brute.values()) / len(brute))


def test_conditional_plans_are_explicitly_unreviewed():
    files, stats, selections = bb.build()
    assert all(data == (bb.OUT / name).read_bytes() for name, data in files.items())
    for r in selections:
        assert r["authority"] == "review_only" and r["decision"] == "unreviewed"
        if r["scope"] == "agreement":
            assert r["both_keep"] == r["frames"] and r["moment_blocked"] == r["moment_missing"] == 0
    for r in stats:
        assert r["confirmed"] == 0
        if r["method"] == "joint":
            picked = [s for s in selections if s["scope"] == r["scope"] and s["budget"] == r["budget"]]
            assert len(picked) == r["budget"]
            assert max(q["lost_if_unconfirmed"] for q in picked) == r["max_single_failure"]
