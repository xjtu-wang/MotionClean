"""Order whole, individually reviewable gaps by the long footage at stake.

This module never outputs a training mask. Its bound assumes every requested
review succeeds. Gaps may interact, so adding their individual gains is
generally wrong. Only adjacent clips from the same original can be connected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import ranges


@dataclass(frozen=True)
class Piece:
    take: str
    start: int
    end: int
    # True only if the *entire* preceding absence is open to verification.
    can_join: bool

    @property
    def size(self):
        return self.end - self.start


def sections(name, kept, ceiling, cuts):
    """A ceiling describes what a perfect reviewer could settle, not truth."""
    if any(x.dtype != bool or x.shape != kept.shape or x.ndim != 1 for x in (kept, ceiling, cuts)):
        raise ValueError("matching 1-D masks required")
    if (kept & ~ceiling).any():
        raise ValueError("retained mask outside review envelope")
    prev = None
    out = []
    for a, b in ranges(kept, cut_edges=cuts):
        yes = prev is not None and prev < a and not cuts[prev : a + 1].any() and ceiling[prev:a].all()
        out.append(Piece(name, int(a), int(b), bool(yes)))
        prev = b
    return out


def verify(pieces):
    for i, p in enumerate(pieces):
        if p.start < 0 or p.size < 1:
            raise ValueError("empty span")
        if p.can_join and (not i or p.take != pieces[i - 1].take or pieces[i - 1].end >= p.start):
            raise ValueError("no gap with a common source")
        if i and p.take == pieces[i - 1].take and pieces[i - 1].end > p.start:
            raise ValueError("overlapping pieces")


def blocks(pieces, chosen):
    selected = set(chosen)
    if not selected.issubset(i for i, p in enumerate(pieces) if p.can_join):
        raise ValueError("inadmissible join")
    i = 0
    while i < len(pieces):
        j = i
        while j + 1 in selected:
            j += 1
        yield i, j, pieces[j].end - pieces[i].start
        i = j + 1


def count(pieces, chosen, minimum):
    return sum(length for i, j, length in blocks(pieces, chosen) if length >= minimum)


def best(pieces, minimum, budgets):
    """Exact global optimum, one verification per original gap.

    dp[i,c] is the best total on the first i pieces using at most c
    checks. Enumerate the final connected block. Its k internal gaps cost
    k even when it contains several pre-existing long pieces. A tie
    favors fewer reviews, then the shorter final block.
    """
    verify(pieces)
    if not budgets or min(budgets) < 0 or minimum < 1:
        raise ValueError("invalid query")
    bound = min(max(budgets), sum(p.can_join for p in pieces))
    dp = np.zeros((len(pieces) + 1, bound + 1), np.int64)
    used = np.zeros_like(dp)
    tail = np.zeros_like(dp)
    for i, p in enumerate(pieces, 1):
        dp[i] = dp[i - 1] + (p.size if p.size >= minimum else 0)
        used[i] = used[i - 1]
        for k in range(1, min(bound + 1, i)):
            if not pieces[i - k].can_join:
                break
            start = i - k - 1
            size = p.end - pieces[start].start
            if size < minimum:
                continue
            candidate = dp[start, :-k] + size
            cost = used[start, :-k] + k
            upgrade = (candidate > dp[i, k:]) | ((candidate == dp[i, k:]) & (cost < used[i, k:]))
            dp[i, k:][upgrade] = candidate[upgrade]
            used[i, k:][upgrade] = cost[upgrade]
            tail[i, k:][upgrade] = k
    results = {}
    for budget in budgets:
        c = original = min(bound, budget)
        keys = []
        i = len(pieces)
        while i:
            k = int(tail[i, c])
            keys.extend(range(i - k, i))
            i -= k + 1
            c -= k
        keys.sort()
        if len(keys) != used[-1, original] or count(pieces, keys, minimum) != dp[-1, original]:
            raise ArithmeticError("incorrect dynamic program recovery")
        results[budget] = keys
    return results


def random_expectation(pieces, minimum, budget):
    """Exact expectation for a uniform fixed-size subset without replacement.

    A connected block needs all its interior joins and neither of its
    eligible boundary joins. Sum the length times that probability. This
    counts each realized maximal block once even for dependent choices.
    """
    verify(pieces)
    population = sum(p.can_join for p in pieces)
    if not 0 <= budget <= population:
        raise ValueError("invalid sample size")
    total = 0.0
    for i, p in enumerate(pieces):
        left = int(p.can_join)
        weight = 1.0
        for j in range(i, min(len(pieces), i + budget + 1)):
            k = j - i
            if k:
                if not pieces[j].can_join:
                    break
                weight *= (budget - k + 1) / (population - k + 1)
            size = pieces[j].end - p.start
            if size < minimum:
                continue
            count = left + int(j + 1 < len(pieces) and pieces[j + 1].can_join)
            probability = weight
            for r in range(count):
                if population - budget <= r:
                    probability = 0.0
                    break
                probability *= (population - budget - r) / (population - k - r)
            total += probability * size
    return total


def standalone(pieces, minimum):
    """Rank by one-gap benefit on the original, before any closure."""

    def order(i):
        a, b = pieces[i - 1], pieces[i]
        size = b.end - a.start
        score = (size if size >= minimum else 0) - sum(p.size for p in (a, b) if p.size >= minimum)
        return -score, b.start - a.end, i

    return sorted([i for i, p in enumerate(pieces) if p.can_join], key=order)
