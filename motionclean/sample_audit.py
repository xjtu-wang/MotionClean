"""Optional source-read accounting for clip adapters. Independent of the clean masks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .training import MODES, Windows, starts


@dataclass(frozen=True)
class Dependencies:
    """Half-open source offsets actually read for every admitted center in one recording."""

    centers: np.ndarray
    left: np.ndarray
    right: np.ndarray
    lengths: tuple[int, ...]
    no_start: int

    @classmethod
    def of(cls, n, pieces, windows: Windows, mode):
        if mode not in MODES or n < 1:
            raise ValueError("invalid adapter")
        left = np.zeros(n, np.int64)
        right = np.zeros(n, np.int64)
        sizes = []
        last = empty = 0
        for a, b in pieces:
            if not last <= a < b <= n:
                raise ValueError("overlapping or out-of-range clips")
            sizes.append(b - a)
            last = b
            ids = starts(a, b, windows, mode)
            if not ids:
                empty += 1
                continue
            i, j = ids
            c = np.arange(i, j)
            if mode in ("strict", "past"):
                left[i:j] = c - windows.history - windows.derivative
                right[i:j] = c + windows.derivative + (windows.future if mode == "strict" else 0) + 1
            else:
                # Envelope over all admissible reset indices inside this clip.
                # An actual reset at the sample can only shorten its history.
                left[i:j] = np.maximum(a, c - windows.history)
                right[i:j] = np.minimum(b, c + windows.future + 1)
            if left[i] < a or right[j - 1] > b:
                raise ValueError("read outside source clip")
        return cls(right > left, left, right, tuple(sizes), empty)

    def overlap(self, mask):
        if np.shape(mask) != self.centers.shape or np.asarray(mask).dtype.kind != "b":
            raise ValueError("expected a matching reference mask")
        prefix = np.r_[0, np.cumsum(mask, dtype=np.int64)]
        return prefix[self.right] - prefix[self.left]


def exposure(reference, before, after):
    """Compare touched dependency windows, not just the overlap of two center masks."""
    old = before.overlap(reference)
    new = after.overlap(reference)
    a = old > 0
    b = new > 0
    return dict(
        old_center=int((before.centers & reference).sum()),
        new_center=int((after.centers & reference).sum()),
        old_touch=int(a.sum()),
        new_touch=int(b.sum()),
        gained_touch=int((b & ~a).sum()),
        lost_touch=int((a & ~b).sum()),
        added_centers_touch=int((b & ~before.centers).sum()),
        adjacent_touch=int((b & ~reference).sum()),
        max_overlap=int(new.max(initial=0)),
    )


def segment_stats(lengths, dt):
    x = np.array(lengths, dtype=int)
    return dict(
        clips=len(x),
        frames=int(x.sum()),
        single_frame=int((x == 1).sum()),
        fewer_than_three=int((x < 3).sum()),
        under_one_second=int((x * dt < 1 - 1e-9).sum()),
        short_frames=int(x[x * dt < 1 - 1e-9].sum()),
        longest=int(x.max(initial=0)),
    )
