"""A negative signed pitch elevates the toe even when the heel is stationary."""

from __future__ import annotations

from itertools import product

from .gait_truncation import FIELDS
from .gait_truncation import PARTIAL_ARMS as ARMS
from .gait_truncation import measure as cut
from .lafan_report import grouped


def trials():
    for hz, phase, mm, pitch, side, context in product(
        (30, 60, 120),
        (0.0, 0.37, 0.72),
        (0.0, 3.0, 3.5, 5.0, 7.0),
        (-12, -8, -4, 4, 12),
        ("head", "tail"),
        (5, 8, 12),
    ):
        yield ("run", hz, 8, 3.1, phase, mm, pitch, 0, side, context)


def measure(spec):
    return cut(spec, partial=True)


def summarize(rows):
    specs = list(trials())
    if len(rows) != len(specs) * len(ARMS):
        raise ValueError("incomplete endpoint controls")
    for i, r in enumerate(rows):
        k, j = divmod(i, len(ARMS))
        if tuple(r[f] for f in FIELDS) != specs[k] or r["arm"] != ARMS[j]:
            raise ValueError("endpoint order")
    skip = (*FIELDS, "first", "end")
    return dict(
        cases=rows,
        summary=grouped(rows, ("kind", "hz", "arm"), skip=skip),
        by_height=grouped(rows, ("kind", "side", "mm", "arm"), skip=skip),
        by_pitch=grouped(rows, ("pitch_mm", "mm", "arm"), skip=skip),
    )
