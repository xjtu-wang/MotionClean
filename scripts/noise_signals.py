"""Same 30 Hz samples with controlled order, amplitude or sign. No policy dependencies."""

from __future__ import annotations

import numpy as np

from scripts.run_tolerance_tracker import NATIVE, SEED, SOURCE, select_windows

PROFILES = ("slow", "rapid", "permuted", "raised", "lowered")
PEAKS = (3, 1, 2, 5, 10)
CONDITIONS = ("clean", *(f"{name}_{mm}" for mm in PEAKS for name in PROFILES))
# Two extra draws to check the sensitivity of the 3 mm unordered condition.
SOURCE_CASES = (*CONDITIONS, "resample1_3", "resample2_3")
REPLAY_CASES = ("clean", "duplicate", *(f"{name}_{mm}" for mm in (3, 10) for name in PROFILES))
CROSS_CASES = (*REPLAY_CASES[2:], *SOURCE_CASES[-2:])
WINDOW = 4 * NATIVE + 1
ACTIVE = slice(16, 105)


def waveform(key, index):
    """One 4 s source window, with zero at both ends of a 3 s perturbation.

    Multiplication by 13 permutes the nonzero phases modulo 90. Shuffling also
    leaves the zero at the centre intact. Use the exact same floating point
    values, including for the two unidirectional sign controls.
    """
    out = np.zeros(WINDOW)
    if key in ("clean", "duplicate"):
        return out
    if key not in SOURCE_CASES or not isinstance(index, int) or not 0 <= index < 48:
        raise ValueError("unknown signal or window")
    kind, amount = key.split("_")
    phase = np.arange(1, 3 * NATIVE)
    half = np.sin(np.pi * np.arange(45) / 45)
    table = np.r_[half, -half]
    table *= float(amount) * 0.001 / np.max(half)
    if kind == "rapid":
        phase = phase * 13 % 90
    if kind in ("permuted", "resample1", "resample2"):
        replicate = ("permuted", "resample1", "resample2").index(kind)
        rng = np.random.default_rng(SEED + index + replicate * 10000)
        nonzero = phase != 45
        phase[nonzero] = rng.permutation(phase[nonzero])
    delta = table[phase]
    if kind == "raised":
        delta = abs(delta)
    if kind == "lowered":
        delta = -abs(delta)
    out[ACTIVE] = delta
    return out


def experiment(take, n, key):
    """All 12 preselected windows for one original recording, on its native clock."""
    starts = select_windows(n, "human", False)
    if len(starts) != 12 or min(np.diff(starts)) < WINDOW:
        raise ValueError("expected 12 nonoverlapping windows")
    delta = np.zeros(n)
    idx = list(SOURCE).index(take) * len(starts)
    for j, a in enumerate(starts):
        delta[a : a + WINDOW] = waveform(key, idx + j)
    return starts, delta


def magnitude(signal):
    """RMS within the 89 interior samples, plus largest 30 Hz second difference."""
    inside = signal[ACTIVE]
    return dict(
        peak_mm=float(abs(inside).max() * 1000),
        mean_mm=float(inside.mean() * 1000),
        rms_mm=float(np.mean(inside**2) ** 0.5 * 1000),
        max_g=float(abs(np.diff(signal, n=2)).max() * NATIVE**2 / 9.81),
    )
