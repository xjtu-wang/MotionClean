"""Order and sign comparisons must be paired before any release decision."""

import numpy as np
import pytest

from scripts.noise_signals import ACTIVE, PEAKS, SOURCE, WINDOW, experiment, magnitude, waveform


def test_controlled_offsets_keep_exact_samples():
    for i in range(48):
        for mm in PEAKS:
            slow = waveform(f"slow_{mm}", i)
            np.testing.assert_allclose(slow.mean(), 0, atol=1e-18)
            assert magnitude(slow)["peak_mm"] == pytest.approx(mm)
            assert np.count_nonzero(slow) == 88 and len(slow[ACTIVE]) == 89
            assert np.all(slow[:16] == 0) and np.all(slow[105:] == 0)
            for kind in ("rapid", "permuted"):
                other = waveform(f"{kind}_{mm}", i)
                np.testing.assert_array_equal(np.sort(other), np.sort(slow))
                np.testing.assert_array_equal(other == 0, slow == 0)
                assert magnitude(other)["max_g"] > magnitude(slow)["max_g"]
            for kind, sign in (("raised", 1), ("lowered", -1)):
                np.testing.assert_array_equal(waveform(f"{kind}_{mm}", i), sign * abs(slow))
    for kind in ("resample1", "resample2"):
        x = waveform(f"{kind}_3", 0)
        y = waveform("permuted_3", 0)
        np.testing.assert_array_equal(np.sort(x), np.sort(y))
        assert not np.array_equal(x, y)


def test_window_and_seed_are_shared_with_retargeting():
    for i, take in enumerate(SOURCE):
        starts, z = experiment(take, 7200, "permuted_3")
        assert np.count_nonzero(z) == 88 * 12
        assert z[0] == z[-1] == 0
        for j, a in enumerate(starts):
            np.testing.assert_array_equal(z[a : a + WINDOW], waveform("permuted_3", 12 * i + j))
    with pytest.raises(ValueError):
        waveform("slow_99", 0)
    with pytest.raises(ValueError):
        waveform("slow_3", 48)
    with pytest.raises(ValueError):
        experiment(take, 1100, "slow_3")
