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


def test_policy_target_paths_change_only_requested_arrays():
    from scripts.run_noise_policy import make_targets

    motion = np.zeros((WINDOW, 36))
    motion[:, 3] = 1
    mapped = motion.copy()
    mapped[:, 7] = 0.1
    rows = [("run1_subject2", 0, {"clean": motion, "permuted_3": mapped})]
    clean = make_targets(rows, "baseline", "clean")
    assert clean.shape == (1, 201, 36)
    np.testing.assert_array_equal(clean, make_targets(rows, "baseline", "duplicate"))
    shifted = make_targets(rows, "direct", "constant_3")
    np.testing.assert_allclose(shifted[0, :, 2], 0.003)
    altered = make_targets(rows, "direct", "permuted_3")
    np.testing.assert_array_equal(altered[:, :, 3:], clean[:, :, 3:])
    assert np.max(np.abs(altered[0, :, 2])) > 0.002
    source = make_targets(rows, "source", "permuted_3")
    np.testing.assert_array_equal(source[:, :, :7], clean[:, :, :7])
    np.testing.assert_allclose(source[:, :, 7], 0.1)
    assert not motion[:, 2].any()
    with pytest.raises(ValueError):
        make_targets(rows, "unknown", "clean")
