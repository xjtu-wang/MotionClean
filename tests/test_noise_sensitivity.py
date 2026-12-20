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


def test_time_mass_and_pairing():
    from scripts.noise_tables import METRICS, pair_stats

    def record(early, numbers, seed):
        return dict(
            condition="dr",
            trials=2,
            xi=seed,
            failed=early,
            errors=np.repeat(np.array(numbers)[:, None], len(METRICS), axis=1),
        )

    a = record([-1, -1, 9, 11], [2, 3, 4, 5], "pair")
    b = record([-1, 4, -1, 2], [4, 99, 99, 99], "pair")
    r = pair_stats(a, b, [0, 1])
    assert [r[k] for k in ("shared", "lost", "gained", "neither")] == [1, 1, 1, 1]
    assert r["ankle_z_mm_delta"] == 2 and r["windows"] == 1
    assert pair_stats(a, b, [1])["ankle_z_mm_delta"] == ""
    with pytest.raises(ValueError, match="unpaired"):
        pair_stats(a, dict(b, xi="different"), [0, 1])


def test_structural_carry_is_source_aligned():
    from scripts.noise_tables import structural

    y = np.ones(121, bool)
    c = np.zeros_like(y)
    ref = y, c, y
    t = y.copy()
    t[60] = False
    r = structural((t, c, y), ref, 0.033333, [0])
    assert r["long_frames"] == 0 and r["lost"] == r["direct"] == 1
    assert r["fragmented"] == 120 and r["left_fast"] == 121 and r["clips"] == 2
    c2 = c.copy()
    c2[60] = True
    r = structural((y, c2, y), ref, 0.033333, [0])
    assert r["direct"] == 0 and r["new_cut"] == 1
    assert r["long_frames"] == 61 and r["fragmented"] == 60 and r["sustained"] == 61
    assert structural(ref, (y, c2, y), 0.033333, [0])["entered_long"] == 60


def test_conditional_bound_uses_all_gaps_and_whole():
    from scripts.noise_tables import grouped_bounds

    def row(lo, hi):
        return {"bounds": {"test": (lo, hi)}}

    r = dict(**row(1, 11), gaps=[row(4, 5), row(6, 8)])
    assert grouped_bounds(r, "test") == (6, 11)
    r["gaps"][1] = row(11, 4)
    with pytest.raises(ValueError, match="inverted"):
        grouped_bounds(r, "test")


def test_order_does_not_double_count_synergy():
    from scripts.noise_tables import effects

    r = effects(dict(clean=100, labels=95, poses=81, both=60))
    assert r["labels_last"] == -21 and r["poses_last"] == -35
    assert r["interaction"] == -16
    assert r["net"] == r["labels_average"] + r["poses_average"] == -40


@pytest.mark.parametrize("hz,phase", [(30, 0.0), (30, 0.898), (60, 0.3247984), (120, 0.162)])
def test_analytic_launch_keeps_physical_phase(hz, phase):
    from motionclean.gait_dynamics import required
    from motionclean.kinematics import com_prior
    from scripts.noise_contacts import additive

    clean, target, meta = additive("zero", hz, phase, 0.012, 3, 4)
    changed, loc, shift = additive("pulse", hz, phase, 0.012, 3, 4)
    np.testing.assert_array_equal(loc, target)
    assert meta["com_mm"] == 0 and shift["com_mm"] > 0
    a, b = np.flatnonzero(loc)[[0, -1]]

    def demand(m):
        return required(com_prior(m)[a - 1 : b + 2], 1 / hz)

    initial = demand(clean)
    if phase:
        assert initial[0, 2] > 0 and initial[-1, 2] > 0
    delta = demand(changed) - initial
    expected = np.full(len(delta), 0.15)
    expected[len(delta) // 2] = 0.65
    np.testing.assert_allclose(delta[:, 2], expected, atol=2e-7, rtol=0)
    np.testing.assert_allclose(delta[:, :2], 0, atol=2e-7, rtol=0)


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_equal_measurement_has_two_valid_error_models(hz):
    from scripts.noise_drift import twins

    m, z = twins(hz, 2.5)
    # Include both endpoints when the 4.35 s onset falls on the sample grid.
    assert int(z.sum()) == 2 * hz + int((435 * hz) % 100 == 0)
    tip = m.xyz[z, m.names.index("LeftAnkle_tip"), 2]
    np.testing.assert_allclose(tip, 0.0025, atol=1.0e-12, rtol=0)


def test_raised_world_positions_need_valid_anchors_on_both_sides():
    from scripts.noise_controls import generate, perturb
    from scripts.noise_drift import translation

    for mm in (0, 3, 50):
        m, zone, _ = generate(("hold", "still", 30, mm, 2.0))
        x, _ = perturb(m, zone, 17, "rapid_3")
        bad = np.zeros(len(zone), np.int8)
        cuts = np.zeros_like(zone)
        hit = translation(x, bad, cuts)
        assert hit[zone].sum() == (zone.sum() if mm == 50 else 0)
        cuts[np.flatnonzero(zone)[0]] = True
        assert not translation(x, bad, cuts)[zone].any()
        bad[cuts] = 2
        assert not translation(x, bad, np.zeros_like(zone))[zone].any()


def test_world_origin_and_prop_stay_fixed():
    from scripts.noise_controls import generate, perturb

    x, z, _ = generate(("scene", "wall", 30))
    y, i = perturb(x, z, 2, "slow_3")
    other = sorted(set(range(len(x.nodes))) - set(x.human))
    assert len(other) > 1
    np.testing.assert_array_equal(x.xyz[:, other], y.xyz[:, other])
    np.testing.assert_allclose(
        y.xyz[i : i + 121, x.root, 2] - x.xyz[i : i + 121, x.root, 2],
        waveform("slow_3", 2),
        atol=1e-12,
        rtol=0,
    )
