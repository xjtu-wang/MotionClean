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


def test_single_bridge_interventions_have_same_bounds_and_clock():
    from scripts.noise_bridges import center, pulse, targets

    offsets = pulse("smooth_up")
    faster = pulse("rapid_up")
    assert np.count_nonzero(offsets) == np.count_nonzero(faster) == 29
    assert offsets[15] == faster[15] == 0.003 and offsets[0] == offsets[-1] == 0
    assert max(abs(np.diff(faster, n=2))) > 10 * max(abs(np.diff(offsets, n=2)))
    np.testing.assert_array_equal(np.sort(offsets), np.sort(faster))
    np.testing.assert_array_equal(-offsets, pulse("smooth_down"))
    np.testing.assert_array_equal(-faster, pulse("rapid_down"))
    sites = targets()
    assert sum(g == 0 for _, _, _, g, *_ in sites) == 71
    assert {g for _, _, _, g, *_ in sites} == set(range(25))
    assert all(a <= center(a, b) < b for _, a, b, *_ in sites)


def test_breaking_the_span_and_breaking_the_gap_are_distinct():
    from motionclean.document_cross import pack
    from scripts.noise_bridge_tables import score

    n = 125
    x = np.ones(n, bool)
    before = x.copy()
    before[65:69] = False

    def classify(pos):
        c = np.zeros(n, bool)
        c[pos] = True
        record = dict(
            keep={
                k: pack(before if k == "incomplete" else x)
                for k in ("incomplete", "practical", "pressure0", "practical_solved5")
            },
            allowed=pack(x),
            source_edge=pack(c),
            edge=pack(c),
        )
        r = score(("example", 65, 69, 0, 0, n), "test", record, n)
        return r["connected"], r["in_long"], r["intact"]

    assert classify(0) == (1, 1, 1)
    assert classify(23) == (1, 1, 0)
    assert classify([64, 70]) == (1, 0, 0)
    assert classify(65) == classify(69) == (0, 0, 0)


@pytest.fixture
def numerical_archive():
    from scripts.build_noise_report import FOLDER

    if not FOLDER.exists():
        pytest.skip("paired results not installed, see docs/tolerance-replay.md section 7")
    return FOLDER


def test_archived_inputs_have_full_pairs_and_global_peaks(numerical_archive):
    from scripts.build_noise_report import COUNTS, assemble
    from scripts.noise_tables import PROBES, tracking_inputs
    from scripts.tolerance_inputs import load

    with pytest.raises(ValueError, match="incomplete audit"):
        assemble({"meta": []})
    log = {k: load(numerical_archive, k) for k in ("meta", "track", "probe")}
    assert all(len(v) == COUNTS[k] for k, v in log.items())
    starts = log["meta"][0]["starts"]
    arms, w, t = tracking_inputs(log, starts)
    assert len(t) == 2 * len(arms) == 46
    assert sum(len(r["failed"]) for r in t.values()) == 12144
    import csv

    with (numerical_archive / "features.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(arms)
    for row in rows:
        v = w[row["channel"], row["condition"]]
        peak = v[:, PROBES.index("command_peak_mrad")]
        rms = v[:, PROBES.index("command_rms_mrad")]
        assert float(row["command_peak_mrad"]) == pytest.approx(peak.max(), abs=1e-9)
        assert float(row["command_rms_mrad"]) == pytest.approx(rms.mean(), abs=1e-9)
    assert w["source", "rapid_3"][:, PROBES.index("command_rms_mrad")].min() > 0
    with pytest.raises(ValueError, match="schedule"):
        tracking_inputs(log, starts[::-1])
    with pytest.raises(ValueError, match="incomplete replays"):
        tracking_inputs(dict(log, track=log["track"][1:]), starts)
    log["probe"][-1]["values"][0][PROBES.index("estimate_obs_max")] = 1.0
    with pytest.raises(ValueError, match="estimated root"):
        tracking_inputs(log, starts)


@pytest.mark.parametrize("hz,kind", [(30, "reversal"), (60, "turn"), (120, "reversal")])
def test_fixed_3d_feet_under_transverse_force_and_measurement(hz, kind):
    from motionclean.gait_dynamics import required
    from motionclean.kinematics import com_prior
    from motionclean.tolerance_controls import forces
    from scripts.noise_bridges import center, pulse
    from scripts.noise_contacts import additive
    from scripts.noise_loads import locate, shifted

    params = (hz, 0.35, 0.012, 4, 13)
    m, t, _ = additive("zero", *params)
    y, zone, meta = additive(kind, *params)
    assert meta["com_mm"] > 0
    np.testing.assert_array_equal(t, zone)
    ids = [m.names.index(side + joint) for side in ("Left", "Right") for joint in ("Ankle", "Ankle_tip")]
    np.testing.assert_allclose(m.xyz[:, ids], y.xyz[:, ids], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(m.raw[~t], y.raw[~t])
    a, b = locate(zone)

    def demand(x):
        return required(com_prior(x)[a - 1 : b + 1], x.dt)

    np.testing.assert_allclose(demand(y) - demand(m), forces(kind, b - a, 13), rtol=0, atol=2e-7)
    for key in ("rapid_down", "smooth_up"):
        changed = shifted(y, zone, key)
        diff = changed.xyz[:, m.root, 2] - y.xyz[:, m.root, 2]
        pos = center(a, b) - hz // 2
        np.testing.assert_allclose(diff[pos : pos + hz + 1], pulse(key, hz), rtol=0, atol=1e-14)
        assert np.count_nonzero(diff) == hz - 1
        np.testing.assert_allclose(
            demand(changed) - demand(shifted(m, t, key)), forces(kind, b - a, 13), rtol=0, atol=2e-7
        )
    zone = zone.copy()
    zone[a + 1] = False
    with pytest.raises(ValueError, match="disconnected"):
        locate(zone)


def test_archived_bridge_positions_require_complete_pairs(numerical_archive):
    from scripts.noise_bridge_tables import bridges
    from scripts.tolerance_inputs import load

    observations = load(numerical_archive, "bridges")
    summary = bridges(observations)["bridge_summary"]
    joint = [r for r in summary if r["condition"] == "all"]
    assert [r["sites"] for r in joint] == [71, 38]
    assert all(0 <= r["in_long"] <= r["connected"] <= r["sites"] for r in joint)
    with pytest.raises(ValueError, match="single-site"):
        bridges(observations[1:] + observations[1:2])
    with pytest.raises(ValueError, match="mismatched"):
        bridges([dict(observations[0], source="bad")] + observations[1:])


def test_known_loads_remain_paired_under_shift(numerical_archive):
    from scripts.noise_load_tables import loads
    from scripts.tolerance_inputs import load

    items = load(numerical_archive, "loads")
    bounds = load(numerical_archive, "repair")
    checks = [r for r in load(numerical_archive, "boundary") if "group" in r]
    tables = loads(items, bounds, checks)
    rows = tables["load_summary"]
    assert {r["cases"] for r in rows if r["category"] == "nonzero"} == {384}
    assert len(tables["load_trials"]) == 432 * 5 * 3
    assert all(r["became_whole"] == r["lost_whole"] == 0 for r in rows if r["condition"] == "clean")
    assert all(r["extra_whole"] == r["extra"] == 0 for r in rows if r["tier"] == "incomplete")
    with pytest.raises(ValueError, match="incomplete"):
        loads(items[1:] + items[1:2], bounds, checks)
    with pytest.raises(ValueError, match="case changed"):
        loads([dict(items[0], phase=3)] + items[1:], bounds, checks)
    with pytest.raises(ValueError, match="force reconstruction"):
        loads(items, [dict(bounds[0], end=1)] + bounds[1:], checks)


@pytest.mark.parametrize("hz", [30, 60, 120])
def test_tension_warning_uses_position_and_does_not_cross_a_cut(hz):
    from motionclean.dynamics import G
    from scripts.noise_boundary import warnings

    x = np.arange(hz, dtype=float) / hz
    y = -0.5 * G * x * x
    k, j = hz // 3, hz // 3 + hz // 6
    ok = np.ones(len(x), bool)
    off = np.zeros(len(x), bool)
    assert not any(v.any() for v in warnings(y, 1 / hz, ok, off).values())
    y[[k, j]] += 0.0022
    m = warnings(y, 1 / hz, ok, off)
    assert np.flatnonzero(m["single10"]).tolist() == [k, j]
    assert np.flatnonzero(m["pair10"]).tolist() == list(range(k, j + 1))
    assert not m["pair15"].any()
    cut = off.copy()
    cut[k + 2] = True
    assert not warnings(y, 1 / hz, ok, cut)["pair10"].any()
    bad = ok.copy()
    bad[j + 1] = False
    assert not warnings(y, 1 / hz, bad, off)["pair10"].any()
    # Reversing time must reverse the interval exactly.
    inv = warnings(y[::-1], 1 / hz, ok, off)
    for k, v in inv.items():
        np.testing.assert_array_equal(v[::-1], m[k])


def test_second_phase_panel_has_distinct_timing():
    from motionclean.tolerance_controls import cases
    from scripts.noise_heldout import KINDS, jobs

    first = {s[3] for s in cases() if s[0] == "forces"}
    later = list(jobs())
    assert len(later) == 240
    assert len({s[3] for s in later}) == 48
    assert set(s[3] for s in later).isdisjoint(first)
    for group in range(48):
        assert tuple(s[1] for s in later if s[-1] == group) == KINDS


def test_source_only_mode_skips_the_policy_log(tmp_path, monkeypatch):
    import scripts.build_noise_report as report

    monkeypatch.setattr(report, "COUNTS", dict(synthetic=1, meta=1, track=1, probe=1))
    (tmp_path / "synthetic.jsonl").write_text('{"kind":"test"}\n')
    assert dict(report.measurements(tmp_path, source_only=True)) == {"synthetic": [{"kind": "test"}]}
    with pytest.raises(FileNotFoundError):
        dict(report.measurements(tmp_path))
    with pytest.raises(ValueError, match="incomplete audit"):
        report.assemble({"synthetic": [{}], "meta": [{}]}, source_only=True)


def test_rechecking_contact_peaks_preserves_load_conflicts():
    from types import SimpleNamespace

    from motionclean.gait_bounds import pressure
    from scripts.noise_peaks import review_peaks

    n = 7
    off = np.zeros(n, bool)
    t = SimpleNamespace(
        contact=np.array([1, 1, 1, 0, 1, 1, 1], bool),
        low=np.full(n, 0.003),
        cuts=off,
        f=dict(dt=1 / 30, quality=np.zeros(n), valid=~off),
    )
    q = np.zeros((n, 3))
    q[[2, 4], 2] = 1.7
    original = pressure(t, q)["spaced"]
    assert np.flatnonzero(original).tolist() == [2, 3, 4]

    def expected(allow=True, *, warning=off):
        marks = review_peaks(t, q, original, warning)
        assert marks["base"].sum() == 3
        assert marks["adjacent"].sum() == (0 if allow else 3)
        assert not marks["removed"].any()
        return marks["offset"]

    assert not expected().any()
    expected(False, warning=original)
    q[3, 2] = 0.35
    expected(False)
    q[3, 2] = 0
    t.contact[2] = False
    expected(False)
    t.contact[2] = True
    t.low[:] = 0.00401
    assert expected(False).sum() == 3
    t.cuts = off.copy()
    t.cuts[3] = True
    assert not pressure(t, q)["spaced"].any()


def test_paired_review_reopens_only_after_complete_solve():
    from motionclean.tolerance_controls import cases
    from scripts.noise_contacts import additive
    from scripts.noise_loads import shifted
    from scripts.noise_peak_tables import replay
    from scripts.noise_peaks import study
    from scripts.tolerance_inputs import bits

    job = next(j for j in cases() if j[:2] == ("forces", "zero"))
    m, zone, _ = additive(*job[1:])
    record = study(shifted(m, zone, "smooth_up"))
    n = len(zone)
    masks = replay(record, record["masks"]["base"], record["edge"], n)
    assert bits(record["echo"], n)[zone].all()
    assert not masks["base"][zone].any()
    assert masks["adjacent"][zone].all()
    with pytest.raises(ValueError, match="starting mask"):
        replay(record, record["masks"]["adjacent"], record["edge"], n)


def test_bridge_annotations_are_optional_for_source_replay(tmp_path, monkeypatch):
    from scripts import document_examples

    monkeypatch.setattr(document_examples, "DEST", tmp_path / "run-tolerance")
    assert document_examples.bridge_checks()(1, "example", 2, 3, []) == {}
    # A partially installed audit must not be mistaken for a complete one.
    (tmp_path / "run-noise").mkdir()
    with pytest.raises(FileNotFoundError):
        document_examples.bridge_checks()
