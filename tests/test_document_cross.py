"""Unit tests on unmodified clocks and matched synthetic controls."""

from __future__ import annotations

import numpy as np
import pytest

from motionclean.document_cross import change, pack, quality_pair
from motionclean.scene_controls import control_motion
from motionclean.tolerance_controls import control
from scripts.document_hold import diagnostic, more_observable
from scripts.document_report import cells, gated, site_range, structural
from scripts.document_single import seam
from scripts.document_stress import intervene, sites_for
from scripts.tolerance_inputs import bits


def test_clock_and_missing_planes():
    vals = np.array([np.nan, np.nan, 0.0, 5e-10, 1.0, 1.0, np.nan])
    assert change(vals).tolist() == [False, False, True, False, True, False, True]
    rng = np.random.default_rng(2621)
    for n in (1, 7, 8, 9, 63, 109):
        x = rng.random(n) > 0.5
        np.testing.assert_array_equal(bits(pack(x), n), x)
    with pytest.raises(ValueError):
        bits("ff", 7)
    with pytest.raises(ValueError):
        pack(vals)


def test_joint_counts_keep_one_denominator():
    old = np.array([True, False, True, False, True])
    new = np.array([False, True, True, False, True])
    assert cells(old, new) == dict(both=2, doc_only=1, current_only=1, neither=1)
    assert cells(old, new, old) == dict(both=2, doc_only=1, current_only=0, neither=0)
    with pytest.raises(ValueError):
        cells(old, new.astype(int))
    with pytest.raises(ValueError):
        cells(old, new[1:])


def test_measured_lafan_clock_and_cuts():
    y = np.ones(182, bool)
    c = np.zeros_like(y)
    c[[30, 61, 121]] = True
    expected = y.copy()
    expected[:30] = False
    np.testing.assert_array_equal(gated(y, c, 0.033333), expected)
    np.testing.assert_array_equal(gated(y, c, 1 / 30), y)
    assert structural(y, c, 0.033333) == dict(
        kept=182, clips=4, short=1, short_frames=30, singles=0, long_clips=1, long_frames=61
    )
    assert seam(y, c, 61) is None
    assert seam(y, c, 62) == [61, 121]
    y[61] = False
    assert seam(y, c, 62) is None


def test_disclosed_and_hidden_loss_share_positions_not_clocks():
    m = control_motion("static", 30)
    sites = np.array([32, 108])
    explicit, i = intervene(m, sites, "explicit")
    hidden, j = intervene(m, sites, "missing")
    assert j.tolist() == i.tolist() == [32, 107]
    np.testing.assert_array_equal(hidden.xyz, explicit.xyz)
    np.testing.assert_array_equal(np.diff(hidden.frames), 1)
    assert (np.diff(explicit.frames)[i - 1] == 2).all()
    f, _, _ = quality_pair(explicit)
    assert f["doc_cut"][i].all() and f["now_cut"][i].all()
    assert site_range("missing", 13, "originals") == (12, 14)
    assert site_range("jitter_3", 17, "originals") == (13, 22)
    assert (np.diff(sites_for(7500, 73)) > 80).all()


@pytest.mark.parametrize(
    "mm,flat,candidate", [(0, True, True), (3, True, True), (30, True, False), (150, False, False)]
)
def test_repeat_has_a_matched_static_control(mm, flat, candidate):
    m, target, _ = control(("hold", "still", 30, mm, 2.0))
    moved = more_observable(m, 30)
    result, hit = diagnostic(moved, target)
    assert not any("/repeat/" in k for k in hit)
    assert result["doc_native"][0] == 60
    assert result["now_flat"][0] == 60 * flat
    assert result["practical_solved5"][0] == 60 * candidate
    f, e, _ = quality_pair(m)
    assert not f["doc"][target].all()
    assert any("repeat/identical_channels" in key for key in e)


def test_nominal_foot_and_kinematic_counterexample():
    from scripts.document_tempo import counterexample

    a = counterexample("erf")
    assert (a["simple"], a["signal"], a["votes"], a["doc"], a["now"]) == (0, 1, 12, 0, 0)
    assert -40 < a["cop_min_mm"] < 0 < a["cop_max_mm"] < 65
    assert 0 < a["min_normal"] < 1 < a["max_normal"] < 2
    assert a["friction"] < 0.20


def test_reversal_variants_keep_cuts_fixed():
    from scripts.document_thresholds import SETTINGS, variants

    x = control_motion("static", 30)
    from motionclean.scene_controls import _motion

    raw = x.raw.copy()
    raw[76:85, 2] += 0.003 * (-1.0) ** np.arange(9)
    edited = _motion(x, x.nodes, raw, 30)
    edge, result = variants(edited)
    assert not bits(edge, len(x.frames)).any()
    assert set(result) == set(SETTINGS) | {"no_jitter"}
    q = {k: bits(z["quality"], len(x.frames)) for k, z in result.items()}
    for k, r in result.items():
        assert not (q["base"] & ~q[k]).any()
        assert not (bits(r["flat"], len(x.frames)) & ~q[k]).any()
    assert q["no_jitter"].sum() > q["base"].sum()


def test_fresh_sites_do_not_touch_the_development_interventions():
    from scripts.document_thresholds import new_sites
    from scripts.run_tolerance_tracker import select_windows

    old = sites_for(7210, 2)
    windows = np.array(select_windows(7210, "human", False)) + 60
    a = new_sites("run1_subject2", 7210, 2)
    np.testing.assert_array_equal(a, new_sites("run1_subject2", 7210, 2))
    assert len(a) == 6 and np.diff(a).min() > 140
    assert abs(a[:, None] - np.r_[old, windows]).min() > 115


def test_rotation_hint_cannot_look_across_a_cut():
    from scripts.document_thresholds import angular_reversals, foot

    x = control_motion("static", 30)
    n = len(x.time)
    z = np.zeros(n, dtype=np.int8)
    cuts = np.zeros(n, dtype=bool)
    edited = foot(x, np.array([80]), 1)
    assert not angular_reversals(x, z, cuts).any()
    assert angular_reversals(edited, z, cuts)[80]
    cuts[2::4] = True
    assert not angular_reversals(edited, z, cuts).any()


def test_chain_swaps_only_quality_and_rebuilds_support():
    from motionclean.gait_controls import sequence
    from motionclean.tolerance_verify import compare
    from scripts.document_chain import rebuild, settings

    m = sequence("gravity", fps=30, stride=12, airtime=5).motion
    n = len(m.frames)
    original, reference = compare(m)
    q, c = settings(m)["base"]
    replay = rebuild(m, q, c)
    np.testing.assert_array_equal(bits(replay["edge"], n), original.cuts)
    for label, field in replay["keep"].items():
        np.testing.assert_array_equal(bits(field, n), reference[label])
    # Artificially move both a cut and a quality review into the same
    # known good interval. Neither decision may be bypassed downstream.
    assert reference["incomplete"][92]
    q[92] = 1
    c[94] = True
    trial = rebuild(m, q, c)
    assert bits(trial["edge"], n)[94] and not bits(trial["allowed"], n)[92]
    assert all(not bits(field, n)[92] for field in trial["keep"].values())
    assert (q[92], c[94]) == (1, True)


def test_source_report_needs_no_robot_records_or_gait_bank(tmp_path, monkeypatch, capsys):
    import csv
    import shutil
    import sys

    from scripts.document_report import main
    from scripts.tolerance_inputs import DEST

    folder = tmp_path / "measures"
    folder.mkdir()
    for name in ("doc-raw.jsonl.xz", "doc-feet.jsonl.xz"):
        shutil.copyfile(DEST / "measures" / name, folder / name)
    out = tmp_path / "source"
    monkeypatch.setattr(sys, "argv", ["audit", "--folder", str(tmp_path), "--out", str(out)])
    main()
    assert len(list(out.glob("*.csv"))) == 12
    matrix = (out / "doc_cross.csv").read_text()
    assert capsys.readouterr().out == matrix
    assert "A,496672,486166,44,9563,899\n" in matrix
    assert "trial" not in matrix
    with (out / "doc_windows.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1000
    assert sum(int(r["whole_R2_long"]) for r in rows) == 437
    # The standalone command rejects in-place overwrites.
    with pytest.raises(SystemExit, match="2"):
        main()
