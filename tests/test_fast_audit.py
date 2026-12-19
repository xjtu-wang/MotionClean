"""Independent counts for the paired fast-window audit."""

from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from motionclean import contact_review
from motionclean import fast_audit as fa
from motionclean.build_views import flat_mask
from motionclean.core import digest, read, rows
from motionclean.ingest import forward
from motionclean.inventory import inventory
from motionclean.pipeline import scan, verify_snapshot
from motionclean.quality_scan import features, quality_scan
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig, classify, scene_scan
from motionclean.training import Windows


def ledger(fps=60):
    """Mask accounting fixture. Script speed and conflict fields, no physics claims."""
    m = control_motion("static", fps)
    f, _ = scene_scan(m, np.zeros(len(m.time), np.int8), every_frame=True)
    f["velocity"][:] = [3.4, 0, 0]
    f["proposal_guard"][:] = True
    f["derivative_ok"][:] = True
    f["dynamic"][:] = 0
    f["d_status"][:] = "solved"
    return f, m.xyz[:, m.root]


def test_stencil_positive_negative_and_overlap():
    records = {r["case"]: r for r in fa._stencils()}
    assert {k: v["centers"] for k, v in records.items()} == dict(
        clean=240, cut=120, level=120, frame=119, overlap=90
    )
    assert records["overlap"]["loss_sets_s"] == pytest.approx(
        {"frame": 30 / 120, "cut": 29 / 120, "frame+cut": 91 / 120}
    )


def test_one_d_conflict_affects_neighbors_and_derivative_guard():
    f, hip = ledger(120)
    f["dynamic"][310] = 0.3
    r = fa.analyze(f, hip)
    d = r["paired"]["G+D"]
    assert d["phases_s"] == pytest.approx(dict(before=45 / 120, at=1 / 120, after=75 / 120))
    assert d["contacts_s"] == pytest.approx({"grounded_else": 121 / 120})
    assert d["metrics"]["derivative_only_s"] == pytest.approx(0.25)
    stats = r["arms"]["G+D"]["metrics"]
    assert stats["direct_s"] == pytest.approx(1 / 120)
    assert stats["source_edge_s"] == stats["window_only_s"] == 1.0
    assert stats["fast_center_s"] == pytest.approx(479 / 120)


def test_zero_fast_centers_does_not_mean_zero_exposure_or_whole_event():
    f, hip = ledger()
    f["velocity"][:] = [3.0, 0.0, 100.0]
    f["velocity"][150:153, 0] = 3.01
    f["velocity"][350, 0] = np.nan
    f["dynamic"][170] = 0.4
    f["frame"] += 1000
    r = fa.analyze(f, hip)
    assert r["source_counts"]["no_velocity_s"] == pytest.approx(1 / 60)
    assert len(r["events"]) == 1 and r["events"][0]["source"] == (1150, 1153)
    assert "context" in r["events"][0]["arms"]["G"]
    assert r["events"][0]["arms"]["G+D"] == ["whole", "touched"]
    stats = r["arms"]["G+D"]["metrics"]
    # [150,153) touches centers [112,176). A conflict at 170 removes [132,194).
    assert stats["fast_center_s"] == 0
    assert stats["native_touch_s"] == pytest.approx(64 / 60)
    assert stats["touch_s"] == stats["touch_only_s"] == pytest.approx(20 / 60)
    assert stats["fast_s"] == stats["window_only_s"] == pytest.approx(3 / 60)
    assert stats["center_events"] == stats["context_events"] == 0


def test_nonfoot_is_policy_and_overlapping_causes_are_not_additive():
    f, hip = ledger()
    j = 160
    mask = f["kinds"] == "palm"
    f["active"][j] = mask
    f["grounded"][j] = mask
    f["sites"][j, mask, 2] = f["plane"][j]
    f["prop_gap"][j] = True
    f["v4_semantic"][j] = True
    f["dynamic"][j] = 0.5
    r = fa.analyze(f, hip)
    assert r["arms"]["G"]["loss_sets_s"] == pytest.approx({"policy": 62 / 60})
    fusion = r["arms"]["fusion"]
    assert fusion["loss_sets_s"] == pytest.approx({"policy+v4+V+D": 62 / 60})
    assert fusion["overlap_s"]["G"] == 0
    for tag in ("policy", "v4", "V", "D"):
        assert fusion["overlap_s"][tag] == pytest.approx(62 / 60)
    assert r["paired"]["fusion"]["metrics"]["lost_s"] == 0


def test_flight_can_add_coverage_and_uncertain_geometry_remains_separate():
    f, hip = ledger()
    f["grounded"][120:160] = False
    f["active"][120:160] = False
    f["flight"][120:160] = True
    f["terrain"][275] = 0
    r = fa.analyze(f, hip)
    g = r["arms"]["G"]
    d = r["arms"]["G+D"]
    assert g["overlap_s"]["unresolved_support"] > 0
    assert d["overlap_s"]["unresolved_support"] == 0
    assert g["overlap_s"]["plane"] == d["overlap_s"]["plane"] == pytest.approx(62 / 60)
    pair = r["paired"]["G+D"]["metrics"]
    assert pair["added_s"] == pytest.approx(
        d["metrics"]["fast_center_s"] - g["metrics"]["fast_center_s"]
    )
    assert pair["added_s"] > 0 and pair["lost_s"] == 0


@pytest.mark.parametrize("fps,n", [(30, 74), (60, 148), (120, 295)])
def test_inferred_fast_switch_and_true_short_flight(fps, n):
    for gap in (0, 0.10):
        trace = fa.gait(fps, gap)
        f = fa.infer(trace, SceneConfig())
        r = fa.analyze(f, fa._markers(trace).xyz[:, 0])
        d = r["paired"]["G+D"]
        assert r["arms"]["G"]["metrics"]["fast_center_s"] == pytest.approx(n / fps)
        if gap == 0:
            assert d["contacts_s"] == pytest.approx({"no_contact_impact": n / fps})
            assert d["all_conflicts_s"]["no_contact"] == pytest.approx(n / fps)
            assert d["all_conflicts_s"]["probe"] == pytest.approx(n / fps)
            assert d["metrics"]["neighbor_only_s"] > d["metrics"]["direct_s"]
        else:
            assert d["metrics"]["lost_s"] == pytest.approx(n / fps if fps == 30 else 0)
        assert r["arms"]["native"]["metrics"]["context_events"] == 0


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_fast_translation_without_a_fixed_support_cannot_be_a_d_loss(fps):
    m = control_motion("static", fps)
    raw = m.raw.copy()
    raw[:, 0] += 3.4 * m.time
    p, q, r, valid = forward(m.nodes, raw, 1, "Z")
    m = replace(m, xyz=p, local=q, world=r, raw=raw, valid=valid)
    af = features(m)
    a = quality_scan(af, "A1")
    f, _ = scene_scan(m, a["mask"], cut_edges=a["cut_edges"])
    result = fa.analyze(f, af["hip"])
    counts = result["source_counts"]
    assert counts["fast_s"] == counts["fast_force_unchecked_s"] == counts["fast_no_contact_s"] == 6.0
    assert counts["fast_force_checked_s"] == 0
    native = result["arms"]["native"]["metrics"]["fast_center_s"]
    assert native > 4.9
    assert result["arms"]["G"]["loss_sets_s"] == pytest.approx({"G": native})
    assert result["paired"]["G+D"]["metrics"]["lost_s"] == 0


def brute(f, w, arm):
    """Deliberately enumerate every dependency without erosion, prefixes or exposure()."""
    keep = f["valid"].copy()
    n = len(keep)
    edges = np.r_[False, (np.diff(f["frame"]) != 1) | (np.diff(f["time"]) > 1.5 * float(f["dt"]))]
    if arm != "native":
        keep &= f["quality"] == 0
        edges |= f["cut_edges"]
    if arm not in ("native", "A1"):
        z = {**f, **classify(f, SceneConfig(), arm)}
        keep &= flat_mask(z)
        edges[1:] |= ~np.isclose(f["plane"][1:], f["plane"][:-1], rtol=0, atol=1e-9, equal_nan=True)
    fast = f["valid"] & (f["span"] >= 0) & (np.hypot(*f["velocity"][:, :2].T) > 3)
    totals = Counter()
    for i in range(n):
        a = i - w.history - w.derivative
        b = i + w.future + w.derivative + 1
        if a < 0 or b > n or not keep[a:b].all() or edges[a + 1 : b].any():
            continue
        totals["center"] += int(fast[i])
        totals["touch"] += int(fast[a:b].any())
    return totals


@pytest.mark.parametrize("w", [Windows(0, 0, 0), Windows(1, 9, 3), Windows(15, 30, 8)])
def test_independent_counts_across_review_force_level_clock_and_id_boundaries(w):
    rng = np.random.default_rng(701)
    f, hip = ledger()
    f["frame"][88:] += 2
    f["time"][278:] += 0.3
    f["cut_edges"][[88, 176, 278]] = True
    f["span"][:] = np.cumsum(f["cut_edges"])
    f["quality"][[61, 130]] = 1
    f["plane"][204:] += 0.002
    f["terrain"][292:303] = 0
    f["dynamic"][[149, 228]] = 0.3
    f["velocity"][rng.random(len(f["frame"])) < 0.6, 0] = 2.95
    r = fa.analyze(f, hip, windows=w)
    for arm, result in r["arms"].items():
        expected = brute(f, w, arm)
        m = result["metrics"]
        assert m["fast_center_s"] == pytest.approx(expected["center"] / 60)
        assert m["touch_s"] == pytest.approx(expected["touch"] / 60)
        assert sum(result["loss_sets_s"].values()) == pytest.approx(
            m["native_center_s"] - m["fast_center_s"]
        )
        assert sum(result["touch_loss_sets_s"].values()) == pytest.approx(
            m["native_touch_s"] - m["touch_s"]
        )
        assert m["source_edge_s"] + m["direct_s"] + m["window_only_s"] + m[
            "fast_center_s"
        ] == pytest.approx(m["fast_s"])
    for arm, result in r["paired"].items():
        m = result["metrics"]
        for key in ("phases_s", "contacts_s"):
            assert sum(result[key].values()) == pytest.approx(m["lost_s"])
            assert sum(result["touch_" + key].values()) == pytest.approx(m["touch_lost_s"])


def test_verified_cache_no_blind_and_no_eligible_fast_event(tmp_path, fixture_path, monkeypatch):
    run, out = tmp_path / "fixed", tmp_path / "audit"
    inventory("synthetic", fixture_path.parent, run)
    scan(fixture_path.parent, run, "pairedA1")
    root = run / "scans" / "pairedA1"
    base = contact_review.frozen
    monkeypatch.setattr(
        contact_review, "frozen", lambda r: base(r) + [dict(split="test", id="unreadable")]
    )
    report = fa.run_study(out, run=run, tag="pairedA1")
    assert report["takes"] == 1 and report["approved_training_seconds"] == 0
    assert report["controls"] == len(list(rows(out / "controls.jsonl"))) == 14
    assert report["splits"]["development"]["fast_takes"] == 0
    grouped = list(rows(out / "strata.jsonl"))
    assert sum(x["stratum"] == "all" for x in grouped) == len(fa.ARMS) + len(fa.PAIRS)
    assert verify_snapshot(root)
    assert all(digest(out / k) == v for k, v in read(out / "checksums.json").items())
    records = list(rows(out / "by_take.jsonl"))
    with pytest.raises(ValueError, match="duplicate"):
        list(fa.aggregate(records + records))
    with pytest.raises(FileExistsError):
        fa.run_study(out, run=run, tag="pairedA1")
    with pytest.raises(ValueError, match="blind"):
        fa._case(({"split": "test"}, None, None, None, None))
    cache = next((root / "cache").glob("*.b.npz"))
    cache.write_bytes(b"changed synthetic copy")
    with pytest.raises(ValueError, match="checksum"):
        fa.run_study(tmp_path / "changed", run=run, tag="pairedA1")
