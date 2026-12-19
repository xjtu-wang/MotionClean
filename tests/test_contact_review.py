"""Counterfactual controls on synthetic observations only."""

from dataclasses import replace

import numpy as np
import pytest

from motionclean import contact_review as cr
from motionclean.build_views import flat_mask
from motionclean.core import digest, encode, read, rows
from motionclean.inventory import inventory
from motionclean.pipeline import scan, verify_snapshot
from motionclean.scene_scan import SceneConfig, classify, scene_scan
from motionclean.training import Windows

GLOBAL = SceneConfig(terrain_mode="global")


def observed(tr, cfg=SceneConfig()):
    return cr.infer(tr, cfg), cr._markers(tr).xyz[:, 0]


def fk(m, cfg=SceneConfig()):
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8), cfg)
    return f, m.xyz[:, m.root]


def arms(f, flags, variant="fusion"):
    return {r["arm"]: r for r in cr.compare(f, flags) if r["variant"] == variant}


@pytest.mark.parametrize("fps", cr.RATES)
def test_continuous_fast_transfer_only_counts_opportunities(fps):
    tr = cr.gait(fps, 0.0)
    f, hip = observed(tr)
    original = {k: v.copy() for k, v in f.items()}
    flags, events = cr.diagnose(f, hip)
    missing = np.flatnonzero(flags["switch_probe"])
    assert len(missing) == 11 and tr.touching.any(1).all()
    assert not f["grounded"][missing].any()
    assert all(e["side_change"] and e["one_sided_stance"] for e in events)
    assert all(e["impulses"][0]["status"] == "compatible" for e in events)
    assert flags["fast"].all()
    for variant in cr.PAIRS:
        records = arms(f, flags, variant)
        before = records["frozen"]
        upper = records["if_switch_verified"]
        assert before["centers_n"] == records["conservative"]["centers_n"] == 0
        assert upper["centers_n"] == records["no_D"]["centers_n"] > 0
        assert upper["authority"] == "counterfactual_only"
        assert upper["fast_added_center_s"] == upper["added_center_s"]
        assert upper["switch_probe_new_window_s"] == upper["added_center_s"]
        assert upper["sustained_demand_new_window_s"] == 0
        assert np.all(~flat_mask({**f, **cr.review_variant(f, flags, variant)})[missing])
    for k, val in original.items():
        np.testing.assert_equal(f[k], val)


@pytest.mark.parametrize("fps", cr.RATES)
@pytest.mark.parametrize("duration", [1 / 15, 0.10])
def test_short_true_flight_is_not_interpreted_as_missing_contact(fps, duration):
    tr = cr.gait(fps, duration)
    f, hip = observed(tr)
    flags, _ = cr.diagnose(f, hip)
    air = ~tr.touching.any(1)
    assert air.any() and np.all(tr.acc[air, 2] == -cr.G)
    assert not flags["switch_probe"].any()
    assert not flags["impact_probe"][air].any()
    assert not flags["sustained_demand"].any()
    if fps == 30:
        assert flags["impact_probe"].any()
        data = arms(f, flags)
        assert data["if_impacts_verified"]["centers_n"] > data["frozen"]["centers_n"]


@pytest.mark.parametrize("case", ["high_hover", "low_hover", "no_plane", "common_slide"])
def test_negative_controls_do_not_generate_recovery_claims(case):
    tr = cr.make_trace(case, 60)
    f, hip = observed(tr)
    flags, events = cr.diagnose(f, hip)
    assert not flags["switch_probe"].any() and not flags["impact_probe"].any()
    if case == "high_hover":
        assert flags["hover_like"].any() and flags["sustained_demand"].any()
        assert flags["gap_unknown"].any()
        assert all(e["status"] == "unresolved_geometry" for r in events for e in r["impulses"])
    elif case == "low_hover":
        assert flags["height_review"][round(0.6 * tr.fps)]
    elif case == "no_plane":
        assert flags["plane_unresolved"].all()
        assert not flags["hover_like"].any() and flags["unbracketed"].all()
    else:
        assert f["slide_review"].any()
    for record in cr.compare(f, flags):
        if record["arm"] != "no_D":
            assert record["added_s"] == record["added_center_s"] == 0


@pytest.mark.parametrize(
    "change", ["cut", "span", "frame", "clock", "plane", "invalid", "review", "edge"]
)
def test_switch_and_impulse_never_bridge_boundaries(change):
    # This cropped trace needs the archived whole-take plane hypothesis.
    tr = cr.make_trace("fast_handoff", 60)
    f, hip = observed(tr, GLOBAL)
    k = round(0.60 * tr.fps)
    assert cr.diagnose(f, hip)[0]["switch_probe"][k]
    if change == "cut":
        f["cut_edges"][k] = True
    elif change == "span":
        f["span"][k:] += 1
    elif change == "frame":
        f["frame"][k:] += 1
    elif change == "clock":
        f["time"][k:] += float(f["dt"])
    elif change == "plane":
        f["plane"][k:] += 0.15
    elif change == "edge":
        f["edge"][k] = True
    elif change == "review":
        f["quality"][k - 1] = 1
    else:
        f["valid"][k - 1] = False
    flags, events = cr.diagnose(f, hip)
    assert not flags["switch_probe"].any() and not flags["impact_probe"].any()
    assert not any(e["observed"] for e in events)


@pytest.mark.parametrize(
    "change", ["velocity", "clock", "height", "excess", "unsampled", "solver_failed"]
)
def test_unobservable_or_conflicting_momentum_blocks_even_a_geometric_switch(change):
    # This cropped trace needs the archived whole-take plane hypothesis.
    tr = cr.make_trace("fast_handoff", 60)
    f, hip = observed(tr, GLOBAL)
    k = round(0.6 * tr.fps)
    if change == "velocity":
        f["velocity"][k - 3] = np.nan
    elif change == "clock":
        f["time"][k] += 0.001
    elif change == "height":
        f["span_height"][k - 3] = np.nan
    elif change == "excess":
        f["velocity"][k + 3, 0] += 5
    else:
        f["d_status"][k] = "not_sampled" if change == "unsampled" else "solver_failed"
    flags, events = cr.diagnose(f, hip)
    assert not flags["switch_probe"].any() and not flags["impact_probe"].any()
    if change == "excess":
        assert flags["impulse_excess"][k]
    elif change in ("unsampled", "solver_failed"):
        assert not flags["force_checked"][k]
    else:
        assert flags["impulse_unknown"][k]
        assert events[0]["impulses"][0]["status"] not in ("compatible", "excess")


@pytest.mark.parametrize("fps", [30, 59.941, 60, 120])
def test_global_prone_horizontal_motion_adds_only_policy_review(fps):
    for case in ("prone_still", "prone_sweep", "prone_clear"):
        m = cr.prone(case, fps)
        f, hip = fk(m, GLOBAL)
        flags, _ = cr.diagnose(f, hip, GLOBAL)
        assert np.min(m.xyz[:, m.human, 2]) >= -1e-10
        assert np.allclose(hip[:, 2], 0.0841, atol=0.0001)
        assert np.nanmin(f["static_margin"]) > 0.85
        base = classify(f, variant="fusion")
        current = cr.review_variant(f, flags)
        for k in base:
            if k != "policy_review":
                np.testing.assert_equal(base[k], current[k])
        original = flat_mask({**f, **base})
        assert not flat_mask({**f, **current}).any()
        if case == "prone_still":
            assert base["policy_review"].all() and not original.any()
        else:
            assert original.sum() > len(hip) / 2
            assert flags["low_review"][original].all()
        if case == "prone_sweep":
            hands = f["kinds"] == "palm"
            height = f["sites"][:, hands, 2]
            assert height.min() > 0.009 and height.max() < 0.020
            records = arms(f, flags)
            assert records["low_review"]["centers_n"] == 0
            assert records["frozen"]["centers_n"] > 0
            if fps == 120:
                assert records["frozen"]["centers_n"] == 582


@pytest.mark.parametrize(
    "case",
    ["squat", "squat_reach", "ballistic", "stairs", "alternating_lift", "ground_hands", "rear_seat"],
)
def test_posture_control_keeps_existing_policy_and_interaction(case):
    m = cr.control_motion(case, 60)
    f, hip = fk(m)
    flags, _ = cr.diagnose(f, hip)
    assert not flags["low_review"].any()
    for name in cr.PAIRS:
        base = classify(f, variant=name)
        extra = cr.review_variant(f, flags, name)
        assert np.array_equal(base["policy_review"], extra["policy_review"])
        np.testing.assert_equal(base["interaction_bits"], extra["interaction_bits"])


def test_review_masks_are_yaw_and_origin_invariant_and_source_ids_survive():
    from scipy.spatial.transform import Rotation

    tr = cr.gait(60, 0.0)
    f, hip = observed(tr)
    flags, events = cr.diagnose(f, hip)
    R = Rotation.from_euler("z", 73, degrees=True).as_matrix()
    offset = np.array([0.7, -8.0, 0.42])
    moved = replace(
        tr,
        sites=tr.sites @ R.T + offset,
        com=tr.com @ R.T + offset,
        velocity=tr.velocity @ R.T,
        acc=tr.acc @ R.T,
    )
    other, h = observed(moved)
    other["frame"] = other["frame"] + 700
    shifted, records = cr.diagnose(other, h)
    for k in flags:
        np.testing.assert_equal(flags[k], shifted[k])
    for a, b in zip(events, records, strict=True):
        assert b["start"] - a["start"] == b["end"] - a["end"] == 700
        assert b["impulses"][0]["start"] - a["impulses"][0]["start"] == 700


def test_independent_center_enumeration_for_opportunity_and_review_cost():
    m = cr.prone("prone_sweep", 60)
    for f, hip in (fk(m), observed(cr.gait(60, 0.0))):
        flags, _ = cr.diagnose(f, hip)
        records = arms(f, flags)
        base = classify(f, variant="fusion")
        old = flat_mask({**f, **base}) & (f["quality"] == 0)
        eligible = flat_mask({**f, **classify(f, variant="fusion-no-D")})
        restored = old | (base["conflict"] & eligible & flags["switch_probe"])
        w = Windows.from_seconds(f["dt"])

        def count(mask):
            result = set()
            for j in range(w.history + w.derivative, len(mask) - w.future - w.derivative):
                a = j - w.history - w.derivative
                b = j + w.future + w.derivative + 1
                if (
                    mask[a:b].all()
                    and not f["cut_edges"][a + 1 : b].any()
                    and np.ptp(f["plane"][a:b]) < 1e-9
                ):
                    result.add(j)
            return result

        initial = count(old)
        for name, expected in [
            ("if_switch_verified", restored),
            ("conservative", old & ~flags["additional_review"]),
        ]:
            new = count(expected)
            assert records[name]["centers_n"] == len(new)
            assert records[name]["added_center_s"] == pytest.approx(len(new - initial) * float(f["dt"]))
            assert records[name]["removed_center_s"] == pytest.approx(
                len(initial - new) * float(f["dt"])
            )


def test_replay_checks_frozen_nonblind_cache_and_preserves_source(tmp_path, fixture_path, monkeypatch):
    run = tmp_path / "inputs"
    out = tmp_path / "comparison"
    inventory("synthetic", fixture_path.parent, run)
    scan(fixture_path.parent, run, "pairedA1")
    root = run / "scans" / "pairedA1"
    manifest = digest(root / "checksums.json")
    base = cr.frozen

    def with_blind(run):
        # No associated file exists. Trying to open a sealed record must fail.
        return base(run) + [{"split": "test", "id": "never_query_this_take"}]

    monkeypatch.setattr(cr, "frozen", with_blind)
    report = cr.run_study(out, run=run, tag="pairedA1", rates=())
    assert verify_snapshot(root) and digest(root / "checksums.json") == manifest
    assert report["takes"] == 1 and report["approved_training_seconds"] == 0
    assert read(out / "summary.json") == report
    assert all(digest(out / k) == v for k, v in read(out / "checksums.json").items())
    values = list(rows(out / "by_take.jsonl"))
    assert len(values) == 1 and len(values[0]["arms"]) == 24
    totals = list(rows(out / "strata.jsonl"))
    assert sum(t["stratum"] == "all" for t in totals) == 24
    assert all(t["split"] == "development" for t in totals)
    encode(values)
    with pytest.raises(FileExistsError):
        cr.run_study(out, run=run, tag="pairedA1", rates=())
    with pytest.raises(ValueError, match="blind"):
        cr._cached(({"split": "test"}, None, None, None, None))
    # The altered cache is a private temporary synthetic fixture.
    cache = next((root / "cache").glob("*.b.npz"))
    cache.write_bytes(b"corrupt synthetic cache")
    with pytest.raises(ValueError, match="checksum"):
        cr.run_study(tmp_path / "other", run=run, tag="pairedA1", rates=())


def test_invalid_or_mismatched_evidence_is_rejected(tmp_path):
    f, hip = observed(cr.gait(30, 0.0))
    with pytest.raises(ValueError, match="timeline"):
        cr.diagnose(f, hip[1:])
    with pytest.raises(ValueError, match="friction"):
        cr.diagnose(f, hip, SceneConfig(friction=0.1))
    with pytest.raises(ValueError, match="run and tag"):
        cr.run_study(tmp_path / "out", run=tmp_path)
    with pytest.raises(ValueError, match="tag"):
        cr.run_study(tmp_path / "out", run=tmp_path, tag="../other")
    with pytest.raises(ValueError, match="gait"):
        cr.gait(30, 0.299)


@pytest.mark.parametrize("fps", [30, 59.941, 60, 120])
def test_local_prone_lacks_a_foot_plane_and_cannot_certify_contact(fps):
    for case in ("prone_still", "prone_sweep", "prone_clear"):
        f, hip = fk(cr.prone(case, fps))
        flags, _ = cr.diagnose(f, hip)
        base = classify(f, variant="fusion")
        assert f["low_pelvis"].all() and flags["plane_unresolved"].all()
        assert not flags["force_checked"].any()
        assert base["policy_review"].all()
        assert not flat_mask({**f, **base}).any()
        assert all(r["centers_n"] == 0 for r in cr.compare(f, flags))


@pytest.mark.parametrize("change", ["cut", "clock", "invalid", "span", "plane"])
def test_local_switch_checks_are_bounded_by_the_same_span(change):
    f, hip = observed(cr.gait(60, 0.0))
    k = 36
    baseline = cr.diagnose(f, hip)[0]["switch_probe"]
    assert baseline[k] and baseline.sum() == 11
    if change == "cut":
        f["cut_edges"][k] = True
    elif change == "clock":
        f["time"][k] += 0.001
    elif change == "invalid":
        f["valid"][k - 1] = False
    elif change == "span":
        f["span"][k:] += 1
    else:
        # Perturb one frame. A permanent plane-only shift would also move
        # the observed sole off the plane at every subsequent transfer.
        f["plane"][k] += 0.15
    flags, _ = cr.diagnose(f, hip)
    baseline[k] = False
    np.testing.assert_array_equal(flags["switch_probe"], baseline)
    assert not flags["impact_probe"][k]
