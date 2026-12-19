"""Synthetic evidence for the diagnostic object dropout experiment."""

from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from motionclean import asset_gaps as ag
from motionclean import contact_review
from motionclean.asset_study import _centers
from motionclean.build_views import flat_mask
from motionclean.core import digest, read, rows
from motionclean.geometry import body_sites
from motionclean.inventory import inventory
from motionclean.pipeline import scan, verify_snapshot
from motionclean.scene_controls import control_motion, with_box
from motionclean.scene_scan import SceneConfig, classify, scene_scan
from motionclean.training import Windows


def add(m, at):
    centers = np.broadcast_to(at, (len(m.time), 3))
    return with_box(m, centers, (0.10, 0.10, 0.10))


def features(m, cuts=None):
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8), cut_edges=cuts)
    return {**f, **classify(f, SceneConfig(), "fusion")}


def observed(m, a, b, cuts=None):
    f = features(m, cuts)
    erased = ag.erase(m, a, b)
    return erased, ag.replay(erased, ag._fixed(f, len(m.props)), SceneConfig())


@pytest.mark.parametrize("case", ["carry", "table_hands", "remote", "push", "lag"])
def test_same_v_as_fresh_scan_and_only_object_subtrees_masked(case):
    m = control_motion(case, 60)
    a, b = 142, 172
    q, obs = observed(m, a, b, cuts=[3, 260])
    fresh = features(q, [3, 260])
    assert m.raw is not None and q.raw is None
    for arr in ("xyz", "local", "world"):
        x, z = getattr(q, arr), getattr(m, arr)
        np.testing.assert_array_equal(x[:, q.human], z[:, q.human])
        idx = q.subtree(q.props[0])
        assert np.isnan(x[a:b, idx]).all() and np.isfinite(z[a:b, idx]).all()
        np.testing.assert_array_equal(x[:a], z[:a])
        np.testing.assert_array_equal(x[b:], z[b:])
    assert not obs["interaction_observed"][a:b].any()
    assert not obs["interaction_bits"][a:b].any()
    assert obs["asset_review"][a:b].all()
    for field in (
        "prop_scores",
        "prop_gap",
        "prop_incomplete",
        "asset_review",
        "interaction_bits",
        "interaction_observed",
        "support",
        "conflict",
        "policy_review",
        "hoi_proposal",
    ):
        np.testing.assert_array_equal(obs[field], fresh[field])
    np.testing.assert_array_equal(_centers(obs), _centers(fresh))


def test_original_missing_interval_has_no_effect_on_bound_or_decisions():
    m = add(control_motion("static", 60), [8, 0, 1])
    a, b = 85, 205
    alternate = m.select(slice(None))
    alternate.xyz[a:b, m.subtree(m.props[0]), 0] -= np.linspace(0, 10, b - a)[:, None]
    traces = []
    for example in (m, alternate):
        f = features(example)
        # No stale object-dependent seat, alternative force or nearest point.
        fixed = ag._fixed(f, len(m.props))
        assert not {"seat", "nearest_prop", "alternative", "prop_valid", "semantics"} & fixed.keys()
        masked = ag.erase(example, a, b)
        obs = ag.replay(masked, fixed, SceneConfig())
        masks, checks = ag.alternatives(masked, obs, a, b)
        traces.append((masks, checks))
        assert checks["sphere_6"]["clear_n"] == b - a
        assert not masks["sphere_6"][a:b].any()
        assert masks["default"][a:b].all()
        assert not obs["interaction_observed"][a:b].any()
        with pytest.raises(ValueError, match="masked"):
            ag.clearance(example, obs, a, b, 3)
    assert traces[0][1] == traces[1][1]
    for arm in ag.ARMS:
        np.testing.assert_array_equal(traces[0][0][arm], traces[1][0][arm])


@pytest.mark.parametrize("kind", ["contact", "body", "seat", "second_object"])
def test_all_witnesses_and_objects_can_veto_clearance(kind):
    m = add(control_motion("static", 60), [8, 0, 1])
    a = 90
    if kind == "second_object":
        m = add(m, m.xyz[:, m.root])
    q, obs = observed(m, a, a + 1)
    if kind == "contact":
        obs["sites"][a, 0] = [8, 0, 1]
    if kind == "body":
        q.xyz[a, q.human[-1]] = [8, 0, 1]
    if kind == "seat":
        # The hip alone would pass, the lower proxy fails.
        q.xyz[a, q.root] = [8, 0, 1.39]
    for idx in q.props:
        assert np.isnan(q.xyz[a, q.subtree(idx)]).all()
    mask, info = ag.clearance(q, obs, a, a + 1, 3)
    assert not mask.any() and info["status"] == "insufficient_clearance"


@pytest.mark.parametrize(
    "reason",
    [
        "discontinuity",
        "missing_endpoint",
        "missing_flank",
        "invalid_orientation",
        "infeasible_speed",
        "shape_mismatch",
        "missing_body_witness",
        "unverified_box",
    ],
)
def test_failed_assumptions_abstain_even_at_remote_locations(reason):
    a, b = (0, 1) if reason == "missing_flank" else (90, 91)
    q, obs = observed(add(control_motion("static", 60), [8, 0, 1]), a, b)
    root = q.props[0]
    idx = q.subtree(root)
    if reason == "discontinuity":
        obs["cut_edges"][b] = True
    elif reason == "missing_endpoint":
        q.xyz[b, idx[-1]] = np.nan
    elif reason == "invalid_orientation":
        q.world[b, root, 0, 0] = -1
    elif reason == "infeasible_speed":
        q.xyz[b, idx, 0] += 0.15
    elif reason == "shape_mismatch":
        q.xyz[b, idx[1:], 1] *= 1.3
    elif reason == "missing_body_witness":
        obs["sites"][a, 0] = np.nan
    elif reason == "unverified_box":
        q.xyz[b, idx[-1]] = q.xyz[b, idx[-2]]
    clear, info = ag.clearance(q, obs, a, b, 3)
    assert not clear.any() and info["status"] == reason and not info["feasible"]
    masks, _ = ag.alternatives(q, obs, a, b)
    assert masks["sphere_3"][a:b].all()
    if reason == "infeasible_speed":
        assert info["required_m_s"] == pytest.approx(4.5)
        assert ag.clearance(q, obs, a, b, 6)[0].all()


def test_two_endpoints_elapsed_clock_and_partial_interval():
    m = add(control_motion("static", 60), [2, 0, 1])
    a, b = 90, 180
    q, obs = observed(m, a, b)
    root = q.props[0]
    idx = q.subtree(root)
    q.xyz[b, idx, 0] += 0.25
    q.time[a:b] += 0.003
    R = Rotation.from_euler("z", 73, degrees=True).as_matrix()
    q.world[b, root] = R
    right = q.xyz[b, root]
    q.xyz[b, idx[1:]] = right + (q.xyz[b, idx[1:]] - right) @ R.T
    masks = []
    for speed in ag.SPEEDS:
        mask, info = ag.clearance(q, obs, a, b, speed)
        ref = []
        for i in range(a, b):
            witnesses = [*q.xyz[i, q.human], *obs["sites"][i], q.xyz[i, q.root] - [0, 0, 0.105]]
            points = [
                max(
                    np.linalg.norm(x - q.xyz[j, root]) - speed * abs(q.time[i] - q.time[j])
                    for j in (a - 1, b)
                )
                for x in witnesses
            ]
            ref.append(min(points) > ag.CLEARANCE + np.sqrt(0.03) + ag.SHAPE_ATOL)
        np.testing.assert_array_equal(mask, ref)
        assert mask[0] and mask[-1] and info["status"] == "partial"
        masks.append(mask)
    assert (masks[0] & ~masks[1]).any() and not (masks[1] & ~masks[0]).any()


def test_preserve_competing_reviews_without_using_gap_as_a_negative():
    a, b = 50, 80
    q, obs = observed(add(control_motion("static", 60), [8, 0, 1]), a, b)
    for i, key in enumerate(
        ("prop_remote", "paired_reach", "prop_deep", "prop_timing", "prop_incomplete")
    ):
        obs[key][a + i] = True
    original = obs["asset_review"].copy()
    masks, _ = ag.alternatives(q, obs, a, b)
    np.testing.assert_array_equal(original, obs["asset_review"])
    for k in ag.ARMS[1:]:
        np.testing.assert_array_equal(np.flatnonzero(masks[k]), np.arange(a, a + 5))
    obs["asset_review"][10] = True
    with pytest.raises(ValueError, match="unaccounted"):
        ag.alternatives(q, obs, a, b)


def split_motion():
    m = control_motion("static", 60)
    x, _, k, _ = body_sites(m)
    center = np.tile([5.0, 0.0, 1.0], (len(m.time), 1))
    mid = (m.time >= 2.0) & (m.time < 4.0)
    center[mid] = x[mid, np.flatnonzero(k == "palm")[0]] + [0.1, 0, 0]
    return add(m, center)


def test_every_window_count_against_direct_enumeration():
    m = split_motion()
    f = features(m)
    w = Windows.from_seconds(m.dt)
    left, right = w.history + w.derivative, w.future + w.derivative

    def centers(data):
        ok = flat_mask(data)
        return {i for i in range(left, len(ok) - right) if ok[i - left : i + right + 1].all()}

    original = centers(f)
    assert original == set(range(27, 82)) | set(range(263, 318))
    core = f["interaction_bits"] != 0
    report = ag.diagnose(m, f)
    assert len(report["cases"]) == 30
    for case in report["cases"]:
        if case["status"] != "evaluated":
            assert case["status"] == "outside_take"
            continue
        a, b = case["gap"]
        masked = ag.erase(m, a, b)
        obs = ag.replay(masked, ag._fixed(f, 1), SceneConfig())
        masks, _ = ag.alternatives(masked, obs, a, b)
        for arm, mask in masks.items():
            now = centers({**obs, "asset_review": mask})
            new_risk = sum(core[i - left : i + right + 1].any() for i in now - original)
            scores = case["arms"][arm]
            assert scores["lost_original_n"] == len(original - now)
            assert scores["new_core_n"] == new_risk
            assert scores["kept_n"] == len(now)
        if (a, b) == (105, 135):
            assert case["arms"]["no_gap"]["new_core_n"] == 15
            assert case["arms"]["default"]["lost_original_n"] == 15


def test_generated_speed_is_not_an_endpoint_observation():
    cases = list(ag.controls())
    assert len(cases) == 6
    for i, peak in enumerate((2.5, 4.5, 8.25)):
        fixed, moving = cases[2 * i : 2 * i + 2]
        assert moving["generated_peak_m_s"] == pytest.approx(peak)
        assert fixed["checks"] == moving["checks"]
        assert moving["erased_core_n"] > 0 and fixed["erased_core_n"] == 0
        assert moving["arms"]["default"]["new_core_n"] == 0
        for key in ag.ARMS:
            assert fixed["arms"][key]["kept_n"] == moving["arms"][key]["kept_n"]
        for speed in ag.SPEEDS:
            key = f"sphere_{speed}"
            assert moving["checks"][key]["required_m_s"] == 0
            risk = moving["arms"][key]["new_core_n"]
            assert risk == (78 if peak > speed else 0)


def test_deduplicate_anchors_and_parent_averaging():
    m = split_motion()
    f = features(m)
    only = np.arange(len(m.time)) == 100
    cuts = list(ag._placement(f, only, ~np.ones_like(only)))
    assert sum(row.get("status") == "duplicate" for row, _ in cuts) == 12
    result = ag.diagnose(m, f)
    record = dict(
        result,
        source="synthetic",
        rate=60,
        dt=m.dt,
        parent_take="one",
        split="development",
        family="control",
        difficulty="unknown",
    )
    group = next(
        x
        for x in ag.aggregate([record])
        if x["stratum"] == "all"
        and x["anchor"] == "interaction"
        and x["length"] == 30
        and x["arm"] == "no_gap"
    )
    assert group["placements"] == {"evaluated": 5} and group["evaluated_takes"] == 1
    assert group["totals_s"]["original_s"] == pytest.approx(110 * m.dt)
    # On a 30-frame gap the first anchor hides [120,135) of the original
    # touch, while the last hides [224,240) including the anchored sample.
    assert group["totals_s"]["new_core_s"] == pytest.approx((15 + 16) * m.dt / 5)
    with pytest.raises(ValueError, match="parent"):
        list(ag.aggregate([record, record]))
    with pytest.raises(ValueError, match="unpaired"):
        ag.diagnose(m, {**f, "frame": f["frame"] + 1})
    unknown = control_motion("static", 60)
    assert ag.diagnose(unknown, features(unknown))["status"] == "no_objects"


def test_nonblind_snapshot_integrity_and_denominators(tmp_path, fixture_path, monkeypatch):
    # Preserve the known bad human frame. Attach one fixed far box in a private test copy.
    skeleton, motion = fixture_path.read_text().split("MOTION\n")
    skeleton = skeleton.replace(
        "ROOT Pelvis", "ROOT Z_UP_WORLD_ORIGIN { OFFSET 0 0 0 CHANNELS 0 JOINT Hips"
    )
    skeleton += "JOINT Box { OFFSET 10 0 1 CHANNELS 0\n"
    for i, (x, y, z) in enumerate(product((-0.1, 0.1), repeat=3)):
        skeleton += f"JOINT Corner{i}_tip {{ OFFSET {x} {y} {z} CHANNELS 0 }}\n"
    (tmp_path / "synthetic.bvh").write_text(skeleton + "} }\nMOTION\n" + motion)
    run, out = tmp_path / "fixed", tmp_path / "diagnosis"
    inventory("synthetic", tmp_path, run)
    scan(tmp_path, run, "pairedA1")
    path = run / "scans" / "pairedA1"
    base = contact_review.frozen
    monkeypatch.setattr(
        contact_review, "frozen", lambda r: base(r) + [dict(split="test", id="do_not_read")]
    )
    kwargs = dict(run=run, root=tmp_path, tag="pairedA1")
    report = ag.run_study(out, **kwargs)
    assert report["approved_training_seconds"] == 0 and report["eligible_takes"] == 1
    assert report["splits"]["development"]["placements"] == dict(
        evaluated=14, no_anchor=15, unavailable_span=1
    )
    assert verify_snapshot(path)
    assert all(digest(out / k) == v for k, v in read(out / "checksums.json").items())
    assert len(list(rows(out / "by_take.jsonl"))) == 1
    assert len(list(rows(out / "controls.jsonl"))) == 6
    with pytest.raises(FileExistsError):
        ag.run_study(out, **kwargs)
    with pytest.raises(ValueError, match="blind"):
        ag._job(({"split": "test"}, None, None, None, None))
    cache = next((path / "cache").glob("*.b.npz"))
    cache.write_bytes(b"changed copy")
    with pytest.raises(ValueError, match="checksum"):
        ag.run_study(tmp_path / "changed", **kwargs)
