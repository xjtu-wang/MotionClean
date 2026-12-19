import pytest

from motionclean.core import digest, read, rows
from motionclean.inventory import freeze, frozen, inventory
from motionclean.pipeline import scan, verify_snapshot
from motionclean.scene_scan import SceneConfig


def test_partition_never_leaks_by_role_mirror_or_actor():
    d = [
        dict(
            parent_take=f"take{i}",
            take=f"take{i}_{role}",
            source="hold",
            family="a",
            difficulty="b",
            actor=role,
        )
        for i in range(20)
        for role in ["human", "partner", "mirrored"]
    ]
    freeze(d, 19)
    for t in range(20):
        assert len({m["split"] for m in d if m["parent_take"] == f"take{t}"}) == 1
    assert {r["split"] for r in d} == {"development", "calibration", "test"}
    for r in d:
        r["source"] = "kuopio"
    freeze(d, 19)
    assert len({m["split"] for m in d if m["actor"] == "human"}) == 1


def test_new_snapshot_reuses_cached_geometry_without_raw_access(tmp_path, fixture_path):
    run = tmp_path / "job"
    inventory("synthetic", fixture_path.parent, run)
    assert frozen(run)[0]["status"] == "ready"
    scan(fixture_path.parent, run, "base")
    base = run / "scans/base"
    saved = digest(base / "views.jsonl")
    scan(tmp_path / "not_available", run, "changed", previous="base", config=SceneConfig(friction=0.1))
    assert digest(base / "views.jsonl") == saved and verify_snapshot(base)
    r = next(rows(run / "scans/changed/results.jsonl"))
    assert r["reused_geometry"] and r["status"] == "passed"
    assert read(run / "scans/changed/params.json")["parent"] == "base"
    with pytest.raises(FileExistsError):
        scan(fixture_path.parent, run, "base")
    (base / "views.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="snapshot"):
        verify_snapshot(base)


def test_scene_failure_never_changes_quality(tmp_path, fixture_path, monkeypatch):
    run = tmp_path / "job"
    inventory("synthetic", fixture_path.parent, run)

    def fail(*args):
        raise ValueError("test scene asset failure")

    monkeypatch.setattr("motionclean.pipeline.scene_scan", fail)
    r = scan(fixture_path.parent, run, "base")
    assert r["status"] == {"failed": 1}
    assert r["views"]["quality_pool"]["seconds"] == pytest.approx(359 / 120)
    assert r["quality_s"]["corrupt"] == pytest.approx(1 / 120)
    assert next(rows(run / "scans/base/scene_intervals.jsonl"))["flat_support"] == "unassessed"


def test_low_world_z_extent_is_not_an_invalid_person(still, tmp_path, fixture_path, monkeypatch):
    # Check the invariant in _profile by rotating the full skeleton into a low world-Z pose.
    from dataclasses import replace

    import numpy as np

    x = still.xyz @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
    assert np.ptp(x[:, :, 2], axis=1).max() < 0.40
    monkeypatch.setattr("motionclean.inventory.load_bvh", lambda *a, **kw: replace(still, xyz=x))
    (m,) = inventory("synthetic", fixture_path.parent, tmp_path / "low")
    assert m["status"] == "ready" and m["max_axis_extent_p95_m"] > 1
    assert m["height_p95_m"] < 0.4


@pytest.mark.parametrize("mode", ["rawclean", "raw_adaptive", "fusion"])
def test_separate_raw_modes_replay_b_without_changing_a(tmp_path, fixture_path, mode):
    from motionclean.inventory import load_arrays

    run = tmp_path / "r"
    inventory("synthetic", fixture_path.parent, run)
    meta = frozen(run)[0]
    for tag, arm, previous in (("first", "G", None), ("second", "fusion", "first")):
        r = scan(fixture_path.parent, run, tag, mode=mode, variant=arm, previous=previous)
        assert r["status"] == {"passed": 1}
        verify_snapshot(run / "scans" / tag)
    a = run / "scans" / "first"
    b = run / "scans" / "second"
    assert digest(a / "quality_events.jsonl") == digest(b / "quality_events.jsonl")
    assert digest(a / "quality_boundaries.jsonl") == digest(b / "quality_boundaries.jsonl")
    assert next(rows(b / "results.jsonl"))["reused_geometry"]
    aux = load_arrays(b / "cache" / (meta["id"] + ".raw.npz"))
    f = load_arrays(b / "cache" / (meta["id"] + ".b.npz"))
    assert len(aux["votes1"]) == len(f["v4_kinematic"]) == 360
    assert not f["interaction_observed"].any()


def test_cut_only_invalidates_geometry_and_b_only_is_independent(tmp_path, fixture_path):
    import numpy as np

    from motionclean.ingest import load_bvh
    from motionclean.inventory import load_arrays

    m = load_bvh(fixture_path)
    data = np.repeat(m.raw[:1], len(m.frames), axis=0)
    data[180:, 0] += 0.27
    root = tmp_path / "input"
    root.mkdir()
    path = root / "synthetic.bvh"
    header = fixture_path.read_text().split("Frame Time:")[0]
    import io

    table = io.StringIO()
    np.savetxt(table, data)
    path.write_text(header + "Frame Time: 0.008333333333333333\n" + table.getvalue())
    run = tmp_path / "run"
    inventory("synthetic", root, run)
    a = scan(root, run, "a", mode="A0", variant="G")
    b = scan(root, run, "b", mode="A1", previous="a", variant="G")
    assert a["views"]["b_only"] == b["views"]["b_only"]
    assert "sample_center_seconds" not in b["views"]["quality_pool"]
    assert b["views"]["quality_pool"]["seconds"] == pytest.approx(3.0)
    assert b["views"]["quality_pool"]["intervals"] == 2
    from motionclean.training import adapt, center_seconds

    clips = [v for v in rows(run / "scans/b/views.jsonl") if v["view"] == "quality_pool"]
    assert center_seconds(adapt(clips)) == pytest.approx(1.0)
    assert not next(rows(run / "scans/b/results.jsonl"))["reused_geometry"]
    mask = load_arrays(next((run / "scans/b/cache").glob("*.b.npz")))["cut_edges"]
    assert np.flatnonzero(mask).tolist() == [180]
