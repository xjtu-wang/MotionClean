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
