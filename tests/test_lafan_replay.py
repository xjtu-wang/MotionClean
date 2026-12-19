import numpy as np
import pytest

from motionclean import lafan_replay as replay
from motionclean.build_views import build_views
from motionclean.core import lines, write
from motionclean.lafan_scan import analyze
from motionclean.lafan_wrench import pack
from motionclean.scene_controls import control_motion
from motionclean.wrench_ablation import run_arms


def test_equal_counts_do_not_suffice_for_source_replay():
    expected = {"x": np.array([True, False])}
    with pytest.raises(AssertionError):
        replay.identical(expected, {"x": expected["x"][::-1]}, "paired")
    with pytest.raises(ValueError):
        replay.identical(expected, {}, "incomplete")
    replay.identical({"x": np.array([np.nan])}, {"x": np.array([np.nan])}, "missing")


def test_end_to_end_replay_checks_masks_witnesses_and_unchanged_index(tmp_path, monkeypatch):
    m = control_motion("static", 30)
    meta = dict(m.metadata(), family="fixture", difficulty="unknown", split="external_audit")
    monkeypatch.setattr(replay, "load", lambda source, member: (m, meta))
    record = dict(take=m.take, sha256=m.sha256, member="fixture", frames=len(m.frames), dt=m.dt)
    for name, cfg in replay.SCANS.items():
        base = tmp_path / name
        (base / "masks").mkdir(parents=True)
        data, q, f, control = analyze(m, cfg)
        if name == "global-r1":
            data.pop("no_posture_veto")
        np.savez(base / "masks/C1.npz", **data)
        if name != "global-r1":
            lines(base / "indexes/C1.jsonl", build_views(meta, f, b_only=control))
            write(
                base / "boundaries/C1.json",
                dict(
                    take=m.take,
                    sha256=m.sha256,
                    **{
                        k: q[k]
                        for k in ("invalid_frames", "cut_edges", "review_intervals", "quality_intervals")
                    },
                ),
            )
        if name == "local-r2":
            trial = run_arms(m, f, cfg)
            (tmp_path / "wrench-r1/masks").mkdir(parents=True)
            pack(tmp_path / "wrench-r1/masks/C1.npz", trial)
            lines(tmp_path / "wrench-r1/diagnostics/C1.jsonl", trial.diagnostics)
    job = (None, tmp_path, record)
    result = replay._replay(job)
    assert result["boundaries"] == 3 and result["paired_masks"] == 214
    path = tmp_path / "local-r2/indexes/C1.jsonl"
    path.write_text(path.read_text().replace('"candidate"', '"changed"'))
    with pytest.raises(ValueError, match="index replay changed"):
        replay._replay(job)
