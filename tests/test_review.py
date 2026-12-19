import numpy as np
import pytest

from motionclean.core import read
from motionclean.render import ReviewRenderer, probe, render_case, video_indices
from motionclean.sample_review import stratify, uniform_time


def test_detail_mapping_both_frame_rates(tmp_path, original):
    out = tmp_path / "CB00ABB"
    entry = render_case(original, dict(case_id=out.name, start=90, end=210, peak=145), out)
    assert entry["overview_frames"] == list(range(90, 210, 4))
    assert entry["detail_frames"] == list(range(90, 210))
    assert [k["frame"] for k in entry["keys"]] == list(range(143, 148))
    assert probe(out / "detail.mp4") == 120
    assert "source" not in read(out / "overview.json")
    assert np.array_equal(video_indices(np.arange(241) * 0.016683, True), np.arange(241))
    with pytest.raises(ValueError):
        video_indices([0, 0.1, 0.5])
    with pytest.raises(ValueError):
        ReviewRenderer(original, 0, 4, "leaks-class")
    with pytest.raises(FileExistsError):
        render_case(original, dict(case_id=out.name, start=90, end=210, peak=145), out)


def test_shortage_redistribution_and_time_weights():
    cells = [dict(case_id=f"C{k:06X}", sampling_group="controls") for k in range(10)]
    chosen, s = stratify(cells, {"risk": 3, "controls": 3}, 12)
    assert s["redistributed"] == 3 and len(chosen) == 6
    assert all(r["inclusion_probability"] == 0.6 for r in chosen)
    common = dict(
        source="hold", family="test", split="test", duration_s=1.0, frame_range=[0, 100], dt=0.01
    )
    draws = uniform_time(
        [
            dict(common, id="a", sha256="aa"),
            dict(common, id="b", sha256="bb", duration_s=3.0, frame_range=[0, 300]),
        ],
        1000,
        42,
    )
    assert all(d["draw_probability"] == 0.0025 for d in draws)
    assert 0.7 < sum(d["id"] == "b" for d in draws) / len(draws) < 0.8
