import numpy as np
import pytest

from motionclean.build_views import build_views
from motionclean.core import read
from motionclean.inventory import inventory, load_arrays
from motionclean.pipeline import scan
from motionclean.replay_check import audit, audit_centers


def test_replay_both_from_source_and_complete_centers(tmp_path, fixture_path):
    root = fixture_path.parent
    run = tmp_path / "job"
    meta = inventory("synthetic", root, run)[0]
    scan(root, run, "pairedA1")
    scan(root, run, "fusion", mode="fusion", variant="fusion", previous="pairedA1")
    receipt = audit(run, root, run / "replay")
    assert receipt["status"] == "passed" and receipt["labels_opened"] is False
    assert receipt["results"]["pairedA1"]["centers"]["minimum"] == 240
    assert read(run / "replay/summary.json")["results"]["fusion"]["differences"] == {}
    with pytest.raises(FileExistsError):
        audit(run, root, run / "replay")
    p = run / "scans/pairedA1/cache"
    f = load_arrays(p / (meta["id"] + ".b.npz"))
    b = load_arrays(p / (meta["id"] + ".b_only.npz"))
    v = build_views(meta, f, b_only=b)
    with pytest.raises(ValueError, match="dependency replay"):
        audit_centers(f, [r for r in v if r["view"] != "quality_pool"], b)
    f["cut_edges"][180] = True
    b["cut_edges"] = np.zeros(len(b["frame"]), bool)
    v = build_views(meta, f, b_only=b)
    counts = audit_centers(f, v, b)
    assert counts["minimum"] == 240 and counts["quality_pool"] < 120
    with pytest.raises(ValueError, match="overlapping centers"):
        audit_centers(f, v + v, b)
