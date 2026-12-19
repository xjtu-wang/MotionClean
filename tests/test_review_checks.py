import numpy as np
import pytest

from motionclean.core import encode
from motionclean.review_checks import probe
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import scene_scan


@pytest.mark.parametrize("kind", ["push", "rear_seat", "squat", "alternating_lift"])
def test_observations_only_use_the_containing_span(kind):
    m = control_motion(kind, 60)
    n = len(m.frames)
    j = n // 2
    cuts = np.zeros(n, bool)
    cuts[j] = True
    f, _ = scene_scan(m, np.zeros(n, np.int8), cut_edges=cuts)
    c = dict(case_id="example", start=0, end=n, peak=j, sha256=m.sha256)
    r = probe(m, f, c)
    assert r["checked"] == [j, j + 37]
    assert (len(r["props"]) > 0) == (kind == "push")
    assert len(r["root_step_m"]) == 2
    encode(r)
    m.xyz[j - 1, :, 0] += 120
    assert probe(m, f, c) == r
    with pytest.raises(ValueError, match="foreign source"):
        probe(m, f, dict(c, sha256="other"))


def test_link_observations_and_verify_receipt(tmp_path):
    from motionclean.core import digest, lines, write
    from motionclean.reconsider import describe, verified_checks

    m = control_motion("push", 60)
    f, _ = scene_scan(m, np.zeros(len(m.frames), np.int8))
    row = probe(m, f, dict(case_id="c1", peak=120, start=15, end=250, sha256=m.sha256))
    assert "物体系相对速率" in describe(row)["刚体复算"]
    lines(tmp_path / "checks.jsonl", [row])
    lines(tmp_path / "agent_review.jsonl", [dict(case_id="c1")])
    write(
        tmp_path / "protocol.json",
        dict(
            first_pass=digest(tmp_path / "agent_review.jsonl"),
            checks_sha256=digest(tmp_path / "checks.jsonl"),
            truth=False,
            checked=1,
        ),
    )
    assert verified_checks(tmp_path, tmp_path)[0]["c1"] == row
    with (tmp_path / "checks.jsonl").open("a") as out:
        out.write("\n")
    with pytest.raises(ValueError, match="different first pass"):
        verified_checks(tmp_path, tmp_path)
