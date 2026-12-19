import hashlib
from zipfile import ZipFile

import numpy as np
import pytest

from motionclean.lafan import decode, load, members

TAKE = "walk3_subject1"
SAMPLE = b"""HIERARCHY
ROOT Hips
{
 OFFSET 120 90 -30
 CHANNELS 6 Xposition Yposition Zposition Xrotation Yrotation Zrotation
 JOINT Spine2 { OFFSET 0 25 0 CHANNELS 3 Xrotation Yrotation Zrotation }
 JOINT LeftToe { OFFSET 10 -90 0 CHANNELS 3 Xrotation Yrotation Zrotation End Site { OFFSET 0 0 0 } }
 JOINT RightToe { OFFSET -10 -90 0 CHANNELS 3 Xrotation Yrotation Zrotation End Site { OFFSET 0 0 0 } }
}
MOTION
Frames: 2
Frame Time: 0.033333
120 90 -30 0 0 0 0 0 0 0 0 0 0 0 0
122 90 -30 0 0 0 0 0 0 0 0 0 0 0 0
"""


def test_lafan_reads_zip_without_extracting_or_doubling_origin(tmp_path):
    path = tmp_path / "test.zip"
    with ZipFile(path, "w") as z:
        z.writestr("data/" + TAKE + ".bvh", SAMPLE)
        z.writestr("readme", "unrelated")
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError, match="archive changed"):
        members(path)
    listing = members(path, pinned=False)
    m, d = load(path, listing[TAKE])
    assert d["family"] == "walk" and d["actor"] == "subject1" and d["split"] == "external_audit"
    assert m.take == TAKE == m.parent_take
    assert m.sha256 == hashlib.sha256(SAMPLE).hexdigest()
    assert m.frames.tolist() == [0, 1] and m.dt == 0.033333
    assert m.raw[0, :3].tolist() == d["original_offset"] == [120, 90, -30]
    np.testing.assert_allclose(m.xyz[:, 0], [[1.2, 0.3, 0.9], [1.22, 0.3, 0.9]])
    assert "Spine3" in m.names and "RightToeBase_tip" in m.names
    assert list(tmp_path.iterdir()) == [path]


def test_lafan_rejects_wrong_axes_root_aliases_or_duplicate_members(tmp_path):
    for s in [
        SAMPLE.replace(b"120 90 -30\n", b"0 0 0\n"),
        SAMPLE.replace(b"Yposition", b"Zposition"),
        SAMPLE.replace(b"RightToe", b"Other"),
    ]:
        with pytest.raises(ValueError):
            decode(TAKE, s)
    with pytest.raises(ValueError):
        decode("Other", SAMPLE)
    path = tmp_path / "test.zip"
    with ZipFile(path, "w") as z:
        z.writestr("a/" + TAKE + ".bvh", SAMPLE)
        z.writestr("b/" + TAKE + ".bvh", SAMPLE)
    with pytest.raises(ValueError, match="ambiguous"):
        members(path, pinned=False)
