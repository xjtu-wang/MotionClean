import hashlib
import json

import pytest

from scripts.check_archive import manifest, release


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_distinguishes_stale_metadata_from_modified_list(tmp_path):
    f = tmp_path / "summary.json"
    f.write_text('{"runs":1}')
    checks = tmp_path / "checksums.json"
    checks.write_text(json.dumps({"summary.json": sha(f)}))
    signature = sha(checks)
    assert manifest(tmp_path, signature) == {"summary.json": sha(f)}
    f.write_text('{"runs":2}')
    with pytest.raises(ValueError, match="summary.json"):
        manifest(tmp_path, signature)
    checks.write_text(json.dumps({"summary.json": sha(f)}))
    with pytest.raises(ValueError, match="checksums.json"):
        manifest(tmp_path, signature)


def test_read_only_media_check_reports_its_actual_scope(tmp_path):
    published = {}
    for key in ("blind", "development"):
        f = tmp_path / f"MotionClean-{key}.zip"
        f.write_bytes(b"registered")
        published[key] = dict(bytes=f.stat().st_size, sha256=sha(f))
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(dict(batches=published, partitions_disjoint=True)))
    release(tmp_path, published, True)
    f.write_bytes(b"altered123")
    release(tmp_path, published, False)
    with pytest.raises(ValueError, match="digest"):
        release(tmp_path, published, True)
    f.write_bytes(b"cut")
    with pytest.raises(ValueError, match="size"):
        release(tmp_path, published, False)
    receipt.write_text(json.dumps(dict(batches=published, partitions_disjoint=False)))
    with pytest.raises(ValueError, match="overlap"):
        release(tmp_path, published, False)
