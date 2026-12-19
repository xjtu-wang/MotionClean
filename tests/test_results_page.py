"""The public comparison is derived solely from verified aggregate data."""

import json
import shutil

import pytest

from scripts import build_results as builder


def test_standalone_comparison_matches_the_published_tables():
    html = builder.page()
    assert builder.OUTPUT.read_text() == html
    assert "default-src 'none'" in html
    raw = html.split('<script id="payload" type="application/json">')[1].split("</script>")[0]
    assert all(s not in raw for s in ("<", ">", "&", "/data1/", ".bvh", ".mp4", "/home/"))
    data = json.loads(raw)
    assert data["counts"] == [38, 9804]
    assert data["centers"] == 1354409
    assert data["meta"]["packages"]["blind"]["cases"] == 24
    for keys, *rows in data["tables"].values():
        assert not set(keys) & {"source_file", "name", "take", "id", "case_id", "actor"}
        for r in rows:
            assert len(keys) == len(r)
            if "split" in keys:
                assert r[keys.index("split")] in {"development", "calibration"}
    keys, *rows = data["tables"]["faults"]
    combos = {(r[keys.index("split")], r[keys.index("method")], r[keys.index("fault")]) for r in rows}
    assert len(combos) == len(rows) == 2 * 47 * 37
    assert len(data["tables"]["scene"]) == 2 * 18 + 1
    assert len(data["tables"]["choices"]) == 3 * 10 * 5 + 1
    assert len(data["tables"]["thresholds"]) == 7 * 2 * 3 + 1
    assert len(data["tables"]["fixed_controls"]) == 94 * 4 + 1


@pytest.mark.parametrize("changed", ["cell", "cohort", "difference", "labels", "training", "authority"])
def test_stale_or_incompatible_inputs_refuse_rebuild(tmp_path, monkeypatch, changed):
    shutil.copytree(builder.EVIDENCE / "tables", tmp_path / "tables")
    replay = json.loads((builder.EVIDENCE / "source_replay.json").read_text())
    if changed == "cell":
        (tmp_path / "tables" / "faults.csv").write_text("bad")
    elif changed == "cohort":
        replay["source_freeze"] = "different"
    elif changed == "difference":
        replay["results"]["pairedA1"]["differences"] = {"flat_candidate": 1}
    elif changed == "labels":
        replay["labels_opened"] = True
    elif changed == "training":
        replay["approved_training_seconds"] = 1
    else:
        del replay["scans"]["pairedA1"]
    (tmp_path / "source_replay.json").write_text(json.dumps(replay))
    monkeypatch.setattr(builder, "EVIDENCE", tmp_path)
    with pytest.raises(ValueError, match="changed table|review evidence"):
        builder.page()
