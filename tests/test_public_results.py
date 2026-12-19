import csv

import pytest

from motionclean.core import lines
from motionclean.public_results import _rounded, fields, subset, table, triplets


def test_publisher_projects_selected_fields_and_no_private_records(tmp_path):
    path = tmp_path / "stat.jsonl"
    lines(
        path,
        [
            dict(
                split="development",
                stratum="all",
                method="G+D",
                source_file="private.bvh",
                ref="https://private",
                value=[1.2, None, None],
                F=None,
            )
        ],
    )
    n = table(
        tmp_path,
        "check",
        (dict(**fields(r, "split method F"), **triplets(r, "value")) for r in subset(path)),
    )
    assert n == 1
    with (tmp_path / "check.csv").open() as f:
        assert list(csv.DictReader(f)) == [
            dict(split="development", method="G+D", F="", value="1.2", value_lo="", value_hi="")
        ]
    with pytest.raises(FileExistsError):
        table(tmp_path, "check", [dict(x=2)])


def test_no_blind_or_malformed_table(tmp_path):
    path = tmp_path / "invalid.jsonl"
    lines(path, [dict(split="test", stratum="family")])
    with pytest.raises(ValueError, match="held out"):
        list(subset(path))
    for cell in ("=formula", "+44", "/tmp/data", "key?token", "a\nb", "a@b", {}, float("nan")):
        with pytest.raises(ValueError):
            _rounded(cell)
    with pytest.raises(ValueError, match="empty"):
        table(tmp_path, "empty", [])
    with pytest.raises(ValueError, match="nonuniform"):
        table(tmp_path, "bad", [dict(a=0), dict(b=1)])
