"""Shared integrity checks for standalone reports built without motion files."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence" / "validation"


def verified_tables(names, root=EVIDENCE):
    tables = root / "tables"
    files = json.loads((tables / "checksums.json").read_text())
    for filename, expected in files.items():
        if (
            Path(filename).name != filename
            or hashlib.sha256((tables / filename).read_bytes()).hexdigest() != expected
        ):
            raise ValueError("changed table: " + filename)
    if not {"provenance.json", *(k + ".csv" for k in names)} <= set(files):
        raise ValueError("unsigned input")
    return tables
