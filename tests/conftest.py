from pathlib import Path

import pytest

from motionclean.ingest import load_bvh


@pytest.fixture(scope="session")
def fixture_path():
    return Path(__file__).parents[1] / "Motion-Curation-v3/synthetic.bvh"


@pytest.fixture()
def original(fixture_path):
    return load_bvh(fixture_path)


@pytest.fixture()
def clean(original):
    # Undo only the known artificial pulse in a private, synthetic test copy.
    from dataclasses import replace

    m = original.select(slice(None))
    m.xyz[145, :, 1] -= 0.27
    return replace(m, raw=None)


@pytest.fixture()
def still(clean):
    for a in (clean.xyz, clean.world, clean.local):
        a[:] = a[0]
    return clean
