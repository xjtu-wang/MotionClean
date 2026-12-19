"""Read the original LAFAN1 ZIP in place. No unpacking, resampling or pose repair."""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .core import digest
from .ingest import Motion, forward, parse_channels, read_header

ARCHIVE_SHA256 = "ea918082b500a5d158e9d3aa39039df04cd42e25f5c02fe8f7e88e8e9365a977"
TAKE = re.compile(r"([A-Za-z]+)\d+_(subject[1-5])")
ALIASES = {
    "Spine2": "Spine3",
    **{
        side + "Toe" + suffix: side + "ToeBase" + suffix
        for side in ("Left", "Right")
        for suffix in ("", "_tip")
    },
}


def identity(take):
    match = TAKE.fullmatch(take)
    if not match:
        raise ValueError("unexpected LAFAN1 name " + take)
    return match.groups()


def members(path, *, pinned=True):
    """The full comparison is bound to this byte-identical copy and all five actors."""
    if pinned and digest(path) != ARCHIVE_SHA256:
        raise ValueError("LAFAN1 archive changed")
    out = {}
    with ZipFile(path) as z:
        for item in z.infolist():
            p = Path(item.filename)
            if p.suffix.lower() != ".bvh":
                continue
            identity(p.stem)
            if p.stem in out:
                raise ValueError("ambiguous LAFAN1 member")
            out[p.stem] = item.filename
    if not out or (pinned and (len(out) != 77 or len({identity(p)[1] for p in out}) != 5)):
        raise ValueError("incomplete LAFAN1 archive")
    return dict(sorted(out.items()))


def decode(take, data):
    family, actor = identity(take)
    nodes, n, dt, body = read_header(data.decode("utf-8-sig"))
    raw = parse_channels(body, n, sum(len(x.channels) for x in nodes))
    r = nodes[0]
    if r.name != "Hips" or r.channels[:3] != ("Xposition", "Yposition", "Zposition"):
        raise ValueError("unrecognized LAFAN1 root")
    # OFFSET repeats the absolute initial XYZ channels in this export.
    # Refuse a different convention instead of possibly dropping a translation.
    if not np.allclose(r.offset, raw[0, :3], atol=1e-5, rtol=0):
        raise ValueError("root OFFSET does not duplicate frame zero")
    nodes = tuple(
        replace(
            node,
            name=ALIASES.get(node.name, node.name),
            offset=(0.0, 0.0, 0.0) if i == 0 else node.offset,
        )
        for i, node in enumerate(nodes)
    )
    names = {x.name for x in nodes}
    if len(names) != len(nodes) or not set(ALIASES.values()).issubset(names):
        raise ValueError("unexpected LAFAN1 landmarks")
    frames = np.arange(n)
    m = Motion(
        "lafan",
        take,
        actor,
        take,
        hashlib.sha256(data).hexdigest(),
        dt,
        0.01,
        "Y",
        nodes,
        frames,
        frames * dt,
        *forward(nodes, raw, 0.01, "Y"),
        raw=raw,
    )
    meta = dict(
        m.metadata(),
        family=family,
        split="external_audit",
        difficulty="unknown",
        duplicate_root_offset=True,
        original_offset=list(r.offset),
    )
    return m, meta


def load(path, member):
    with ZipFile(path) as z:
        return decode(Path(member).stem, z.read(member))
