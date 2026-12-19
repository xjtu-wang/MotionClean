"""BVH with intrinsic rotation order and explicit world, human and prop subtrees."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .core import digest, ranges


@dataclass(frozen=True)
class Node:
    name: str
    parent: int
    offset: tuple[float, ...]
    channels: tuple[str, ...]


@dataclass(frozen=True)
class Motion:
    source: str
    take: str
    actor: str
    parent_take: str
    sha256: str
    dt: float
    scale: float
    up: str
    nodes: tuple[Node, ...]
    frames: np.ndarray
    time: np.ndarray
    xyz: np.ndarray
    local: np.ndarray  # xyzw, never Euler differences
    world: np.ndarray  # orientation matrices for segment spin and prop geometry
    valid: np.ndarray
    clock: str = "nominal_frame_time"
    raw: np.ndarray | None = None

    def __post_init__(self):
        n, j = len(self.frames), len(self.nodes)
        if (
            n < 1
            or np.any(np.diff(self.frames) <= 0)
            or not np.issubdtype(self.frames.dtype, np.integer)
        ):
            raise ValueError("expected increasing original frame IDs")
        if (
            not np.isfinite(self.dt)
            or self.dt <= 0
            or self.time.shape != (n,)
            or not np.isfinite(self.time).all()
            or (np.diff(self.time) <= 0).any()
        ):
            raise ValueError("invalid source clock")
        if (
            self.xyz.shape != (n, j, 3)
            or self.local.shape != (n, j, 4)
            or self.world.shape != (n, j, 3, 3)
            or self.valid.shape != (n,)
        ):
            raise ValueError("motion array dimensions disagree")

    @property
    def names(self):
        return [n.name for n in self.nodes]

    @property
    def root(self):
        return self.names.index("Hips") if self.nodes[0].name == "Z_UP_WORLD_ORIGIN" else 0

    def subtree(self, root):
        keep = {root}
        for i, n in enumerate(self.nodes):
            if n.parent in keep:
                keep.add(i)
        return sorted(keep)

    @property
    def human(self):
        return self.subtree(self.root)

    @property
    def props(self):
        return (
            [i for i, n in enumerate(self.nodes) if n.parent == 0 and i != self.root]
            if self.root
            else []
        )

    @property
    def clock_valid(self):
        """Frame-to-frame clock continuity. A broken edge does not invalidate a pose."""
        diff = np.diff(self.time)
        return np.r_[True, (np.diff(self.frames) == 1) & (diff > 0) & (diff <= 1.5 * self.dt)]

    @property
    def human_valid(self):
        return self.valid

    @property
    def prop_valid(self):
        return {self.names[i]: np.isfinite(self.xyz[:, self.subtree(i)]).all((1, 2)) for i in self.props}

    def pieces(self, mask=None, cut_edges=None):
        return ranges(
            self.valid if mask is None else self.valid & mask, self.frames, self.time, self.dt, cut_edges
        )

    def select(self, index):
        values = {
            k: getattr(self, k)[index].copy()
            for k in ("frames", "time", "xyz", "local", "world", "valid")
        }
        if self.raw is not None:
            values["raw"] = self.raw[index].copy()
        return replace(self, **values)

    def metadata(self):
        return dict(
            source=self.source,
            actor=self.actor,
            take=self.take,
            parent_take=self.parent_take,
            sha256=self.sha256,
            dt=self.dt,
            nominal_fps=1 / self.dt,
            time_basis=self.clock,
            timestamps_measured=self.clock == "measured",
            unit_m=self.scale,
            source_up=self.up,
            world_transform=basis(self.up),
            human_root=self.names[self.root],
            frame_range=[int(self.frames[0]), int(self.frames[-1]) + 1],
            samples=len(self.frames),
            valid=int(self.valid.sum()),
            human_valid=int(self.human_valid.sum()),
            clock_gaps=self.frames[~self.clock_valid].tolist(),
            prop_valid={k: int(v.sum()) for k, v in self.prop_valid.items()},
            props=[self.names[i] for i in self.props],
            joints=self.names,
        )


def basis(up):
    if up == "Z":
        return np.eye(3)
    if up == "Y":
        return np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    raise ValueError("up axis must be Y or Z")


def skeleton(header):
    tokens = iter(re.findall(r"[{}]|[^{}\s]+", header))
    nodes = []

    def expect(word):
        if next(tokens, None) != word:
            raise ValueError(f"expected {word}")

    def node(parent, kind):
        if kind == "End":
            expect("Site")
            name = nodes[parent].name + "_tip"
            seq = sum(1 for n in nodes if n.parent == parent and not n.channels)
            if seq:
                name += str(seq + 1)
        else:
            name = next(tokens)
        expect("{")
        expect("OFFSET")
        offset = (float(next(tokens)), float(next(tokens)), float(next(tokens)))
        if not np.isfinite(offset).all():
            raise ValueError("non-finite offset")
        channels = ()
        if kind != "End":
            expect("CHANNELS")
            width = int(next(tokens))
            channels = tuple(next(tokens, "") for _ in range(width))
            if (
                width < 0
                or width > 6
                or len(set(channels)) != width
                or any(not re.fullmatch("[XYZ](position|rotation)", c) for c in channels)
            ):
                raise ValueError("invalid BVH channels")
        idx = len(nodes)
        nodes.append(Node(name, parent, offset, channels))
        while True:
            word = next(tokens)
            if word == "}":
                return
            if word not in ("End", "JOINT"):
                raise ValueError(f"unexpected token {word}")
            node(idx, word)

    try:
        expect("HIERARCHY")
        expect("ROOT")
        node(-1, "ROOT")
    except StopIteration as exc:
        raise ValueError("truncated skeleton") from exc
    if next(tokens, None) or len(set(n.name for n in nodes)) != len(nodes):
        raise ValueError("multiple roots or duplicate joint names")
    return tuple(nodes)


def read_header(text):
    head, body = re.split(r"(?m)^\s*MOTION\s*$", text, maxsplit=1)
    nodes = skeleton(head)
    match = re.match(r"\s*Frames:\s*(\d+)\s+Frame Time:\s*([\d.eE+-]+)[^\S\n]*\n", body)
    if not match:
        raise ValueError("missing frame count or period")
    n, dt = int(match[1]), float(match[2])
    if n < 1 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("invalid sampling metadata")
    return nodes, n, dt, body[match.end() :]


def parse_channels(body, n, width):
    # Strict row validation prevents shifting every subsequent sample by one column.
    if not width or len(body.rstrip().splitlines()) != n:
        raise ValueError("frame count mismatch, location of missing samples unknown")
    try:
        values = np.loadtxt(io.StringIO(body), comments=None, ndmin=2)
        if values.shape != (n, width):
            raise ValueError("incorrect row width")
    except ValueError:
        values = np.full((n, width), np.nan)
        for i, line in enumerate(body.rstrip().splitlines()):
            parts = line.split()
            if len(parts) == width:
                for j, token in enumerate(parts):
                    try:
                        values[i, j] = float(token)
                    except ValueError:
                        pass
    return values


def forward(nodes, values, scale, up):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid metric scale")
    if values.ndim != 2 or values.shape[1] != sum(len(x.channels) for x in nodes):
        raise ValueError("incorrect channel count")
    finite = np.isfinite(values)
    data = np.where(finite, values, 0)
    n, j = len(values), len(nodes)
    ok = np.ones((n, j), bool)
    root = (
        next((i for i, x in enumerate(nodes) if x.name == "Hips"), 0)
        if nodes[0].name == "Z_UP_WORLD_ORIGIN"
        else 0
    )
    human = {root}
    xyz = np.empty((n, j, 3))
    world = np.empty((n, j, 3, 3))
    local = np.empty((n, j, 4))
    k = 0
    for i, node in enumerate(nodes):
        p = node.parent
        if p in human:
            human.add(i)
        ok[:, i] = finite[:, k : k + len(node.channels)].all(1)
        if p >= 0:
            ok[:, i] &= ok[:, p]
        R0 = world[:, p] if p >= 0 else np.broadcast_to(basis(up), (n, 3, 3))
        vel = np.broadcast_to(np.array(node.offset), (n, 3)).copy()
        R = np.broadcast_to(np.eye(3), (n, 3, 3))
        # Compose in declared order, including translations on non-root joints.
        for c in node.channels:
            ax = "XYZ".index(c[0])
            if c.endswith("position"):
                vel += R[:, :, ax] * data[:, k, None]
            else:
                angle = np.deg2rad(data[:, k])
                M = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
                b, d = (ax + 1) % 3, (ax + 2) % 3
                M[:, b, b] = M[:, d, d] = np.cos(angle)
                M[:, d, b] = np.sin(angle)
                M[:, b, d] = -M[:, d, b]
                R = R @ M
            k += 1
        xyz[:, i] = (xyz[:, p] if p >= 0 else 0) + np.einsum("nij,nj->ni", R0, vel) * scale
        world[:, i] = R0 @ R
        local[:, i] = Rotation.from_matrix(R).as_quat()
        ok[:, i] &= np.isfinite(xyz[:, i]).all(1)
    valid = ok[:, sorted(human)].all(1)
    xyz[~ok] = np.nan
    local[~ok] = np.nan
    world[~ok] = np.nan
    return xyz, local, world, valid


def load_bvh(path, *, source="synthetic", actor="unknown", parent_take=None, scale=1.0, up="Z"):
    path = Path(path)
    with path.open("rb") as f:
        if not f.read(256).lstrip(b"\xef\xbb\xbf \t\n\r").startswith(b"HIERARCHY"):
            raise ValueError("invalid BVH payload (empty, HTML, or Git LFS pointer)")
    nodes, n, dt, body = read_header(path.read_text(encoding="utf-8-sig"))
    values = parse_channels(body, n, sum(len(node.channels) for node in nodes))
    xyz, local, world, valid = forward(nodes, values, scale, up)
    if source == "hold" and (
        nodes[0].name != "Z_UP_WORLD_ORIGIN" or "Hips" not in [x.name for x in nodes]
    ):
        raise ValueError("unexpected HOLD skeleton, check axes before scanning")
    frames = np.arange(n)
    parent = parent_take or re.sub(r"(?i)(_mirrored|_mirror|_noise\d*)+$", "", path.stem)
    return Motion(
        source,
        path.stem,
        actor,
        parent,
        digest(path),
        dt,
        scale,
        up,
        nodes,
        frames,
        frames * dt,
        xyz,
        local,
        world,
        valid,
        raw=values,
    )
