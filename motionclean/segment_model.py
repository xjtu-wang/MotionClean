"""Estimated centroidal evidence for ablations, never a subject calibration.

The reference arm preserves the frozen 14 midpoint/mass force calculation.
Every angular arm estimates both orbital and spin contributions. All
dimensions are metres; inertias are normalized by mass downstream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .core import ranges
from .dynamics import centroidal, human_segments

# Trunk, head, then thigh, shank, foot, upper arm, forearm, hand for each side.
# Alternate mass distributions follow the de Leva table (see SOURCES).
# The COM perturbation uses averaged proximal fractions on mapped joints
# only. The foot/hand/head endpoints are not the paper's landmarks.
MASS_A = np.array([0.4257, 0.0668] + [0.1478, 0.0481, 0.0129, 0.0255, 0.0138, 0.0056] * 2)
MASS_B = np.array([0.4346, 0.0694] + [0.1416, 0.0433, 0.0137, 0.0271, 0.0162, 0.0061] * 2)
FRACTIONS = np.array([0.5, 0.5] + [0.38535, 0.43735, 0.5, 0.57630, 0.45665, 0.5] * 2)
RADII = np.array([0.148, 0.091] + [0.076, 0.053, 0.045, 0.047, 0.037, 0.033] * 2)
PRIOR_NAMES = (
    "reference",
    "mass_a",
    "mass_b",
    "centers",
    "extended",
    "combined",
    "spin_half",
    "spin_double",
    "long_filter",
)


@dataclass(frozen=True)
class Segments:
    starts: np.ndarray
    delta: np.ndarray
    extended: np.ndarray
    rotations: np.ndarray
    local_axes: np.ndarray
    masses: np.ndarray
    length: np.ndarray
    extended_length: np.ndarray


def landmarks(m):
    def find(*keys):
        return next((m.names.index(k) for k in keys if k in m.names), None)

    pairs = [(m.root, find("Neck")), (find("Neck"), find("Head_tip", "Head"))]
    for side in ("Left", "Right"):

        def limb(*parts):
            return find(*(side + p for p in parts))

        a, b, c = limb("UpLeg", "Hip"), limb("Leg", "Knee"), limb("Foot", "Ankle")
        d, e, f = limb("Arm", "Shoulder"), limb("ForeArm", "Elbow"), limb("Hand")
        pairs.extend(
            [(a, b), (b, c), (c, limb("ToeBase", "Ankle_tip")), (d, e), (e, f), (f, limb("Hand_tip"))]
        )
    if any(x is None or y is None for x, y in pairs):
        raise ValueError("incomplete articulated body")
    return np.array(pairs).T


def align_axes(rotation, direction):
    """Apply the smallest swing correcting the proximal frame for a composite segment.

    Long-axis spin uses the proximal joint as a twist reference. A bent
    trunk is approximated by one deforming segment with a fixed inertia.
    """
    local = np.einsum("tsji,tsj->tsi", rotation, direction)
    axis = np.median(local, axis=0)
    norms = np.linalg.norm(axis, axis=-1)
    if (norms < 1e-5).any():
        raise ValueError("ill-defined segment axis")
    axis /= norms[:, None]
    approx = np.einsum("tsij,sj->tsi", rotation, axis)
    dot = (approx * direction).sum(-1)
    if (dot < -0.9999).any():
        raise ValueError("antipodal segment reference")
    quat = np.concatenate((np.cross(approx, direction), (1 + dot)[..., None]), axis=2)
    correction = Rotation.from_quat(quat.reshape(-1, 4)).as_matrix().reshape(rotation.shape)
    return correction @ rotation, axis


def segment_geometry(m, sl):
    i, j = landmarks(m)
    a, b = m.xyz[sl][:, i], m.xyz[sl][:, j]
    r = m.world[sl][:, i]
    if not all(np.isfinite(k).all() for k in (a, b, r)):
        raise ValueError("missing pose in contiguous span")
    centers, mass = human_segments(m, sl)
    np.testing.assert_array_equal((a + b) * 0.5, centers)
    delta = b - a
    lengths = np.linalg.norm(delta, axis=2)
    ext = delta.copy()
    # The zero-length LAFAN hand tips are not measurements. Keep the
    # default COM at the wrist, use a virtual axis for inertia only. Alter
    # the distal point *and* its COM only in the extension sensitivity arm.
    for k in (7, 13):
        if np.max(lengths[:, k]) < 1e-6:
            axis = np.array(m.nodes[i[k]].offset)
            if np.linalg.norm(axis) < 1e-6:
                raise ValueError("missing neutral wrist axis")
            ext[:, k] = r[:, k] @ (axis / np.linalg.norm(axis) * 0.17)
    if np.median(lengths[:, 1]) < 0.16:
        ext[:, 1] *= 2.0
    for k in (4, 10):
        ext[:, k] *= 1.15
    ext_len = np.linalg.norm(ext, axis=2)
    if np.min(ext_len) < 1e-6:
        raise ValueError("zero segment with no axis convention")
    rot, axes = align_axes(r, ext / ext_len[:, :, None])
    return Segments(
        a, delta, ext, rot, axes, mass, np.median(lengths, axis=0), np.median(ext_len, axis=0)
    )


def prior_inputs(body, name):
    if name not in PRIOR_NAMES:
        raise ValueError(name)
    mass = {"mass_a": MASS_A, "mass_b": MASS_B, "combined": (MASS_A + MASS_B) / 2}.get(name, body.masses)
    fraction = FRACTIONS if name in ("centers", "combined") else np.full(14, 0.50)
    extended = name in ("extended", "combined")
    delta = body.extended if extended else body.delta
    length = body.extended_length if extended else body.length
    points = body.starts + fraction[None, :, None] * delta
    # Equivalent uniform cylinders about the estimated segment COM.
    # An unobserved hand has a compact spherical inertia in the reference
    # model; the alternative uses the extended cylinder.
    along = 0.5 * RADII**2
    across = 0.25 * RADII**2 + length**2 / 12
    missing = length < 1e-6
    across[missing] = along[missing] = 0.4 * 0.055**2
    u = body.local_axes
    tensors = (
        np.eye(3) * across[:, None, None]
        + (along - across)[:, None, None] * u[:, :, None] * u[:, None, :]
    )
    scale = {"spin_half": 0.5, "spin_double": 2.0}.get(name, 1.0)
    return points, mass, scale * mass[:, None, None] * tensors


def _quiet(m, sl, points, rots, d):
    vel = np.linalg.norm(np.gradient(points, m.time[sl], axis=0), axis=2).max(1)
    # The relative rotation trace gives the largest inter-frame spin.
    ang = np.arccos(np.clip(((rots[1:] * rots[:-1]).sum((2, 3)) - 1) * 0.5, -1.0, 1.0)).max(1) / m.dt
    speed = np.maximum(np.r_[ang[:1], ang], np.r_[ang, ang[-1:]])
    q = (
        (vel < 0.12)
        & (speed < 0.65)
        & (np.linalg.norm(d["velocity"], axis=1) < 0.04)
        & (np.linalg.norm(d["acc"], axis=1) < 0.25)
    )
    keep = np.zeros(len(q), bool)
    for i, j in ranges(q):
        if (j - i) * m.dt >= 0.20:
            keep[i:j] = True
    return keep


def estimate(m, f, priors=PRIOR_NAMES, smooth_s=0.075):
    """Fit inside intact spans. Unsupported derivatives stay missing, never imputed to zero."""
    n = len(m.frames)
    if "reference" not in priors or len(set(priors)) != len(priors):
        raise ValueError("require one reference")
    out = {}
    for name in priors:
        out[name] = dict(
            com=np.full((n, 3), np.nan),
            acc=np.full((n, 3), np.nan),
            ldot=np.full((n, 3), np.nan),
            eligible=np.zeros(n, bool),
            angular=np.zeros(n, bool),
        )
    ref = out["reference"]
    ref["quiet"] = np.zeros(n, bool)
    ref["spin_rate"] = np.full(n, np.nan)
    ref["orbit_rate"] = np.full(n, np.nan)
    for a, b in m.pieces(f["span"] >= 0, f["cut_edges"]):
        if b - a < 5:
            continue
        sl = slice(a, b)
        if not np.all(f["span"][sl] == f["span"][a]):
            raise ValueError("unexpected derivative span")
        dt = np.diff(m.time[sl])
        if np.max(np.abs(dt - m.dt)) > 1e-4 * m.dt:
            continue
        body = segment_geometry(m, sl)
        for name in priors:
            centers, mass, tensor = prior_inputs(body, name)
            scale = 0.20 if name == "long_filter" else smooth_s
            d = centroidal(m.time[sl], centers, body.rotations, mass, tensor, scale)
            row = out[name]
            u = d["window"] // 2
            row["eligible"][a + u : b - u] = True
            g = d["guard"]
            if b - a > 2 * g:
                row["angular"][a + g : b - g] = True
            for field in ("acc", "com", "ldot"):
                row[field][sl] = d[field]
            if name == "reference":
                ref["quiet"][sl] = _quiet(m, sl, centers, body.rotations, d)
                from scipy.signal import savgol_filter

                for part in ("spin", "orbit"):
                    derivative = savgol_filter(d[part], d["window"], 3, deriv=1, delta=m.dt, axis=0)
                    ref[part + "_rate"][sl] = np.linalg.norm(derivative, axis=1)
    for row in out.values():
        row["eligible"] &= np.isfinite(f["plane"]) & f["derivative_ok"]
        row["angular"] &= row["eligible"]
        row["ldot"][~row["angular"]] = np.nan
    ref["quiet"] &= ref["angular"]
    valid = ref["eligible"]
    if not np.array_equal(valid, np.isfinite(f["plane"]) & f["derivative_ok"]):
        raise ValueError("reference force denominator")
    for k in ("acc", "com"):
        np.testing.assert_allclose(ref[k][valid], f[k][valid], atol=5e-10, rtol=1e-9)
        # Exact replay of the frozen force calculation at the decision boundary.
        ref[k] = f[k].copy()
    return out
