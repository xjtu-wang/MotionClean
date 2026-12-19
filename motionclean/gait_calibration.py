"""Leave-one-recording-out sensitivity of the local COM estimate.

No held-out motion, decision, or edit is used in the fit. Every recording
uses a single symmetric set of coefficients across all its steps. Contact
and the independent one-/multi-stride hypotheses remain unchanged.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from .core import ranges
from .dynamics import G, human_segments
from .gait_dynamics import norm, required
from .gait_sequence import point_flags
from .segment_model import landmarks

REGIONS = ("torso", "head", "thigh", "shank", "foot", "upper_arm", "forearm", "hand")


@dataclass
class Calibration:
    take: str
    actor: str
    basis: np.ndarray
    mass: np.ndarray
    indices: np.ndarray
    columns: np.ndarray
    target: np.ndarray


def features(m, t):
    """Linearize mass and first moment, retaining the torso as the balance."""
    idx, tip = landmarks(m)
    segments = m.xyz[:, tip] - m.xyz[:, idx]
    mid, weight = human_segments(m, slice(None))
    weight /= weight.sum()
    mapping = np.eye(8)[np.r_[0:8, 2:8]]
    offsets = (mid - mid[:, 0:1]) * weight[None, :, None]
    shift = np.einsum("nki,kj->nij", offsets, mapping)
    fraction = np.einsum("nki,kj->nij", segments * weight[None, :, None], mapping)
    # 7 relative symmetric mass changes, 8 changes of first moment with
    # respect to the original mass. No global translation degree of freedom.
    basis = np.concatenate((shift[:, :, 1:] * 0.25, fraction * 0.08), axis=2)
    live = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(t.com).all(1)
    high = live & ~t.contact & (t.low > 0.010) & np.isfinite(t.z).all(1)
    starts = [np.arange(i + 1, j - 1) for i, j in ranges(high, cut_edges=t.cuts) if j - i >= 3]
    where = np.concatenate(starts) if starts else np.array([], int)
    x = (basis[where + 1] - 2 * basis[where] + basis[where - 1]) / (G * m.dt**2)
    y = required(t.com[where[:, None] + np.arange(-1, 2)], m.dt)[:, 0]
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("nonfinite fit data")
    return Calibration(m.take, m.actor, basis, weight @ mapping, where, x, y)


def fit(train, held, *, ridge=0.25, centers=True):
    """Eight Huber reweighting steps, with the same regularizer in every fold."""
    if not train or any(row.take == held.take or row.actor == held.actor for row in train):
        raise ValueError("actor or recording overlap")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive")
    n = 15 if centers else 7
    a = np.concatenate([row.columns[:, :, :n] for row in train])
    b = np.concatenate([row.target for row in train])
    if len(b) < n:
        raise ValueError("insufficient interior flight samples")
    x = np.zeros(n)
    for _ in range(8):
        err = norm(b + a @ x)
        w = np.sqrt(np.minimum(1, 0.20 / np.maximum(err, 1.0e-9)))
        lhs = np.vstack(((a * w[:, None, None]).reshape(-1, n), np.eye(n) * ridge))
        rhs = np.r_[(-b * w[:, None]).ravel(), np.zeros(n)]
        ans = lsq_linear(lhs, rhs, bounds=(-1.0, 1.0))
        if not ans.success or not np.isfinite(ans.x).all():
            raise ArithmeticError("bounded mass fit failed")
        x = ans.x
    return np.pad(x, (0, 15 - n))


def parameters(row, coeff):
    if np.shape(coeff) != (15,) or not np.isfinite(coeff).all() or np.max(np.abs(coeff)) > 1 + 1e-10:
        raise ValueError("coefficients outside the assumed interval")
    mass = row.mass.copy()
    mass[1:] *= 1 + 0.25 * coeff[:7]
    mass[0] = 1.0 - mass[1:].sum()
    fractions = 0.5 + 0.08 * coeff[7:] * row.mass / mass
    if np.min(mass) <= 0 or np.min(fractions) <= 0 or np.max(fractions) >= 1:
        raise ValueError("bad mass")
    return mass, fractions


def correction(row, coeff):
    parameters(row, coeff)
    return row.basis @ coeff


def observed_changes(t, w, delta):
    """Change only COM-local tests, leaving the original capture immutable."""
    alternate = copy(t)
    if delta.shape != t.com.shape or not np.isfinite(delta[np.isfinite(t.com).all(1)]).all():
        raise ValueError("changed source length")
    alternate.com = t.com + delta
    flags = point_flags(alternate)
    keep = dict(w)
    keep.update({k: v for k, v in flags.items() if k in w})
    return alternate, keep
