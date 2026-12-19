"""Three-dimensional lower and upper bounds for contact timing sensitivity.

Use paired impulses weighted by the triangular second-difference kernel.
The outer relaxation allows redistribution within each contact subinterval
and a shared mixture of the six anatomical COM trajectories. Its friction
polygon contains the circle. A lower bound is obtained from a checked dual.
For a sufficient witness use the original trajectory, an inscribed polygon
and a constant force per cell. Independently reconstruct the corrected COM.

All statements concern translation only, on a specified contact calendar.
No path or admissible pose is modified by these experiments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from .dynamics import G
from .gait_dynamics import required


@dataclass(frozen=True)
class Bounds:
    lower: float
    upper: float
    reference: float
    correction: float
    peak: float
    residual: float
    valid: bool


def cells(windows, refine, outer):
    """Positive weights of the affine kernel at the ends or center of a cell."""
    a, b = windows.T
    # Use a common grid on each sampling interval. A half-contact must not
    # get twice as much time resolution as a full contact. Otherwise even
    # a larger permitted calendar could appear to need a larger correction.
    grid = np.arange(refine + 1) / refine
    left = np.maximum(a[:, None], grid[:-1])
    right = np.minimum(b[:, None], grid[1:])
    idx, subdivision = np.nonzero(right > left)
    begin = left[idx, subdivision]
    width = right[idx, subdivision] - begin
    if outer:
        # For an arbitrary force history on [a,b], each endpoint
        # receives the integrals of its barycentric weight times f.
        # Each weight integrates to width/2, so the cap scales exactly.
        idx = np.repeat(idx, 2)
        times = np.column_stack((begin, begin + width)).ravel()
        width = np.repeat(width * 0.5, 2)
    else:
        times = begin + width * 0.5
    ids = np.arange(len(idx))
    coef = sp.coo_matrix(
        (np.r_[1 - times, times], (np.r_[idx, idx + 1], np.r_[ids, ids])), shape=(len(a) + 1, len(idx))
    ).tocsr()[1:-1]
    return coef, width


@lru_cache(maxsize=64)
def geometry(n, facets):
    # Unknowns for displacements are in g*dt² units.
    diff = sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    matrix = sp.kron(diff, sp.eye(3), format="csr")
    rad = 2 * np.pi * np.arange(facets) / facets
    xy = np.stack((np.cos(rad), np.sin(rad)), axis=1)
    return matrix, xy


def _program(q, periods, *, outer, mu, cap, facets, refine, active):
    n = q.shape[1] + 2
    force, width = cells(periods, refine, outer)
    nf = 3 * len(width)
    D, axes = geometry(n, facets)
    # Decision vector: cell impulses, displacement, mixture, L-infinity radius.
    # Finite bounds allow even tiny dual equality residuals to be charged.
    M = len(q) if outer else 1
    num = nf + 3 * n + M + 1
    equality = sp.bmat(
        [
            [
                sp.kron(force, sp.eye(3)),
                -D,
                sp.csr_matrix(-q[:M].reshape(M, -1).T),
                sp.csr_matrix((3 * n - 6, 1)),
            ],
            [None, None, sp.csr_matrix(np.ones((1, M))), None],
        ],
        format="csr",
    )
    if not active.all():
        equality = equality[np.r_[np.repeat(active, 3), True]]
    rhs = np.zeros(equality.shape[0])
    rhs[-1] = 1.0
    mu_poly = mu if outer else mu * math.cos(math.pi / facets)
    rays = sp.csr_matrix(np.column_stack((axes, -mu_poly * np.ones(facets))))
    poly = sp.kron(sp.eye(len(width)), rays, format="csr")
    friction = sp.hstack((poly, sp.csr_matrix((poly.shape[0], num - nf))))
    identity = sp.eye(n * 3, format="csr")
    correction = sp.hstack(
        (
            sp.csr_matrix((6 * n, nf)),
            sp.vstack((identity, -identity)),
            sp.csr_matrix((6 * n, M)),
            sp.csr_matrix(-np.ones((6 * n, 1))),
        )
    )
    inequality = sp.vstack((friction, correction), format="csr")
    # With f=0, endpoints retained, the inverse second difference has
    # row sum <=(n-1)^2/8, hence an optimum exists inside this box.
    L = max(1.0, n * n * 0.125 * float(np.max(abs(q))) + 1.0)
    hi = np.full(num, L)
    lo = np.full(num, -L)
    hi[:nf] = (cap * width[:, None] * np.array([mu, mu, 1.0])).ravel()
    lo[:nf] = (cap * width[:, None] * np.array([-mu, -mu, 0.0])).ravel()
    lo[-1 - M :] = 0
    hi[-1 - M : -1] = 1
    cost = np.zeros(num)
    cost[-1] = 1
    result = linprog(
        cost,
        A_ub=inequality,
        b_ub=np.zeros(inequality.shape[0]),
        A_eq=equality,
        b_eq=rhs,
        bounds=np.column_stack((lo, hi)),
        method="highs",
        options={"dual_feasibility_tolerance": 1e-8, "primal_feasibility_tolerance": 1e-8},
    )
    if not result.success:
        raise ArithmeticError(result.message)
    if outer:
        dual = np.minimum(result.ineqlin.marginals, 0.0)
        multiplier = result.eqlin.marginals
        gradient = cost - inequality.T @ dual - equality.T @ multiplier
        # Minimise residual linear costs over the entire finite box.
        # Rounding down includes a small absolute numerical allowance.
        lower = rhs @ multiplier + np.minimum(lo * gradient, hi * gradient).sum()
        if not np.isfinite(lower) or lower > result.fun + 2e-6:
            raise ArithmeticError("invalid dual")
        return max(0.0, lower - 1e-8)
    # Enforce the actual circular cone on the feasible constant-force witness.
    load = result.x[:nf].reshape(-1, 3).copy()
    load[:, 2] = np.clip(load[:, 2], 0.0, cap * width)
    tangent = np.linalg.norm(load[:, :2], axis=1)
    load[:, :2] *= np.minimum(1, mu * load[:, 2] / np.maximum(tangent, 1e-30))[:, None]
    correction = result.x[nf : nf + 3 * n].reshape(n, 3).copy()
    target = force @ load - q[0]
    # Restore the linear equalities exactly by two successive prefix sums.
    error = target - np.diff(correction, n=2, axis=0)
    error[~active] = 0
    delta = np.vstack((np.zeros((2, 3)), np.cumsum(np.cumsum(error, axis=0), axis=0)))
    correction += delta - np.linspace(np.zeros(3), delta[-1], n)
    # Remove an arbitrary constant on axes left slack by the max norm.
    correction -= 0.5 * (correction.min(axis=0) + correction.max(axis=0))
    residual = np.max(abs(np.diff(correction, n=2, axis=0) - target)[active])
    if residual > 1e-7 or not np.isfinite(correction).all():
        raise ArithmeticError("moment mismatch")
    maximum = np.max(load[:, 2] / width, initial=0.0)
    return (
        float(np.max(abs(correction))),
        float(np.max(np.linalg.norm(correction, axis=1))),
        float(maximum),
        float(residual),
    )


def solve(tracks, dt, windows, *, mu=0.6, cap=4.0, facets=8, refine=2, fixed_lower=False, active=None):
    """Positions shape (models,samples,3), one load interval per adjacent pair.

    active is a boolean vector over the n-2 second differences to check.
    All subproblems still share the same mass, displacement and force variables.
    Return the max per-axis error in meters. Comparisons are at fixed dt.
    The feasible witness is for model zero. Its max Euclidean correction
    is an additional diagnostic with a different unit-ball convention.
    """
    x = np.asarray(tracks, float)
    w = np.asarray(windows, float)
    if (
        x.ndim != 3
        or x.shape[2] != 3
        or x.shape[0] < 1
        or x.shape[1] < 3
        or not np.isfinite(x).all()
        or w.shape != (x.shape[1] - 1, 2)
        or not np.isfinite(w).all()
        or (w < 0).any()
        or (w > 1).any()
        or (w[:, 0] > w[:, 1]).any()
        or not 0 < dt < np.inf
        or not 0 <= mu < np.inf
        or not 0 < cap < np.inf
        or type(refine) is not int
        or type(facets) is not int
        or refine < 1
        or facets < 4
    ):
        raise ValueError("valid positions, force assumptions and adjacent windows required")
    q = required(x, dt)
    active = np.ones(x.shape[1] - 2, bool) if active is None else np.asarray(active)
    if active.dtype != np.dtype(bool) or active.shape != (x.shape[1] - 2,) or not active.any():
        raise ValueError("select at least one internal sample with a boolean array")
    opt = dict(mu=mu, cap=cap, facets=facets, refine=refine, active=active)
    scale = G * dt**2
    lower = _program(q, w, outer=True, **opt) * scale
    if fixed_lower:
        ref = _program(q[:1], w, outer=True, **opt) * scale
    else:
        ref = lower if len(q) == 1 else np.nan
    hi, net, peak, err = _program(q[:1], w, outer=False, **opt)
    if max(lower, ref) > hi * scale + 1e-8:
        raise ArithmeticError("inverted bounds")
    return Bounds(float(lower), float(hi * scale), float(ref), float(net * scale), peak, err, True)
