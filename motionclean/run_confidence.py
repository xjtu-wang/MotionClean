"""Translation uncertainty models for the short exchange study.

The assumed COM error is per Cartesian coordinate in metres. No source
comes with a measured noise level. All positive results are review cases.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .dynamics import G
from .run_flight import LIMIT
from .run_mechanics import DEFAULT, force_projection, shape_error

SIGMA = 0.0005
SIGMAS = (0.0, 0.00025, 0.0005, 0.001, 0.002)


@lru_cache(maxsize=512)
def precision(index, dt, sigma):
    """Precision for selected samples, retaining the correlation of overlapping differences."""
    if (
        not index
        or not np.isfinite([dt, sigma]).all()
        or dt <= 0
        or sigma < 0
        or min(index) < 0
        or len(set(index)) != len(index)
    ):
        raise ValueError("finite time grid and distinct difference stencils required")
    indices = np.array(index)
    distance = np.abs(indices[:, None] - indices[None, :])
    # [1,-2,1] autocorrelation. The factor 3 converts an assumed per-axis
    # variance to RMS vector length. At sigma=0 this is exactly the .14 gate.
    overlap = np.select([distance == 0, distance == 1, distance == 2], [6.0, -4.0, 1.0], default=0.0)
    covariance = LIMIT**2 * np.eye(len(index)) + 3 * (sigma / (G * dt**2)) ** 2 * overlap
    weight = np.linalg.inv(covariance)
    weight.flags.writeable = False
    return weight


def score(errors, dt, sigma, indices=None):
    """Mahalanobis RMS for one sequence or a batch of equal length. No evidence on an empty set."""
    e = np.asarray(errors, float)
    if e.ndim not in (2, 3) or e.shape[-1] != 3 or not np.isfinite(e).all() or e.shape[-2] < 1:
        raise ValueError("need finite force observations")
    index = tuple(range(e.shape[-2])) if indices is None else tuple(indices)
    if len(index) != e.shape[-2]:
        raise ValueError("index and samples disagree")
    w = precision(index, float(dt), float(sigma))
    return np.sqrt(np.maximum(0, np.sum(e * (w @ e), axis=(-2, -1)) / len(index)))


def takeoff(points, dt):
    """Supported fraction of the first unloaded three-point stencil, one foot.

    Inputs are the last plausible support sample and first two swing poses,
    ordered away from the anchor. A linear lift after the unresolved contact
    change gives 1 - first rise / second rise for the elapsed contact part.
    Integrate the triangular second-difference kernel over that part. This is
    a timing hypothesis, not an observation of normal force.
    """
    x = np.asarray(points, float)
    if x.shape != (3, 2, 3) or not np.isfinite(x).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("timing needs three consecutive foot poses")
    h = x[:, :, 2]
    d1, d2 = np.diff(h, axis=0)
    stride = np.linalg.norm(x[1, :, :2] - x[0, :, :2], axis=1)
    ok = (
        (h[0] >= DEFAULT.roll_lower)
        & (h[0] <= DEFAULT.roll_upper)
        & (h[1] <= DEFAULT.transition_height)
        & (d1 > 0)
        & (d2 > d1)
        & (d2 / dt >= 0.15)
        & (stride <= DEFAULT.transition_travel)
    )
    # A missing timing witness gives no load allowance.
    phase = np.where(ok, 1 - d1 / np.maximum(d2, 1e-15), 0.0)
    return float(np.max(phase))


def timing(feet, e, side, dt):
    a, b = e.a, e.b
    steps = np.asarray(side)
    if steps.shape != (b - a,) or not np.isin(steps, [-1, 0, 1]).all() or np.any(np.diff(steps) < 0):
        raise ValueError("invalid stance order")
    left = int((steps < 0).sum())
    right = len(steps) - int((steps > 0).sum())
    # Recheck the signed height of each proposed supporting point. Positive
    # clearance above both 5 mm and the same foot's anchor is ambiguous.
    contact = steps.copy()
    for indices, k, joint in [
        (range(left), a - 1, e.previous),
        (range(len(steps) - 1, right - 1, -1), b, e.following),
    ]:
        h0 = feet[k, joint, :, 2].min()
        for p in indices:
            h = feet[a + p, joint, :, 2].min()
            if h > max(0.005, h0 + 0.003):
                if k == a - 1:
                    contact[p:left] = 0
                else:
                    contact[right : p + 1] = 0
                break
    free = np.flatnonzero(contact == 0)
    cap = (contact != 0) * DEFAULT.load_cap
    start = stop = 0.0
    if len(free):
        i, j = int(free[0]), int(free[-1])
        start = takeoff(feet[a + i - 1 : a + i + 2, e.previous], dt)
        stop = takeoff(feet[a + j - 1 : a + j + 2, e.following][::-1], dt)
        # With one airborne sample, both triangular halves can contribute.
        cap[i] += DEFAULT.load_cap * start**2 / 2
        cap[j] += DEFAULT.load_cap * stop**2 / 2
    return cap, contact, start, stop


def shape_limits(n, sigma):
    # Two affine degrees of freedom per axis are fit on n+2 positions.
    squared = DEFAULT.shape_m**2 + 3 * n / (n + 2) * sigma**2
    return np.sqrt(squared), 2.5 * np.sqrt(squared)


def trajectory(com, dt, cap, sigma):
    """Seek a contact-constrained translational history. Never extrapolate a stance
    acceleration from one side of an edge into the other phase.
    """
    c = np.asarray(com, float)
    n = len(c) - 2
    if (
        n < 1
        or c.shape != (n + 2, 3)
        or not np.isfinite(c).all()
        or np.shape(cap) != (n,)
        or not np.isfinite([dt, sigma]).all()
        or dt <= 0
        or sigma < 0
    ):
        raise ValueError("invalid time step or trajectory")
    raw = np.diff(c, n=2, axis=0) / (G * dt**2) + [0, 0, 1]
    f = force_projection(raw, cap, DEFAULT.mu)
    err = raw - f
    full = score(err, dt, sigma)
    free = np.flatnonzero(np.asarray(cap) == 0)
    # Keep the direct score and the score on strictly unloaded samples separate.
    # A missing free-flight interval does not certify a ballistic arc.
    unloaded = score(err[free], dt, sigma, free) if len(free) else None
    rms, peak = shape_error(c, f, dt)
    mean = np.linalg.norm(err.mean(0))
    # Reject a coherent horizontal or vertical bias even if the position error
    # is small over a short interval. Independent of the direction of gravity.
    net = np.linalg.norm(err[free].mean(0)) if len(free) else 0.0
    rms_limit, peak_limit = shape_limits(n, sigma)
    # A local three-sample check prevents long phases diluting opposite pulses.
    span = min(3, n)
    local = score(np.lib.stride_tricks.sliding_window_view(err, span, axis=0).swapaxes(1, 2), dt, sigma)
    ok = bool(
        full <= 1
        and (unloaded is None or unloaded <= 1)
        and local.max() <= 1.5
        and rms <= rms_limit
        and peak <= peak_limit
        and max(mean, net) <= LIMIT
    )
    return dict(
        passed=ok,
        score=float(full),
        unloaded=unloaded,
        free=len(free),
        local=float(local.max()),
        rms=rms,
        peak=peak,
        mean=float(mean),
        net=float(net),
        load_peak=float(np.linalg.norm(err, axis=-1).max()),
    )
