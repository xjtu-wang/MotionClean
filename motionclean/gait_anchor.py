"""Review short, low, inclined flight under uncertain rigid foot geometry.

All variants only flag additional material for review. The capsule around
a nominal heel-to-toe segment is an explicit *assumption*. A separate
static check instead bounds the centre of pressure from neighbouring
poses with no interpenetration. Neither establishes actual shoe geometry,
contact times or measured external forces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import ranges
from .gait_resolution import Closures, combined
from .gait_rigid import diagnose
from .gait_transition import without_anchors
from .kinematics import com_prior, norm

ARMS = (
    "original",
    "settled",
    "tube40",
    "tube60",
    "one_sided",
    "inclined",
    "quiet",
    "balance",
    "balance40",
    "stationary",
    "bracketed_low",
)
MM = 0.003
TOL = 1.0e-9


def alignment(t):
    plane = t.f["plane"]
    ok = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(plane) & (t.side != 4)
    cuts = t.cuts | np.r_[True, abs(np.diff(plane)) > TOL]
    return ok, cuts


def brackets(t, up, *, radii=(0.04, 0.06), seconds=1.0, at_edges=False):
    """Maximise the lower bound on each flank separately, requiring both.

    For a material point in the radius-r tube, write its foot coordinates
    as v=alpha*toe+(1-alpha)*heel+e, norm(e)<=r. A rigid rotation changes
    height by at least min(dz_toe,dz_heel)-r*norm(up_now-up_then).
    Charge even the lower of the two nominal anchor heights when negative.
    """
    n = len(t.keep)
    if (
        not 0 < seconds < np.inf
        or not all(0 <= r < np.inf for r in radii)
        or up.shape != (n, 2, 3)
        or t.z.shape != (n, 4)
        or t.speed.shape != (n, 4)
    ):
        raise ValueError("expected aligned foot measurements and finite radii")
    ok, cuts = alignment(t)
    frames = int(np.floor(seconds / t.f["dt"] + TOL))
    bounds = {r: np.full((2, n, 2), np.nan) for r in radii}
    for j in (0, 1):
        z = t.z[:, [j, j + 2]]
        v = t.speed[:, [j, j + 2]]
        valid = ok & np.isfinite(z).all(1) & np.isfinite(v).all(1) & (abs(norm(up[:, j]) - 1) < 1.0e-6)
        witness = ((t.side & (1 << j)) != 0) & (abs(z) <= MM + TOL).all(1) & (v <= 0.12).all(1)
        for a, b in ranges(valid, cut_edges=cuts):
            idx = np.flatnonzero(witness[a:b]) + a
            span = min(frames, b - a - 1)
            if not len(idx) or span <= 0:
                continue
            dst = idx[:, None] + np.arange(-span, span + 1)
            rows, cols = np.nonzero((dst >= a) & (dst < b) & (dst != idx[:, None]))
            i, k = dst[rows, cols], idx[rows]
            side = (i > k).astype(int)
            dz = (z[i] - z[k]).min(axis=1) + np.minimum(z[k].min(1), 0.0)
            length = norm(up[i, j] - up[k, j])
            for r, out in bounds.items():
                np.fmax.at(out, (side, i, j), dz - r * length)
    both = {r: x.min(0).min(1) for r, x in bounds.items()}
    either = {r: np.fmax.reduce(x, axis=0).min(1) for r, x in bounds.items()}
    if at_edges:
        # One witness on each foot may suffice when the recording itself
        # ends before a second one is available. Never look over a break.
        open_bounds = {}
        for r, x in bounds.items():
            raw = x.copy()
            for j in (0, 1):
                focal = (
                    ok
                    & np.isfinite(t.z[:, [j, j + 2]]).all(1)
                    & np.isfinite(t.speed[:, [j, j + 2]]).all(1)
                    & (abs(norm(up[:, j]) - 1) < 1.0e-6)
                )
                for a, b in ranges(focal, cut_edges=cuts):
                    if a == 0:
                        y = raw[:, a : min(frames, b), j]
                        y[1] = np.where(np.isnan(y[1]), y[0], y[1])
                    if b == n:
                        y = raw[:, max(a, n - frames) : b, j]
                        y[0] = np.where(np.isnan(y[0]), y[1], y[0])
            open_bounds[r] = raw.min(0).min(1)
        return open_bounds, either
    return both, either


@dataclass(frozen=True)
class Pose:
    """Orientations and offsets relative to the reference COM, independent of root translations."""

    ankle: np.ndarray
    world: np.ndarray
    moving: np.ndarray


def pose(m):
    foot = np.array(
        [
            m.names.index(side + ("Foot" if side + "Foot" in m.names else "Ankle"))
            for side in ("Left", "Right")
        ]
    )
    center = com_prior(m)
    # All interventions reusing a pose are rigid translations of the root.
    # This experiment covers only bodies with no independent props.
    rel = m.xyz - center[:, None]
    return Pose(rel[:, foot], m.world[:, foot], norm(np.diff(rel, axis=0)).max(axis=1) / m.dt)


def pressure_limit(j, k, anchors, rot, centers, *, radius=0.4, margin=0.02):
    """Upper bound on clearance at pose k of points carrying load at pose j.

    All world positions are relative to the reference COM in XY and to
    the plane in Z, using translation invariance. Load points at j must
    lie on that plane. Each lies within radius of its own ankle. The CoP
    must be within margin of the convex hull of the input COM projections.
    A negative result rules out all such stationary vertical-resultant
    supports if the same rigid points must also clear the floor at k.
    """
    if not (np.isfinite(radius) and radius > 0 and 0 <= margin < np.inf):
        raise ValueError("finite positive reach and finite nonnegative CoP allowance required")
    # u_i = e_z^T R_ik R_ij^T. Use one common direction for both feet
    # and charge radius times the distance to each individual direction.
    u = np.einsum("...id,...ied->...ie", rot[k, :, 2, :], rot[j])
    mid = u.mean(axis=-2)
    bias = anchors[k, :, 2] - np.einsum("...ij,...j->...i", anchors[j], mid)
    bound = (bias + radius * norm(u - mid[..., None, :])).max(axis=-1)
    support = np.einsum("...ij,...j->...i", centers[j], mid[..., :2]).max(axis=-1)
    return bound + support + margin * norm(mid[..., :2])


def static_check(t, tracks, geometry, *, radius=0.4, at_edges=False):
    """Apply the static pressure condition only to a bracketed, still pose."""
    n = len(t.keep)
    if (
        tracks.shape != (6, n, 3)
        or geometry.world.shape != (n, 2, 3, 3)
        or geometry.ankle.shape != (n, 2, 3)
        or geometry.moving.shape != (n - 1,)
    ):
        raise ValueError("unaligned static measurements")
    ok, cuts = alignment(t)
    dt = t.f["dt"]
    feet = geometry.ankle.copy()
    feet[..., 2] += (tracks[0, :, 2] - t.f["plane"])[:, None]
    centers = (tracks[:, :, :2] - tracks[:1, :, :2]).transpose(1, 0, 2)
    ok &= (
        np.isfinite(t.z).all(1)
        & np.isfinite(t.speed).all(1)
        & np.isfinite(feet).all((1, 2))
        & np.isfinite(geometry.world).all((1, 2, 3))
        & np.isfinite(tracks).all((0, 2))
    )
    slow = (t.speed <= 0.12).all(1)
    mask = slow & (t.z.min(1) > MM + TOL)
    witness = slow & (abs(t.z) <= MM + TOL).all(1) & (t.side == 3)
    fixed = (norm(np.diff(tracks, axis=1)) <= 0.01 * dt).all(0) & (geometry.moving <= 0.04)
    still = np.zeros(n, bool)
    reliable = ok[1:] & ok[:-1] & ~cuts[1:] & fixed
    still[1:-1] = reliable[:-1] & reliable[1:]
    checks = np.zeros((3, n), bool)
    nearby = int(np.floor(1.0 / dt + TOL))
    for left_bound, right_bound in ranges(ok, cut_edges=cuts):
        for start, end in ranges(mask[left_bound:right_bound]):
            a, b = start + left_bound, end + left_bound
            if (b - a) * dt < 0.20 - TOL:
                continue
            left = np.flatnonzero(witness[max(left_bound, a - nearby) : a]) + max(left_bound, a - nearby)
            right = np.flatnonzero(witness[b : min(b + nearby, right_bound)]) + b
            references = []
            if len(left):
                references.append(left[-1])
            elif not (at_edges and left_bound == 0 and a < nearby):
                continue
            if len(right):
                references.append(right[0])
            elif not (at_edges and right_bound == n and n - b < nearby):
                continue
            if not references:
                continue
            checks[0, a:b] = True
            for i, margin in enumerate((0.020, 0.040), start=1):
                ids = np.arange(a, b)
                contradiction = still[ids].copy()
                for k in references:
                    contradiction &= (
                        pressure_limit(
                            ids, k, feet, geometry.world, centers, radius=radius, margin=margin
                        )
                        < -MM - TOL
                    )
                for p, q in ranges(contradiction):
                    if (q - p) * dt >= 0.16 - TOL:
                        checks[i, a + p : a + q] = True
    return checks


def evaluate(t, s, d, obs, tracks, geometry):
    both, either = brackets(t, obs.up)
    quiet, static, wide = static_check(t, tracks, geometry)

    def validate(h, threshold=MM):
        return diagnose(t, tracks, h, threshold, overrule=True)

    visible = t.low > MM + TOL
    advisory = validate(np.where(visible, both[0.06], np.nan), 0.0)
    tube60 = validate(both[0.06])
    checks = {
        "tube40": dict(tube=validate(both[0.04])),
        "tube60": dict(tube=tube60),
        "one_sided": dict(tube=validate(either[0.06])),
        "inclined": dict(tube=advisory),
        "quiet": dict(suspended=quiet),
        "balance": dict(still_pressure=static),
        "balance40": dict(still_pressure=wide),
        "stationary": dict(tube=tube60, still_pressure=static),
        "bracketed_low": dict(tube=advisory | tube60, still_pressure=static),
    }
    return narrow(t, s, d, "settled", checks)


def narrow(t, s, d, parent, checks):
    """A negative witness blocks the original frame and dependent repairs."""
    before = d.masks[parent]
    pre, late = d.diagnostic[parent]
    close = Closures(s.masks["base"], t.cuts)
    stop = combined(late, len(before))
    for arm, signals in checks.items():
        first = dict(pre, **signals)
        y = close(combined(first, len(before)), stop)
        missing = without_anchors(t, y)
        first["unanchored"] = pre["unanchored"] | missing
        y = close(combined(first, len(before)), stop)
        if (y & ~before).any() or without_anchors(t, y).any():
            raise ArithmeticError("unanchored or newly added sample")
        d.masks[arm] = y
        d.diagnostic[arm] = (first, dict(late))
    return d
