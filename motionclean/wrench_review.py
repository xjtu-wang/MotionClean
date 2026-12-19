"""Experimental circular friction cones for known centroidal moments only.

The production eight-ray comparison stays frozen. For a point force f, the
normalized wrench map is Af=(f, r cross f). A feasible set of forces gives
an upper bound U on min ||Af-b||. Any ||y||<=1 that satisfies A_i^T y in
the dual cone of every contact gives the lower bound L=max(0, -b dot y).
Both witnesses are returned. Inadequate bounds require review.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from .core import digest, encode, lines, write
from .dynamics import Contact, G, solve_frame, wrench_target
from .inventory import environment
from .scene_scan import SceneConfig

TOLERANCE = 5e-9


def _data(com, contacts, height):
    if np.shape(com) != (3,) or not np.isfinite(com).all() or not np.isfinite(height) or height <= 0:
        raise ValueError("unknown COM or height")
    points = np.asarray([p.point for p in contacts], float)
    n = np.asarray([p.normal for p in contacts], float)
    mu = np.asarray([p.mu for p in contacts], float)
    if (
        points.shape != (len(contacts), 3)
        or n.shape != points.shape
        or not all(p.valid for p in contacts)
        or mu.shape != (len(contacts),)
        or not all(np.isfinite(x).all() for x in (points, n, mu))
        or (mu < 0).any()
    ):
        raise ValueError("invalid contact")
    length = np.linalg.norm(n, axis=1)
    if (length < 1e-9).any() or not np.isfinite(length).all():
        raise ValueError("invalid contact normal")
    return (points - com) / height, n / length[:, None], mu


def _oracle(r, n, mu, y):
    """Minimum directional derivative on each continuous unit-normal section."""
    gradient = y[:3] + np.cross(y[3:], r)
    normal = np.sum(gradient * n, axis=1)
    tangent = gradient - normal[:, None] * n
    length = np.linalg.norm(tangent, axis=1)
    unit = np.divide(tangent, length[:, None], out=np.zeros_like(tangent), where=length[:, None] > 1e-15)
    return normal - mu * length, n - mu[:, None] * unit


def _dual(r, n, mu, error, margin, axis, slack):
    """Find a feasible lower-bound witness. Return zero if feasibility is uncertain."""
    y = error.copy()
    eps = 1e-13 * (1 + np.linalg.norm(y))
    if slack.min() > 1e-8:
        # Every normal is in a common open hemisphere with enough margin
        # for its cone. Move the residual slightly into the common dual cone.
        y += axis * max(0, float(np.max((eps - margin) / slack)))
    else:
        # For more general geometry, project successively onto the violated
        # ray half-spaces. This loop never grants a certificate on its own.
        for _ in range(96):
            val, direction = _oracle(r, n, mu, y)
            i = int(np.argmin(val))
            if val[i] >= 0:
                break
            ray = np.r_[direction[i], np.cross(r[i], direction[i])]
            y += ray * ((eps - val[i]) / (ray @ ray))
    length = np.linalg.norm(y)
    if not np.isfinite(length) or length <= 1e-16:
        return np.zeros(6)
    y /= length * (1 + 1e-14)
    witness = _oracle(r, n, mu, y)[0]
    if not np.isfinite(witness).all() or witness.min() < 0 or np.linalg.norm(y) > 1:
        return np.zeros(6)
    return y


def _feasible(forces, n, mu):
    """Remove numerical normal and tangential overshoot before measuring the bound."""
    z = np.sum(forces * n, axis=1)
    tangent = forces - z[:, None] * n
    z = np.maximum(z, 0.0)
    length = np.linalg.norm(tangent, axis=1)
    scale = np.minimum(1.0, mu * z / np.maximum(length, 1e-30))
    return z[:, None] * n + scale[:, None] * tangent


def solve_wrench(com, acc, ldot_per_kg, contacts, height, *, tolerance=TOLERANCE, max_iter=48):
    """Refine cone rays only where needed. Never infer zero angular momentum from absence."""
    if not np.isfinite(tolerance) or tolerance <= 0 or type(max_iter) is not int or max_iter < 1:
        raise ValueError("invalid solver budget")
    if np.shape(acc) != (3,) or not np.isfinite(acc).all():
        raise ValueError("expected a finite acceleration")
    if ldot_per_kg is None:
        return dict(solve_frame(com, acc, None, contacts, height), certificate="force_only_not_assessed")
    if np.shape(ldot_per_kg) != (3,) or not np.isfinite(ldot_per_kg).all():
        raise ValueError("expected finite angular change per mass")
    if not contacts:
        out = solve_frame(com, acc, ldot_per_kg, contacts, height)
        value = out["residual"]
        b = wrench_target(acc, ldot_per_kg, height)
        return dict(
            out,
            certificate="empty_contact",
            lower_bound=value,
            upper_bound=value,
            bound_gap=0.0,
            iterations=0,
            dual=-b / value if value else np.zeros(6),
        )
    r, n, mu = _data(com, contacts, height)
    b = wrench_target(acc, ldot_per_kg, height)
    axis = np.r_[n.mean(0), np.zeros(3)]
    slack = _oracle(r, n, mu, axis)[0]
    # Start with the normal rays, independent of any arbitrary world heading.
    owners = np.arange(len(n))
    directions = n.copy()
    upper, lower = None, None
    reason = "iteration_limit"
    for iteration in range(1, max_iter + 1):
        A = np.c_[directions, np.cross(r[owners], directions)].T
        try:
            fit = lsq_linear(A, b, bounds=(0, np.inf), method="bvls", tol=1e-13, max_iter=500)
        except (np.linalg.LinAlgError, RuntimeError, FloatingPointError, ValueError):
            reason = "linear_solver_failure"
            break
        if not fit.success or not np.isfinite(fit.x).all():
            reason = "linear_solver_failure"
            break
        forces = np.zeros_like(n)
        np.add.at(forces, owners, directions * np.maximum(fit.x, 0)[:, None])
        forces = _feasible(forces, n, mu)
        error = np.r_[forces.sum(0), np.cross(r, forces).sum(0)] - b
        if not np.isfinite(error).all():
            reason = "nonfinite_wrench"
            break
        value = float(np.linalg.norm(error))
        margin, candidate = _oracle(r, n, mu, error)
        dual = _dual(r, n, mu, error, margin, axis, slack)
        # Account for summation error, particularly with nearly opposing loads.
        guard = (
            64
            * np.finfo(float).eps
            * (1 + np.linalg.norm(b) + np.sum(abs(forces)) * (1 + np.max(abs(r))))
        )
        upper = float(value + guard)
        lower = max(0.0, float(-dual @ b - guard))
        if 0 <= upper - lower <= tolerance:
            return dict(
                status="solved",
                solver="circular_wrench",
                certificate="primal_dual",
                torque_enabled=True,
                distribution="one_optimum",
                forces_mg=forces,
                dual=dual,
                residual=value,
                force_residual=float(np.linalg.norm(error[:3])),
                moment_residual=float(np.linalg.norm(error[3:])),
                iterations=iteration,
                lower_bound=lower,
                upper_bound=upper,
                bound_gap=upper - lower,
            )
        add = np.flatnonzero((margin < -1e-14) & (mu > 0))
        if len(add) == 0:
            reason = "insufficient_dual_bound"
            break
        owners = np.r_[owners, add]
        directions = np.vstack((directions, candidate[add]))
    return dict(
        status="solver_failed",
        solver="circular_wrench",
        certificate="uncertain",
        cause=reason,
        residual=None,
        force_residual=None,
        moment_residual=None,
        forces_mg=None,
        dual=None,
        torque_enabled=True,
        iterations=iteration,
        lower_bound=lower,
        upper_bound=upper,
        bound_gap=None,
    )


def conflict(result, limit=SceneConfig().dynamic_limit):
    """Classify only when the certified interval lies on one side of the threshold."""
    if not np.isfinite(limit) or limit < 0:
        raise ValueError("invalid threshold")
    if result["certificate"] not in ("primal_dual", "empty_contact"):
        return None
    if result["upper_bound"] <= limit:
        return False
    if result["lower_bound"] > limit:
        return True
    return None


def yaw_case(amplitude, angle):
    """A rotated rectangular support with an independent circular-cone solution.

    Projecting the requested total force onto the friction cone is a lower
    bound. Moving its CoP by h(a-mu)/(1+mu*a) inside this rotating footprint
    also satisfies the requested moment, so the bound is attained.
    """
    mu = 0.6
    delta = max(0.0, amplitude - mu)
    if (
        not np.isfinite([amplitude, angle]).all()
        or amplitude < 0
        or 0.8 * delta / (1 + mu * amplitude) > 0.10
    ):
        raise ValueError("analytic pressure center outside benchmark domain")
    R = Rotation.from_euler("z", angle, degrees=True).as_matrix()
    contacts = [Contact(R @ [x, y, 0.0], mu=mu) for x in (-0.1, 0.1) for y in (-0.04, 0.04)]
    args = (
        np.array([0.0, 0.0, 0.8]),
        R @ [amplitude * G, 0.0, 0.0],
        R @ [0.0, -0.8 * amplitude * G, 0.0],
        contacts,
        1.70,
    )
    return args, delta / np.hypot(1.0, mu)


def rotation_rows(steps):
    limit = SceneConfig().dynamic_limit
    for amplitude in (0.60, 0.70, 0.735, 0.77):
        for angle in np.arange(steps) * (360.0 / steps):
            args, expected = yaw_case(amplitude, angle)
            old = solve_frame(*args)
            result = solve_wrench(*args)
            baseline = old["residual"]
            yield dict(
                amplitude_g=amplitude,
                angle_deg=angle,
                expected=expected,
                expected_conflict=bool(expected > limit),
                pyramid=baseline,
                pyramid_conflict=bool(baseline > limit) if baseline is not None else None,
                circular=result,
                circular_conflict=conflict(result, limit),
            )


def stress_rows(samples, seed):
    rng = np.random.default_rng(seed)
    for i in range(samples):
        count = int(rng.integers(1, 8))
        c = np.array([0.0, 0.0, 0.80])
        a = rng.normal(size=3) * G * 0.5
        dl = rng.normal(size=3) * G * 0.3
        p = rng.uniform(-0.30, 0.30, (count, 3))
        normals = rng.uniform(-0.15, 0.15, (count, 3)) + [0, 0, 1]
        if i % 3 == 1:
            normals[:] = [0, 0, 1]
        if i % 3 == 2:
            normals[-1] = [1, 0, 0]
        mu = rng.uniform(0.20, 0.65, count)
        contacts = [Contact(q, n, m) for q, n, m in zip(p, normals, mu, strict=True)]
        R = Rotation.from_euler("z", 73, degrees=True).as_matrix()
        rotated = [Contact(R @ q, R @ n, m) for q, n, m in zip(p, normals, mu, strict=True)]
        base = solve_wrench(c, a, dl, contacts, 1.7)
        extra = Contact(np.array([0.25, 0.0, 0.3]))
        changes = dict(
            yaw=solve_wrench(R @ c, R @ a, R @ dl, rotated, 1.7),
            reorder=solve_wrench(c, a, dl, contacts[::-1], 1.7),
            duplicate=solve_wrench(c, a, dl, contacts + [contacts[0]], 1.7),
            additional=solve_wrench(c, a, dl, contacts + [extra], 1.7),
        )
        delta = {
            name: (
                r["residual"] - base["residual"]
                if base["residual"] is not None and r["residual"] is not None
                else None
            )
            for name, r in changes.items()
        }
        yield dict(
            index=i,
            com=c,
            acc=a,
            ldot_per_kg=dl,
            points=p,
            normals=normals,
            mu=mu,
            base=base,
            comparisons=changes,
            delta=delta,
        )


def _results(rotations, stress):
    by_case = []
    for amp in sorted({r["amplitude_g"] for r in rotations}):
        rows = [r for r in rotations if r["amplitude_g"] == amp]
        valid = [r for r in rows if r["circular"]["residual"] is not None]

        def compare(key):
            observed = [r for r in rows if r[key] is not None]
            return dict(
                evaluated=len(observed),
                unresolved=len(rows) - len(observed),
                mismatches=sum(r[key] != r["expected_conflict"] for r in observed),
            )

        by_case.append(
            dict(
                amplitude_g=amp,
                expected=rows[0]["expected"],
                headings=len(rows),
                pyramid=compare("pyramid_conflict"),
                circular=compare("circular_conflict"),
                max_circular_error=max(
                    (abs(r["circular"]["residual"] - r["expected"]) for r in valid), default=None
                ),
                misses_interval=sum(
                    not r["circular"]["lower_bound"] <= r["expected"] <= r["circular"]["upper_bound"]
                    for r in valid
                ),
            )
        )
    stats = {}
    for key in ("yaw", "reorder", "duplicate", "additional"):
        observed = [r["delta"][key] for r in stress if r["delta"][key] is not None]
        errors = [max(0, x) if key == "additional" else abs(x) for x in observed]
        stats[key] = dict(
            paired=len(observed),
            unresolved=len(stress) - len(observed),
            worst=max(errors, default=None),
            violations=sum(x > TOLERANCE for x in errors),
        )
    return dict(rotation=by_case, stress=stats, authority="synthetic_numerical_check", real_frames=0)


def study(out, *, steps=720, samples=120, seed=413):
    if steps < 1 or samples < 1 or seed < 0:
        raise ValueError("invalid numerical sweep")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    write(
        out / "protocol.json",
        dict(
            environment=environment(),
            steps=steps,
            samples=samples,
            seed=seed,
            friction=0.6,
            threshold=SceneConfig().dynamic_limit,
            absolute_residual_tolerance=TOLERANCE,
            benchmark="constant height .8 m, body height 1.70 m, foot x +/-.10 m and y +/-.04 m",
            comparison="frozen eight rays vs circular-cone primal and dual bounds, known moments only",
            stress="scripted arbitrary demands, +73 deg yaw, reversal, duplication, extra contact (.25,0,.3)",
            authority="numerical_diagnostic_only",
        ),
    )
    rotations = list(rotation_rows(steps))
    stress = list(stress_rows(samples, seed))
    summary = _results(rotations, stress)
    lines(out / "rotation.jsonl", rotations)
    lines(out / "stress.jsonl", stress)
    write(out / "summary.json", summary)
    write(out / "checksums.json", {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--steps", type=int, default=720)
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--seed", type=int, default=413)
    print(encode(study(**vars(parser.parse_args()))))
