"""Analytic mechanical counterexamples, never human labels or robot successes."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .dynamics import Contact, G, solve_frame, solve_phase


@dataclass(frozen=True)
class Constraint:
    name: str
    body_site: str
    point: tuple[float, float, float]
    normal: tuple[float, float, float]
    start: int
    end: int
    mu: float

    def admit(self, frame, observed, *, tolerance=0.025):
        position = np.asarray(observed.get(self.body_site, []), dtype=float)
        if (
            position.shape != (3,)
            or not np.isfinite(position).all()
            or not np.isfinite(self.point).all()
            or not np.isfinite(tolerance)
            or tolerance < 0
            or not self.start <= frame < self.end
            or np.linalg.norm(np.asarray(observed[self.body_site]) - self.point) > tolerance
        ):
            return []
        return [Contact(np.array(self.point), self.normal, self.mu, self.name)]


def dependency(flat, alternative, negative, *, trusted, duration_s, impact=False):
    """Provisional synthetic diagnostic. Missing inertia or alternative evidence forces review."""
    if not trusted or impact or not np.isfinite(duration_s) or duration_s < 0.12 or not len(flat):
        return "uncertain"
    if any(r is None or not np.isfinite(r) for r in flat):
        return "uncertain"
    if max(flat) < 0.01:
        return "compatible"
    if (
        not alternative
        or not negative
        or any(r is None or not np.isfinite(r) for r in (*alternative, *negative))
    ):
        return "uncertain"
    if min(flat) > 0.03 and max(alternative) < 0.01 and min(negative) > 0.025:
        return "dependent"
    return "uncertain"


def synthetic_controls():
    tests = []
    # The signs below are spatial y moments. The supplied 2-D xFz-zFx has the opposite sign.
    examples = [
        ("rear_static_seat", -0.2, 0.0, 0.0, 0.0, True, False, "dependent"),
        ("braking", -0.2, -0.25 * G, 0.0, 0.0, True, False, "compatible"),
        ("forward_start", 0.0, 0.25 * G, 0.0, 0.0, True, False, "uncertain"),
        ("angular_correction", 0.0, 0.25 * G, 0.0, -0.2 * G, True, False, "compatible"),
        ("ballistic", 0.0, 0.0, -G, 0.0, False, False, "compatible"),
        ("hover", 0.0, 0.0, 0.0, 0.0, False, False, "uncertain"),
        ("hand_ground", 0.25, 0.0, 0.0, 0.0, True, True, "compatible"),
        ("contact_without_load", 0.0, 0.0, 0.0, 0.0, True, False, "compatible"),
    ]
    for name, x, ax, az, moment, stance, palm, expected in examples:
        flat = []
        alt = []
        negative = []
        for mu in (0.35, 0.60):
            c = np.array([x, 0.0, 0.8])
            acc = np.array([ax, 0.0, az])
            dl = np.array([0.0, moment, 0.0])
            foot = (
                [
                    Contact(np.array([px, py, 0.0]), mu=mu, name=f"foot{px}/{py}")
                    for px in [-0.1, 0.1]
                    for py in [-0.04, 0.04]
                ]
                if stance
                else []
            )
            contacts = foot + ([Contact(np.array([0.4, 0.0, 0.0]), mu=mu, name="hand")] if palm else [])
            seat = Constraint("seat", "pelvis", (-0.34, 0.0, 0.43), (0.0, 0.0, 1.0), 20, 60, mu)
            obs = {"pelvis": seat.point} if name in {"rear_static_seat", "contact_without_load"} else {}

            def residual(points):
                return solve_frame(c, acc, dl, points, 1.7)["residual"]

            flat.append(residual(contacts))
            inferred = residual(foot)
            known = residual(contacts)
            if obs:
                alt.append(residual(contacts + seat.admit(30, obs)))
                for wrong in [
                    replace(seat, point=(-0.34, 0.0, 0.8)),
                    replace(seat, point=(0.32, 0.0, 0.43)),
                    replace(seat, body_site="shoulder"),
                    replace(seat, start=61, end=101),
                ]:
                    negative.append(residual(contacts + wrong.admit(30, obs)))
        actual = dependency(flat, alt, negative, trusted=True, duration_s=0.2)
        if actual != expected:
            raise AssertionError((name, expected, actual))
        tests.append(
            dict(
                case=name,
                evidence="analytic_control",
                expected=expected,
                result=actual,
                flat=flat,
                alternative=alt,
                negative=negative,
                known_contact_residual=known,
                incomplete_contact_residual=inferred,
                static_projection_inside=abs(x) <= 0.1,
                interaction_present=bool(obs),
                authority="regression_only",
            )
        )
    # A known horizontal load must be applied at the observed hand and in the measured direction.
    # Pure vertical projection does not detect friction overload.
    contacts = [Contact(np.array([x, 0.0, 0.0]), mu=0.3, name=str(x)) for x in (-0.1, 0.1)]
    tow = Constraint("tow", "palm", (0.3, 0.0, 0.8), (1.0, 0.0, 0.0), 0, 20, 0.0)
    c = np.array([0.0, 0.0, 0.8])

    def load(extra):
        return solve_frame(c, [0.5 * G, 0, 0], np.zeros(3), contacts + extra, 1.7)["residual"]

    hand = {"palm": tow.point}
    correct = tow.admit(4, hand)
    bad = [
        replace(tow, normal=(-1.0, 0.0, 0.0)).admit(4, hand),
        tow.admit(24, hand),
        tow.admit(4, {"knee": tow.point}),
    ]
    no = load([])
    yes = load(correct)
    wrong = [load(x) for x in bad]
    result = dependency([no], [yes], wrong, trusted=True, duration_s=0.2)
    if result != "dependent":
        raise AssertionError("traction constraint failed")
    tests.append(
        dict(
            case="traction",
            evidence="analytic_control",
            expected="dependent",
            result=result,
            flat=[no],
            alternative=[yes],
            negative=wrong,
            authority="regression_only",
        )
    )
    pos = np.tile(c, (9, 1))
    acc = np.tile([0.5 * G, 0.0, 0.0], (9, 1))
    phase = solve_phase(pos, acc, np.zeros_like(pos), [contacts + correct] * 9, 1.7, [0] * 9)
    if phase["status"] != "solved" or np.max(phase["residual"]) > 1e-5:
        raise AssertionError("phase constraint failed")
    tests[-1]["joint_phase_max"] = float(np.max(phase["residual"]))
    return tests
