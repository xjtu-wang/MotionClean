"""Paired tests of short unsupported loads and partly concealed surface changes.

The scoring side knows the injected loads and level of each stationary
heel. A detector receives a motion without these arrays or trial names.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .core import ranges
from .gait_boundary import audit
from .gait_contrasts import retarget
from .gait_controls import sequence
from .gait_levels import fresh
from .gait_probes import prescribe
from .lafan_report import grouped
from .run_gait_report import long_mask

ARMS = (
    "base",
    "bounded",
    "air",
    "landing",
    "landing_fast",
    "prior_delta",
    "dual_delta",
    "stable_delta",
    "toe_delta",
    "heel_delta",
    "ankle_delta",
    "twice_delta",
    "stance_delta",
)
DEMAND = {
    "ballistic": ((0, 0, 0), (0, 0, 0)),
    "oblique_a": ((0.41, 0.65, 0.05), (0.06, 0.25, 0.44)),
    "oblique_b": ((0.68, 0.65, 0.08), (-0.22, 0.20, 0.62)),
    "middle": ((0, 0, 0), (0.15, 0.65, 0.15)),
    "small": ((0, 0, 0), (0.15, 0.40, 0.15)),
    "alternating": ((0.45, -0.45, 0.45), (0, 0, 0)),
    "steady": ((0, 0, 0), (1, 1, 1)),
}
PARAMS = (
    "panel",
    "kind",
    "hz",
    "stride",
    "airtime",
    "phase",
    "speed",
    "clearance",
    "rise_mm",
    "count",
    "fraction",
    "wave",
    "mode",
    "gap_mm",
    "profile",
)


def trials():
    # The height and vertical velocity of a real platform can be hidden
    # from the toes, the centre of mass, or both.
    for hz in (30, 60, 120):
        for profile, n, phase, speed, a, wave, rise, flat in (
            ("fixed_com", 4, 0.0, 0.8780810414776701, 0.48, 0.018, 30, True),
            ("raised_com", 5, 0.8, 1.0036, 0.47869, 0.012, 36, False),
        ):
            yield (
                "reproduce",
                "box",
                hz,
                12,
                n,
                phase,
                speed,
                0.087,
                rise,
                4,
                a,
                wave,
                "flat" if flat else "follow",
                0,
                profile,
            )

    # Independently set the sole height, time between landings, pose and phase.
    for hz, phi, kind, rise in product(
        (30, 60, 120),
        (0.0, 0.22, 0.51, 0.83),
        ("box", "curb", "stair"),
        (15, 21, 26, 30, 36, 40, 55, 80, 170),
    ):
        for sign in (-1, 1):
            tiltable = rise <= 40 and (kind != "stair" or rise <= 30)
            for pitch in ("normal", "partial", "hidden"):
                if not tiltable and pitch != "normal":
                    continue
                frac = {"normal": 0.0, "partial": 0.48, "hidden": 0.85}[pitch]
                freq = 0.012 if frac else 0.0
                for body in ("flat", "follow") if tiltable and kind != "stair" and frac else ("follow",):
                    yield (
                        "levels",
                        kind,
                        hz,
                        12,
                        5,
                        phi,
                        0.92,
                        0.095,
                        rise * sign,
                        4,
                        frac,
                        freq,
                        body,
                        0,
                        pitch,
                    )
    for hz, phase, pose, mm in product(
        (30, 60, 120), (0.0, 0.22, 0.51, 0.83), ("toe", "heel", "level"), (21, 30, 40)
    ):
        yield ("safe", pose, hz, 12, 5, phase, 0.92, 0.095, mm, 4, 0.0, 0.0, "flat", 0, "posture")
    # Keep each horizontal footprint fixed within the entire force contrast.
    for stride, gap, speed in product(range(9, 16), (33, 42), (0.8, 0.9, 1.0, 1.1)):
        for mode in DEMAND:
            yield (
                "load",
                "gravity",
                30,
                stride,
                4,
                0.0,
                speed,
                0.09,
                0,
                3,
                0.0,
                0.0,
                mode,
                gap,
                "start",
            )
            if mode.startswith("oblique"):
                yield (
                    "load",
                    "gravity",
                    30,
                    stride,
                    4,
                    0.0,
                    speed,
                    0.09,
                    0,
                    3,
                    0.0,
                    0.0,
                    mode,
                    gap,
                    "reverse",
                )


def create(record):
    (
        panel,
        kind,
        hz,
        stride,
        n,
        phase,
        speed,
        clearance,
        mm,
        count,
        fraction,
        wave,
        body,
        gap,
        profile,
    ) = record
    config = dict(fps=hz, stride=stride, airtime=n, phase=phase, speed=speed, clearance=clearance)
    if panel == "load":
        c = sequence(low_gap=gap / 1000, **config)
        demand = np.column_stack((np.zeros(3), *DEMAND[body]))
        return prescribe(c, demand[::-1] if profile == "reverse" else demand)
    if panel == "safe":
        if kind == "level":
            return sequence(**config)
        if kind == "heel":
            return sequence(pitch_heel=mm / 1000, **config)
        return sequence("toe", mm / 1000, **config)
    flags = (
        dict(align_toes=True, prevent_dip=True, pitch_fraction=fraction, pitch_wave=wave)
        if fraction
        else {}
    )
    c = sequence(kind, mm / 1000, count=count, **flags, **config)
    if body == "flat":
        c = retarget(c, sequence(**config).target)
    return c


def methods(edge):
    if edge == "rim":
        from .gait_rim import ARMS as names

        return ("base", *names[1:])
    if edge:
        from .gait_transition import ARMS as names

        return ("base", *names[1:])
    return ARMS


def evaluate_control(record, *, edge=False):
    c = create(record)
    t, s, decision = fresh(c.motion)
    if edge:
        from .gait_levels import relative
        from .gait_transition import decide

        decide(t, s, decision, relative(c.motion))
        if edge == "rim":
            from .gait_rim import apply, axes

            apply(t, s, decision, axes(c.motion))
    header = dict(zip(PARAMS, record, strict=True))
    masks = {k: decision.masks["original" if k == "base" else k] for k in methods(edge)}
    rows = audit(t, c, slice(None), masks)
    n = len(c.phase)
    contact = c.phase < 1e-6
    # All paired alternatives evaluate the very same times.
    if header["panel"] in ("levels", "reproduce"):
        changed = c.step[:-1][np.abs(np.diff(c.level)) > 1e-4]
        target = (c.phase > 1e-6) & (c.phase < 1 - 1e-6) & np.isin(c.step, changed)
    elif header["panel"] == "safe":
        target = (c.step >= 5) & (c.step <= 7)
    else:
        target = c.air
    if not target.any():
        raise ValueError("empty reference")
    before = long_mask(masks["air"], t.cuts, t.f["dt"])
    cols = []
    for r in rows:
        key = r["arm"]
        y = masks[key]
        large = long_mask(y, t.cuts, t.f["dt"])
        # A disconnected core cannot count as a complete encounter.
        joined = full = 0
        for a, b in ranges(target):
            full += int(y[a:b].all() and not t.cuts[a + 1 : b].any())
            if a and b < n:
                joined += int(y[a - 1 : b + 1].all() and not t.cuts[a : b + 1].any())
        if header["panel"] == "load" and t.low_min.shape != (n,):
            raise ArithmeticError("wrong foot envelope")
        cols.append(
            dict(
                **header,
                **r,
                core=int(target.sum()),
                core_kept=int((y & target).sum()),
                core_long=int((large & target).sum()),
                full=full,
                events=len(list(ranges(target))),
                linked=joined,
                full_long=int(large[target].all() and not t.cuts[1:][target[1:] & target[:-1]].any()),
                motion_clear=int((target & (t.low_min > 0.01) & ~t.contact).sum()),
                added=int((y & target & ~masks["air"]).sum()),
                add_long=int((large & target & ~before).sum()),
                lost=int((masks["air"] & ~y).sum()),
                lost_long=int((before & ~large).sum()),
                shifted_support=int((contact & (np.abs(c.level) > 1e-9) & y).sum()),
            )
        )
    return dict(cases=cols)


def summarize(rows, *, edge=False):
    names = methods(edge)
    if len(rows) != len(names) * len(list(trials())):
        raise ValueError("incomplete grid")
    for start, case in enumerate(trials()):
        for arm, r in zip(names, rows[start * len(names) : (start + 1) * len(names)], strict=True):
            if arm != r["arm"] or case != tuple(r[k] for k in PARAMS):
                raise ValueError("unpaired result")
    return dict(
        cases=rows,
        summary=grouped(rows, ("panel", "arm", "mode"), skip=PARAMS),
        levels=grouped(
            [r for r in rows if r["panel"] == "levels"],
            ("arm", "profile", "mode", "rise_mm"),
            skip=PARAMS,
        ),
        profiles=grouped(rows, ("panel", "arm", "kind", "profile", "hz"), skip=PARAMS),
    )
