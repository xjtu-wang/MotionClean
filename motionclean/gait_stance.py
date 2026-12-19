"""Phase sensitivity of the observed foot speed and its effect on support.

Compute local endpoint derivatives only for a sustained low-travel stop.
Measure changes after freezing the original surface, and separately after
a full plane refit. These ablations cannot change production contacts.
"""

from __future__ import annotations

from functools import partial
from itertools import product

import numpy as np

from .core import ranges
from .gait_controls import sequence, wave
from .gait_dynamics import norm, required
from .gait_mass_controls import detect
from .gait_rigid import axes, evaluate
from .gait_speed import speed as hips_speed
from .geometry import contact_events
from .kinematics import com_prior
from .lafan_report import grouped
from .run_gait_report import long_mask
from .scene_scan import _spans, classify, replay_dynamics, scene_features

ARMS = ("base", "fixed", "refit", "blind_only")
FIELDS = ("hz", "stride", "airtime", "speed", "phase", "steep", "case", "mm")
KEY = "bounded_foot"


def planted(points, t, kinds, prior, *, limit=0.12, duration=0.075, spread=0.006):
    """Use only differences with both ends in the same stationary episode."""
    out = prior.copy()
    if not len(t) or len(t) < 2:
        return out
    dt = np.diff(t)
    if not np.isfinite(dt).all() or (dt <= 0).any():
        raise ValueError("monotone finite time required")
    for j in np.flatnonzero(np.asarray(kinds) == "foot"):
        x = points[:, j]
        edges = norm(np.diff(x, axis=0)) <= limit * dt
        for a, end in ranges(edges):
            b = end + 1
            if t[b - 1] - t[a] < duration - 1e-9 or np.ptp(x[a:b, 2]) > spread + 1e-9:
                continue
            out[a:b, j] = np.gradient(x[a:b], t[a:b], axis=0)
    return out


def experiment(m, mask, config, cuts, *, refit):
    f, _ = scene_features(m, mask, config, cuts, velocity_probe=planted if refit else None)
    if not refit:
        for a, b in _spans(f):
            if b - a < 5:
                continue
            sl = slice(a, b)
            points = f["sites"][sl]
            vec = planted(points, m.time[sl], f["kinds"], f["site_velocity"][sl])
            v, active, _ = contact_events(
                points,
                f["names"],
                f["kinds"],
                f["sides"],
                m.time[sl],
                m.frames[sl],
                config.speed_limit,
                config.min_contact_s,
                vectors=vec,
            )
            f["site_velocity"][sl] = vec
            f["speed"][sl] = v
            f["active"][sl] = active
    f.update(replay_dynamics(f, config))
    f.update(classify(f, config))
    return f


def motion(m, arm):
    if arm not in ("base", "fixed", "refit"):
        raise ValueError("unknown stance mode")
    hook = None if arm == "base" else partial(experiment, refit=arm == "refit")
    t, s, d = detect(m, scene_probe=hook)
    evaluate(t, s, d, axes(m), d.scores["tracks"])
    return t, d.masks[KEY], d.diagnostic[KEY]


def choices(m):
    source = motion(m, "base")
    original = source[0]
    yield "base", *source
    for k in ("fixed", "refit"):
        t, y, flags = motion(m, k)
        for tag in ("valid", "quality", "cut_edges"):
            np.testing.assert_array_equal(original.f[tag], t.f[tag])
        if k == "fixed":
            np.testing.assert_allclose(original.f["plane"], t.f["plane"], atol=0, rtol=0)
        yield k, t, y, flags
    # A deliberately narrow diagnostic: if a recording had no surface
    # at all, report the separate refit. Never paste in its internal spans.
    fallback = not np.isfinite(original.f["plane"]).any()
    yield "blind_only", *((t, y, flags) if fallback else source)


def trials():
    for speed, phase in product((2.1, 2.6, 3.1, 3.5), (0.0, 0.37, 0.72)):
        for case, mm in (
            ("gravity", 0),
            ("stall", 0),
            ("hover", 0),
            ("lateral", 300),
            ("oscillate", 4),
            ("stair", 120),
            ("stair", -120),
            ("stair", 180),
            ("stair", -180),
            ("box", 120),
            ("box", -120),
            ("box", 180),
            ("box", -180),
            ("box", 30),
            ("box", -30),
        ):
            yield (30, 8, 4, speed, phase, True, case, mm)
    for speed, phase, hz, steep in product((2.1, 3.1), (0.0, 0.37, 0.72), (30, 60, 120), (False, True)):
        if hz == 30 and steep:
            continue
        for case, mm in (("gravity", 0), ("stall", 0), ("stair", 120), ("box", -120)):
            yield (hz, 8, 4, speed, phase, steep, case, mm)


def wall_minimum(stride, airtime, speed, clearance, steep, kind, rise):
    """Sample the 20 cm foot segment against all crossed risers."""
    h = stride / 30
    step = h * speed
    if step <= 0.20:
        raise ValueError("tread shorter than foot")
    top = 2 if kind == "box" else 4

    def level(j):
        return rise * (np.clip(j - 4, 0, top) if kind == "stair" else ((j >= 5) & (j < 7)))

    tau = np.linspace(0, 1, 2401)
    g = wave(tau)
    lift = clearance * np.sin(np.pi * tau) ** (1 if steep else 2)
    smallest = np.inf
    for k in range(2, 10):
        y = (k + 2 * g) * step + 0.01
        begin = np.floor((y - 0.10 - 0.01) / step + 0.5).astype(int)
        end = np.floor((y + 0.10 - 0.01) / step + 0.5).astype(int)
        high = np.maximum(level(begin), level(end))
        foot = level(k) + (level(k + 2) - level(k)) * g + lift
        smallest = min(smallest, float(np.min(foot - high)))
    return smallest


def create(spec):
    hz, stride, airtime, v, p, steep, kind, mm = spec
    terrain = kind in ("stair", "box")
    rise = mm / 1000
    clearance = 0.22 if steep else 0.16
    if terrain:
        for candidate in (clearance, 0.24, 0.26, 0.28, 0.30):
            if wall_minimum(stride, airtime, v, candidate, steep, kind, rise) >= -1e-8:
                clearance = candidate
                break
        else:
            raise ValueError("foot crosses physical riser")
    c = sequence(
        kind,
        rise,
        hz,
        stride=stride,
        airtime=airtime,
        speed=v,
        clearance=clearance,
        phase=p,
        steep=steep,
        count=2,
        com_height=0.795,
        running_slope=terrain,
    )
    # All locations must pass the known support geometry, including the
    # landing just before leaving the higher or lower platform.
    free = (c.phase > 1e-7) & (c.phase < 1 - 1e-7)
    changes = np.isin(c.step, (4, 6)) if kind == "box" else np.isin(c.step, (4, 5, 6, 7))
    target = free & changes if terrain else c.air
    q = required(com_prior(c.motion), c.motion.dt)
    inside = free[1:-1] & free[2:] & free[:-2]
    if terrain or kind == "gravity":
        if not (norm(q[inside]) < 1e-6).all():
            raise ValueError("flight demand")
        z = q[:, 2]
        if np.any((z > 4 + 1e-5) | (z < -1e-5) | (norm(q[:, :2]) > 0.6 * z + 1e-5)):
            raise ValueError("support demand")
        for a, b in ranges(~free):
            lead = int(c.step[a]) % 2
            foot = c.heel[a:b, lead]
            if (abs(foot[:, 1] - c.level[a:b]) > 1e-8).any() or np.ptp(foot[:, 0]) > 1e-8:
                raise ValueError("unsteady touchdown")
    return c, free, target, clearance


def measure(spec):
    c, free, target, clearance = create(spec)
    m = c.motion
    spans = list(ranges(target))
    rows = []
    fields = dict(zip(FIELDS, spec, strict=True))
    fields["steep"] = int(fields["steep"])
    for k, t, y, (pre, late) in choices(m):
        long = long_mask(y, t.cuts, m.dt)
        if k == "base":
            old = y
            original = long
        plane = np.isfinite(t.f["plane"])
        wrong = ~free & plane & (abs(t.f["plane"] - c.level) > 0.020 + 1e-8)
        rows.append(
            dict(
                **fields,
                arm=k,
                cases=1,
                clearance_mm=round(clearance * 1000),
                samples=len(y),
                frames=int(target.sum()),
                events=len(spans),
                kept=int(y.sum()),
                long=int(long.sum()),
                complete=int(long.any()),
                new=int((long & ~original).sum()),
                lost=int((original & ~long).sum()),
                accepted=int(y[target].sum()),
                exposed=int(long[target].sum()),
                gain=int((y & ~old & target).sum()),
                wrong=int((y & wrong).sum()),
                entire=sum(y[a:b].all().item() for a, b in spans),
                entire_long=sum(long[a:b].all().item() for a, b in spans),
                unknown=int((~plane).sum()),
                quality=int((t.f["quality"] != 0).sum()),
                heel=int(pre["blind"].sum()),
                outside=int(late["outside"].sum()),
                impulse=int(pre["impulse"].sum()),
                support=int((t.contact & ~free).sum()),
                free_contact=int((t.contact & free).sum()),
                on_ground=int((~free).sum()),
            )
        )
    return dict(cases=rows)


def summarize(rows):
    spec = list(trials())
    if len(rows) != len(spec) * len(ARMS):
        raise ValueError("missing stance trials")
    for i, vals in enumerate(spec):
        for row, arm in zip(rows[i * len(ARMS) : (i + 1) * len(ARMS)], ARMS, strict=True):
            if tuple(row[k] for k in FIELDS) != vals or arm != row["arm"]:
                raise ValueError("unpaired input")
    skip = (*FIELDS, "clearance_mm")
    return dict(
        cases=rows,
        summary=grouped(rows, ("hz", "steep", "case", "arm"), skip=skip),
        by_level=grouped(rows, ("hz", "steep", "case", "mm", "arm"), skip=skip),
    )


def run(job):
    from collections import defaultdict

    from .gait_replay import read_truth
    from .lafan import load, members

    archive, _, folder, row = job
    info = row["info"][0]
    name, family = info["take"], info["family"]
    m, _ = load(archive, members(archive)[name])
    if m.sha256 != info["sha256"]:
        raise ValueError("different source")
    refs = read_truth(folder, row)["flags"]
    out = defaultdict(list)
    for arm, t, y, (pre, late) in choices(m):
        header = dict(take=name, family=family, arm=arm)
        full = long_mask(y, t.cuts, m.dt)
        old_pose = t.f["valid"] & (t.f["quality"] == 0)
        if arm == "base":
            old = t
            mask = y
            parent = full
            velocity = hips_speed(m.xyz[:, m.names.index("Hips"), :2], old_pose, t.cuts, m.dt)
        high = long_mask((velocity >= 2) & y, t.cuts, m.dt)
        clocks = t.f["cut_edges"]
        np.testing.assert_array_equal(clocks, old.f["cut_edges"])
        a, b = old.f["plane"], t.f["plane"]
        both = np.isfinite(a) & np.isfinite(b)
        delta = abs(a[both] - b[both])
        parts = list(ranges(y, cut_edges=t.cuts))
        out["by_take"].append(
            dict(
                **header,
                takes=1,
                frames=len(y),
                kept=int(y.sum()),
                clips=len(parts),
                short=sum((j - i) * m.dt < 1 for i, j in parts),
                two_seconds=int(full.sum()),
                added=int((full & ~parent).sum()),
                lost=int((parent & ~full).sum()),
                gain=int((y & ~mask).sum()),
                loss=int((mask & ~y).sum()),
                sustained=int(high.sum()),
                no_plane=int((~np.isfinite(b)).sum()),
                new_plane=int((np.isfinite(b) & ~np.isfinite(a)).sum()),
                lost_plane=int((np.isfinite(a) & ~np.isfinite(b)).sum()),
                plane_change=int((delta > 1e-9).sum()),
                plane_mm=int((delta > 0.001).sum()),
                plane_cm=int((delta > 0.01).sum()),
                level_change=int((t.cuts != old.cuts).sum()),
                contacts=int(t.contact.sum()),
                new_contacts=int((t.contact & ~old.contact).sum()),
                lost_contacts=int((old.contact & ~t.contact).sum()),
                missing=int(late["missing"].sum()),
                impulse=int(pre["impulse"].sum()),
            )
        )
        if family == "run":
            for action, loci in (
                ("accepted", y),
                ("long", full),
                ("sustained", high),
                ("level_cut", t.cuts),
            ):
                for start, end in ranges(loci, cut_edges=t.cuts):
                    out["intervals"].append(
                        dict(**header, kind=action, start=start, end=end, frames=end - start)
                    )
        for key, observations in refs.items():
            if key.startswith("test_") or not observations.any():
                continue
            out["references"].append(
                dict(
                    **header,
                    reference=key,
                    frames=int(observations.sum()),
                    kept=int((y & observations).sum()),
                    gain=int((y & ~mask & observations).sum()),
                    long=int((full & observations).sum()),
                    extra=int((full & ~parent & observations).sum()),
                )
            )
    return dict(out)


def raw_summary(pack):
    if len(pack["by_take"]) != len(ARMS) * 21:
        raise ValueError("incomplete stance ablation")
    return dict(
        pack,
        summary=grouped(pack["by_take"], ("family", "arm"), skip=("take",)),
        risks=grouped(pack["references"], ("family", "arm", "reference"), skip=("take",)),
    )
