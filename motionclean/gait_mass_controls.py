"""A force and a fixed body-model error can yield the same measured motion.

At each clearance interval correct only the interior root translations.
Known support poses and flight endpoints stay bitwise identical. A complete
recording with a different mass distribution can also be interpreted as a
reference-mass body exposed to a periodic external load. Store one set of
measurements for both interpretations. No true model enters the selector.
"""

from __future__ import annotations

from itertools import product

import numpy as np

from .core import ranges
from .gait_clearance import evaluate as pair_height
from .gait_controls import sequence
from .gait_dynamics import MODELS, norm, required
from .gait_levels import fresh
from .gait_pivot import compare
from .gait_resolution import Closures, combined
from .gait_rim import apply, axes
from .gait_sequence import point_flags
from .gait_tilt import review
from .gait_transition import decide, without_anchors
from .lafan_report import grouped
from .run_gait_report import long_mask
from .scene_controls import _motion
from .segment_model import prior_inputs, segment_geometry

ARMS = ("original", "joint_strict", "any_prior", "opposite_half", "both_halves", "disable_horizontal")
FIELDS = ("fps", "stride", "airtime", "speed", "model", "scope")


def physical_track(m, model):
    body = segment_geometry(m, slice(None))
    points, masses, _ = prior_inputs(body, model)
    return np.einsum("ijk,j->ik", points, masses / masses.sum())


def trials():
    for stride, airtime, v in product((8, 9, 10), (4, 5), (2.1, 2.4, 2.7, 2.9, 3.1)):
        for model in MODELS:
            yield 30, stride, airtime, v, model, "all"
            if model != "reference":
                yield 30, stride, airtime, v, model, "one"
    for hz, stride, v in product((60, 120), (8, 10), (2.1, 2.7, 3.1)):
        for model in ("reference", "mass_a", "mass_b", "centers", "combined"):
            yield hz, stride, 4, v, model, "all"
            if model != "reference":
                yield hz, stride, 4, v, model, "one"


def reconstruct(spec):
    fps, stride, airtime, speed, model, scope = spec
    if model not in MODELS or scope not in ("all", "one"):
        raise ValueError("invalid intervention")
    c = sequence(
        "gravity", fps=fps, stride=stride, airtime=airtime, speed=speed, clearance=0.14, com_height=0.84
    )
    m = c.motion
    delta = physical_track(m, "reference") - physical_track(m, model)
    flight = (c.phase > 1e-6) & (c.phase < 1 - 1e-6)
    raw = m.raw.copy()
    whole = np.zeros_like(flight)
    edits = whole.copy()
    for a, b in ranges(flight):
        if a == 0 or b == len(flight):
            continue
        whole[a:b] = True
        if scope == "all" or (c.step[a] == 5):
            shift = delta[a:b] - np.linspace(delta[a - 1], delta[b], b - a + 2)[1:-1]
            raw[a:b, :3] += shift
            edits[a:b] = True
    if not (edits & c.air).any() or not np.all(whole[c.air]):
        raise ValueError("no test arc")
    y = _motion(m, m.nodes, raw, fps)
    np.testing.assert_array_equal(m.xyz[~edits], y.xyz[~edits])
    offset = raw[:, :3] - m.raw[:, :3]
    np.testing.assert_allclose(
        y.xyz[:, m.human] - m.xyz[:, m.human],
        np.broadcast_to(offset[:, None], m.xyz[:, m.human].shape),
        atol=1e-10,
        rtol=0,
    )
    ground = np.minimum(c.heel[:, :, 1], c.toe[:, :, 1]).min(1) + offset[:, 2]
    if (ground < -1e-8).any() or (ground[whole] <= 1e-7).any():
        raise AssertionError("unsupported or penetrating step")
    q = required(physical_track(y, model), m.dt)
    qr = required(physical_track(y, "reference"), m.dt)
    # The shifted arc obeys gravity at its interior for this one model.
    if norm(q[edits[1:-1]]).max() > 1e-7:
        raise AssertionError("incorrect generating centroid")
    ix = ~flight[1:-1]
    support = q[ix]
    normal = support[:, 2]
    ok = (normal >= -1e-6) & (normal <= 4.000001) & (norm(support[:, :2]) <= 0.6 * normal + 1e-6)
    ref = norm(qr[c.air[1:-1]])
    ref_ground = qr[ix]
    rz = ref_ground[:, 2]
    ref_ok = (rz >= -1e-6) & (rz <= 4.000001) & (norm(ref_ground[:, :2]) <= 0.6 * rz + 1e-6)
    valid = scope == "all" and ok.all()
    return (
        y,
        whole,
        c.air,
        dict(
            positions=int(len(whole)),
            complete_samples=int(whole.sum()),
            support_checks=int(ix.sum()),
            infeasible=int((~ok).sum()),
            reference_bad=int((~ref_ok).sum()),
            positive=int(valid),
            span_um=round(1e6 * norm(offset).max()),
            ref_peak_ppm=round(1e6 * ref.max()),
            disguised_load=int(ref.max() > 0.14),
            target_n=int(c.air.sum()),
        ),
    )


def detect(m, *, scene_probe=None):
    t, s, d = fresh(m, scene_probe=scene_probe)
    obs = axes(m)
    decide(t, s, d, obs.offset)
    apply(t, s, d, obs)
    review(t, s, d, obs)
    compare(t, s, d, obs)
    pair_height(t, s, d, joint=True)
    return t, s, d


def choices(t, tracks, *, floor=0.003):
    """Leave the opposite chronological half out of each fit.

    A complete exchange is the minimum unit of explanation. Require both
    boundary samples and no cut. The global arm requires agreement between
    two disjoint sets, and still has no ability to measure external force.
    """
    n = len(t.keep)
    valid = t.f["valid"] & (t.f["quality"] == 0) & np.isfinite(tracks).all((0, 2))
    high = valid & np.isfinite(t.z).all(1) & ~t.contact & (t.low > floor)
    selected = np.zeros((3, n), bool)
    spans = []
    for a, b in ranges(high, cut_edges=t.cuts):
        if b - a < 2 or a == 0 or b >= n or not (valid[a - 1] and valid[b]) or t.cuts[a] or t.cuts[b]:
            continue
        force = norm(required(tracks[:, a - 1 : b + 1], t.f["dt"]))
        half = 0 if b < n // 2 else 1 if a > n // 2 else -1
        spans.append((a, b, half, force.max(axis=1)))
    fitted = []
    for side in (0, 1):
        samples = [q for _, _, j, q in spans if j == side]
        k = 0
        if len(samples) >= 3:
            loss = np.mean(np.minimum(samples, 0.50), axis=0)
            pick = int(np.argmin(loss))
            if loss[pick] + 0.01 < 0.8 * loss[0]:
                k = pick
        fitted.append(k)
    explained = 0
    for a, b, side, q in spans:
        selected[0, a:b] = q.min() <= 0.14
        explained += int(selected[0, a])
        if side >= 0:
            selected[1, a:b] = q[fitted[1 - side]] <= 0.14
            selected[2, a:b] = fitted[0] == fitted[1] and q[fitted[0]] <= 0.14
    return selected, dict(
        first=MODELS[fitted[0]], second=MODELS[fitted[1]], available=len(spans), possible=explained
    )


def variants(t, s, d, tracks, *, floor=0.003, record=False):
    original = d.masks["joint_strict"]
    pre, late = d.diagnostic["joint_strict"]
    signals = point_flags(t)
    tags = ("spin", "bias")
    for k in tags:
        np.testing.assert_array_equal(pre[k], signals[k])
    selected, meta = choices(t, tracks, floor=floor)
    close = Closures(s.masks["base"], t.cuts)
    masks = {"original": s.masks["base"], "joint_strict": original}
    for name, active in zip(ARMS[2:], (*selected, np.ones_like(t.keep, bool)), strict=True):
        flags = dict(pre)
        for k in tags:
            flags[k] = signals[k] & ~active
        y = close(combined(flags, len(active)), combined(late, len(active)))
        off = without_anchors(t, y)
        masks[name] = y & ~off
        if record:
            d.masks[name] = masks[name]
            d.diagnostic[name] = (dict(flags, unanchored=flags["unanchored"] | off), dict(late))
        if (original & ~masks[name]).any():
            raise AssertionError("non-monotone explanation")
    return masks, meta


def measure(spec):
    m, whole, target, stats = reconstruct(spec)
    t, s, d = detect(m)
    masks, meta = variants(t, s, d, d.scores["tracks"])
    row = dict(zip(FIELDS, spec, strict=True))
    base = long_mask(masks["joint_strict"], t.cuts, m.dt)
    cases = []
    for name, y in masks.items():
        long = long_mask(y, t.cuts, m.dt)
        cases.append(
            dict(
                **row,
                arm=name,
                **meta,
                **stats,
                cases=1,
                quality=int((t.f["quality"] != 0).sum()),
                cuts=int(t.cuts[1:].sum()),
                kept=int(y.sum()),
                long=int(long.sum()),
                has_long=int(long.any()),
                free_long=int(long[whole].sum()),
                gained_long=int((long & ~base).sum()),
                case_long=int(long[target].all()),
                case_kept=int(y[target].sum()),
                revision=int(long[target].all() and not base[target].all()),
                spin=int(d.diagnostic["joint_strict"][0]["spin"].any()),
                bias=int(d.diagnostic["joint_strict"][0]["bias"].any()),
            )
        )
    return dict(cases=cases)


def summarize(rows):
    skip = (*FIELDS, "span_um", "ref_peak_ppm", "first", "second")
    items = list(trials())
    if len(rows) != len(ARMS) * len(items):
        raise ValueError("missing mass cases")
    for i, spec in enumerate(items):
        for row, arm in zip(rows[i * len(ARMS) : (i + 1) * len(ARMS)], ARMS, strict=True):
            if tuple(row[k] for k in FIELDS) != spec or arm != row["arm"]:
                raise ValueError("unpaired observations")
    return dict(
        cases=rows,
        summary=grouped(rows, ("fps", "scope", "model", "arm"), skip=skip),
        qualified=grouped(rows, ("fps", "scope", "positive", "disguised_load", "arm"), skip=skip),
        speeds=grouped(rows, ("fps", "scope", "speed", "arm"), skip=skip),
    )
