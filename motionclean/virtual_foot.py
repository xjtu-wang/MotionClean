"""Counterfactual contact geometry for audits only. Never mutate source sites or heights."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.ndimage import maximum_filter1d

from .core import ranges
from .geometry import contact_events, velocity

SIDES = ("Left", "Right")
MODELS = tuple(product((0.02, 0.04, 0.06), (-0.02, 0.0, 0.02)))
NOMINAL = MODELS.index((0.04, 0.0))


@dataclass(frozen=True)
class Heel:
    xyz: np.ndarray  # time x side x model x XYZ, before projection
    active: np.ndarray  # low speed and dwell/length check only
    velocity: np.ndarray
    on: np.ndarray  # includes the candidate plane tolerance
    visible: np.ndarray
    offset: np.ndarray  # signed distance of nominal heel from the assumed plane
    anchor: np.ndarray  # continuous heel episode has a same-side, slow toe witness
    anchored_past: np.ndarray
    screened: np.ndarray  # tightly screened proposal only; still not a load measurement

    def summary(self):
        return dict(
            heel=self.on[:, :, NOMINAL].any(1),
            heel_any=self.on.any((1, 2)),
            heel_all=self.on.any(1).all(1),
            heel_tight=(self.active[:, :, NOMINAL] & (np.abs(self.offset) <= 0.02)).any(1),
            heel_calibrated=self.visible.any(1),
        )


def foot_ids(f):
    ids = []
    for side in SIDES:
        hits = np.flatnonzero((f["sides"] == side) & (f["kinds"] == "foot"))
        if len(hits) != 1:
            raise ValueError("require one original toe per side")
        ids.append(hits[0])
    return np.array(ids)


def rolling_anchor(mask, toe, radius, cut_edges):
    """A witness must share both a continuous heel episode and a source span."""
    anchor, prev = np.zeros((2, len(mask)), bool)
    for a, b in ranges(mask, cut_edges=cut_edges):
        local = toe[a:b].astype(np.uint8)
        anchor[a:b] = maximum_filter1d(local, 2 * radius + 1, mode="constant") > 0
        prev[a:b] = maximum_filter1d(local, radius + 1, origin=radius // 2, mode="constant") > 0
    return anchor, prev


def estimate_heels(m, f, cfg, models=MODELS, *, hold=False, calibration="all"):
    """Fit an ankle-local vertical axis, height and toe direction within each intact span."""
    if calibration not in ("all", "first", "second"):
        raise ValueError("unknown calibration partition")
    n = len(m.frames)
    shape = (n, 2, len(models))
    visible = np.zeros((n, 2), bool)
    v = np.full((*shape, 3), np.nan)
    xyz = np.full_like(v, np.nan)
    active = np.zeros(shape, bool)
    for leg, side in enumerate(SIDES):
        ankle = side + ("Foot" if side + "Foot" in m.names else "Ankle")
        k = m.names.index(ankle)
        if hold:
            toe = m.names.index(side + "SoleToe_Estimated")
        elif side + "ToeBase" in m.names:
            toe = m.names.index(side + "ToeBase")
            if not np.allclose(
                m.xyz[:, toe], m.xyz[:, m.names.index(side + "ToeBase_tip")], equal_nan=True
            ):
                raise ValueError("this ablation assumes one toe endpoint")
        else:
            toe = m.names.index(side + "Ankle_tip")
        for a, b in m.pieces(f["span"] >= 0, f["cut_edges"]):
            if b - a < 10:
                continue
            sl = slice(a, b)
            if not (f["span"][sl] == f["span"][a]).all():
                raise ValueError("span boundary not represented")
            r = m.world[sl, k]
            p = m.xyz[sl, k]
            tip = m.xyz[sl, toe]
            height = p[:, 2] - tip[:, 2]
            floor = f["plane"][sl]
            vel = velocity(m.xyz[sl][:, [k, toe]], m.time[sl])
            slow = np.linalg.norm(vel, axis=2).max(1) < 0.12
            ok = slow & (np.abs(tip[:, 2] - floor) < 0.025) & (height > 0.045) & (height < 0.105)
            if calibration == "first":
                ok[len(ok) // 2 :] = False
            elif calibration == "second":
                ok[: len(ok) // 2] = False
            if ok.sum() < 10:
                continue
            up = np.median(r[ok, 2, :], axis=0)
            norm = np.linalg.norm(up)
            if norm < 1e-6:
                continue
            up /= norm
            front = np.median(np.einsum("ni,nij->nj", tip[ok] - p[ok], r[ok]), axis=0)
            front -= up * (up @ front)
            if np.linalg.norm(front) < 1e-6:
                continue
            front /= np.linalg.norm(front)
            h = float(np.median(height[ok]))
            offsets = np.array([-(h + delta) * up - back * front for back, delta in models])
            pts = p[:, None, :] + np.einsum("tij,kj->tki", r, offsets)
            count = len(models)
            v[sl, leg] = velocity(pts, m.time[sl])
            _, moving, _ = contact_events(
                pts,
                [side + "Heel"] * count,
                ["foot"] * count,
                [side] * count,
                m.time[sl],
                m.frames[sl],
                cfg.speed_limit,
                cfg.min_contact_s,
                vectors=v[sl, leg],
            )
            active[sl, leg] = moving
            xyz[sl, leg] = pts
            visible[sl, leg] = True
    on = active & (np.abs(xyz[:, :, :, 2] - f["plane"][:, None, None]) <= cfg.tolerance)
    return xyz, active, v, on, visible


def heels(m, f, cfg, *, calibration="all"):
    xyz, active, v, on, visible = estimate_heels(m, f, cfg, calibration=calibration)
    offset = xyz[:, :, NOMINAL, 2] - f["plane"][:, None]
    tight = active[:, :, NOMINAL] & (abs(offset) <= 0.020)
    anchor = np.zeros_like(visible)
    past = anchor.copy()
    if "sides" in f:
        for leg, k in enumerate(foot_ids(f)):
            toe = f["active"][:, k] & (np.abs(f["sites"][:, k, 2] - f["plane"]) <= 0.025)
            cuts = f["cut_edges"] | ~m.clock_valid | np.r_[False, np.diff(f["span"]) != 0]
            # An apparent contact must not bridge a change of height.
            cuts[1:] |= ~np.isclose(f["plane"][1:], f["plane"][:-1], rtol=0, atol=1e-9, equal_nan=True)
            anchor[:, leg], past[:, leg] = rolling_anchor(tight[:, leg], toe, round(0.2 / m.dt), cuts)
    screened = anchor & on.all(2) & (abs(offset) <= 0.005)
    return Heel(xyz, active, v, on, visible, offset, anchor, past, screened)


def augment(f, heel, *, model=NOMINAL, screened=False, tolerance=None):
    """Build a new site cache. Terrain votes, policies, COM and quality are not refitted."""
    xyz = heel.xyz[:, :, model]
    active = heel.active[:, :, model].copy()
    if screened:
        if model != NOMINAL:
            raise ValueError("screening defined for reference heel only")
        active &= heel.screened
    if tolerance is not None:
        active &= np.abs(xyz[:, :, 2] - f["plane"][:, None]) <= tolerance
    vectors = heel.velocity[:, :, model]
    return dict(
        f,
        sites=np.concatenate((f["sites"], xyz), axis=1),
        active=np.concatenate((f["active"], active), axis=1),
        site_velocity=np.concatenate((f["site_velocity"], vectors), axis=1),
        speed=np.concatenate((f["speed"], np.linalg.norm(vectors, axis=2)), axis=1),
        names=np.append(f["names"], ["Left_virtual_heel", "Right_virtual_heel"]),
        kinds=np.append(f["kinds"], ["foot", "foot"]),
        sides=np.append(f["sides"], list(SIDES)),
    )


def support_points(f, grounded, width=0.0):
    """Optional pressure-width sensitivity, only for a grounded toe AND heel on that side."""
    pts = f["sites"].copy()
    pts[:, :, 2] = f["plane"][:, None]
    if width == 0:
        return pts, grounded
    if width < 0 or not np.isfinite(width) or not str(f["names"][-1]).endswith("_virtual_heel"):
        raise ValueError("width requires augmented foot")
    # Additional points are part of an explicitly assumed *horizontal*
    # patch. They never create new grounded frames by themselves.
    out, live = [pts], [grounded]
    for leg, side in enumerate(SIDES):
        k = np.flatnonzero((f["sides"][:-2] == side) & (f["kinds"][:-2] == "foot"))
        if len(k) != 1:
            raise ValueError("unpaired toe")
        toe, heel = int(k[0]), len(f["names"]) - 2 + leg
        forward = pts[:, toe, :2] - pts[:, heel, :2]
        length = np.linalg.norm(forward, axis=1)
        ok = grounded[:, toe] & grounded[:, heel] & (length > 0.08)
        normal = np.zeros((len(length), 3))
        normal[ok, :2] = forward[ok][:, [1, 0]] * [-1, 1] * (width / 2) / length[ok, None]
        for a in (toe, heel):
            out.append(np.stack((pts[:, a] + normal, pts[:, a] - normal), axis=1))
            live.append(np.column_stack((ok, ok)))
    return np.concatenate(out, axis=1), np.concatenate(live, axis=1)
