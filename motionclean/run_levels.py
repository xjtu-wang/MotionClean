"""Height-change witnesses for Run review, separate from contact and plane estimation."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .core import ranges
from .scene_scan import _spans
from .shallow_audit import displacement_witnesses, landmarks
from .virtual_foot import foot_ids


def medians(values, supported, width, padding, direction):
    """Median support height in a one-sided interval, excluding its near boundary."""
    if direction not in (-1, 1) or width < 2 or padding < 0:
        raise ValueError("invalid footprint window")
    z = np.asarray(values)
    ok = np.asarray(supported)
    if z.shape != (len(z), 2) or ok.shape != z.shape or ok.dtype.kind != "b":
        raise ValueError("two masked tracks required")
    # Off-grid times and missing landmarks contribute no observations.
    x = np.where(ok & np.isfinite(z), z, np.inf)
    if direction == -1:
        x = x[::-1]
    x = np.pad(x, ((0, width + padding), (0, 0)), constant_values=np.inf)
    x = np.sort(np.lib.stride_tricks.sliding_window_view(x[1 + padding :], width, axis=0), axis=2)
    count = np.isfinite(x).sum(2)
    lo = np.maximum(count - 1, 0) // 2
    index = np.stack([lo, count // 2], axis=2)
    y = np.take_along_axis(x, index, axis=2).mean(2)
    y[count < 2] = np.nan
    return y[::-1] if direction == -1 else y


def switches(z, active, contact, dt, *, window=0.65):
    """Each side contributes at least two slow toe samples both before and after.

    The feet need not be stationary simultaneously. Only use an intact span,
    without knowledge of the ground estimate, candidate gap or the annotated time.
    """
    if not np.isfinite(dt) or dt <= 0 or not np.isfinite(window) or window <= 0:
        raise ValueError("invalid clock or width")
    pad = max(1, round(0.1 / dt))
    width = max(2, round(window / dt))
    left = medians(z, active, width, pad, -1)
    right = medians(z, active, width, pad, 1)
    change = right - left
    hit = (
        (np.abs(change) > 0.020).all(1)
        & (change[:, 0] * change[:, 1] > 0)
        & (np.abs(change[:, 0] - change[:, 1]) < 0.016)
    )
    missing = np.asarray(contact)
    if missing.shape != (len(z),) or missing.dtype.kind != "b":
        raise ValueError("a Boolean contact sequence is required")
    return maximum_filter1d(hit, pad * 2 + 1, mode="constant") & maximum_filter1d(
        ~missing, 3, mode="constant"
    )


def stationary(points, dt):
    """Near-static rigid rise of both ankles and toes, bracketed at the same XY.

    A floor, a moving support and common coordinate drift can all explain this.
    The output only marks the stable high portion and is not a contact label.
    """
    p = np.asarray(points)
    if p.shape != (len(p), 2, 2, 3) or not np.isfinite(dt) or dt <= 0:
        raise ValueError("four landmarks and a valid clock required")
    n = len(p)
    out = np.zeros(n, bool)
    w = max(3, round(0.2 / dt))
    look = max(1, round(1.5 / dt))
    if n < w + 2:
        return out
    shape = p.reshape(n, 12)
    extent = maximum_filter1d(shape, w, axis=0) - minimum_filter1d(shape, w, axis=0)
    inside = np.arange(n)
    stable = (extent.max(1) < 0.004) & (inside >= w // 2) & (inside <= n - w + w // 2)
    for i, j in ranges(stable):
        a, b = i - w // 2, j - 1 + w - w // 2
        center = np.median(p[a:b], axis=0)

        def lower(part):
            diff = center - part
            dz = diff[..., 2]
            xy = np.linalg.norm(diff[..., :2], axis=-1)
            return bool(
                (
                    (dz.min((1, 2)) > 0.010)
                    & (np.ptp(dz, axis=(1, 2)) < 0.008)
                    & (xy.max((1, 2)) < 0.035)
                ).any()
            )

        if lower(p[max(0, a - look) : a]) and lower(p[b : b + look]):
            out[a:b] = True
    return out


def witnesses(m, t):
    """Both timing and step-size hypotheses are applied only as review overlays."""
    spans = list(_spans(t.f))
    slow = displacement_witnesses(m, spans)[20]
    fast = np.zeros_like(t.keep)
    long = np.zeros_like(t.keep)
    still = np.zeros_like(t.keep)
    points = m.xyz[:, landmarks(m)]
    idx = foot_ids(t.f)
    for a, b in spans:
        sl = slice(a, b)
        z = t.f["sites"][sl, idx, 2]
        on = t.f["active"][sl, idx]
        fast[sl] = switches(z, on, t.contact[sl], m.dt)
        long[sl] = switches(z, on, t.contact[sl], m.dt, window=1.2)
        still[sl] = stationary(points[sl], m.dt)
    return dict(
        slow=slow,
        fast=fast,
        combined=slow | fast,
        long=slow | long,
        still=still,
        all=slow | fast | still,
    )
