"""Cross-region changes in local rotations and pelvis-relative displacements."""

from __future__ import annotations

import numpy as np

from .kinematics import REGIONS, landmark_ids, norm
from .quality_scan import rotation_increment

GROUPS = np.r_[REGIONS[1:], REGIONS]
FLOORS = np.r_[np.full(16, 0.0001), np.full(17, np.deg2rad(0.01))]


def pose_channels(m):
    ids = landmark_ids(m)
    xyz = m.xyz[:, ids]
    return xyz[:, 1:] - xyz[:, :1], m.local[:, ids]


def motion_steps(rel, q):
    return np.concatenate((np.diff(rel, axis=0), rotation_increment(q)), axis=1)


def qualifies(votes, minimum=9):
    """Return region and modality quorum. One point cannot count for two regions."""
    regions = sum(votes[:, GROUPS == k].any(1).astype(np.int8) for k in range(5))
    return (
        (votes.sum(1) >= minimum)
        & (regions >= 3)
        & (votes[:, :16].sum(1) >= 2)
        & (votes[:, 16:].sum(1) >= 2)
    )


def _cos(x, y, a, b):
    return np.sum(x * y, axis=2) / np.maximum(a * b, 1e-18)


def survey(rel, q, window=1, skip=0, *, ratio=1.63, direction=0.90):
    """Test every eligible edge simultaneously, optionally skipping d poses for evaluation.

    j denotes the second sample of the edge in the shortened observation.
    Each reference is an average of w one-step vectors outside that edge.
    The scanner always uses skip=0. The exhaustive J1 diagnostic passes d>0.
    """
    steps = motion_steps(rel, q)
    w = window
    j = np.arange(w + 1, len(rel) - w - skip)
    if len(j) == 0:
        return None
    if skip:
        dq = rotation_increment(np.stack((q[j - 1], q[j + skip])))[0]
        x = np.concatenate((rel[j + skip] - rel[j - 1], dq), axis=1)
    else:
        x = steps[j - 1]
    if w == 1:
        left = steps[j - 2]
        right = steps[j + skip]
    else:
        tmp = np.concatenate((np.zeros_like(steps[:1]), np.cumsum(steps, axis=0)))
        left = (tmp[j - 1] - tmp[j - 1 - w]) / w
        right = (tmp[j + skip + w] - tmp[j + skip]) / w
    a, b, c = norm(left), norm(x), norm(right)
    lf = (a > FLOORS) & (_cos(left, x, a, b) > direction)
    rt = (c > FLOORS) & (_cos(right, x, c, b) > direction)
    large = b > ratio * np.maximum(a, c)
    vote = lf & rt & large
    paired = vote & (np.maximum(a, c) <= 1.6 * np.minimum(a, c))
    enough = qualifies(vote)
    # Window support is measured among non-negligible channels on each side.
    L = (lf & (b > ratio * a)).sum(1) / np.maximum(1, (a > FLOORS).sum(1))
    R = (rt & (b > ratio * c)).sum(1) / np.maximum(1, (c > FLOORS).sum(1))
    return dict(
        j=j,
        simple=enough,
        votes=vote.sum(1),
        region_quorum=qualifies(vote, 0),
        strict=qualifies(paired) & (L >= 0.55) & (R >= 0.55),
        support=np.minimum(L, R),
        scaled=np.median(b / np.maximum(np.maximum(a, c), FLOORS), axis=1),
    )


def tempo_run(rel, q, dt):
    """Paired onset and release around a sustained speed change, separated by 60–1500 ms."""
    v = motion_steps(rel, q)
    speed = norm(v)
    a, b = speed[:-1], speed[1:]
    aligned = (_cos(v[:-1], v[1:], a, b) > 0.90) & (np.minimum(a, b) > FLOORS)
    rise = aligned & (b > 1.63 * a)
    fall = aligned & (a > 1.63 * b)
    support = np.maximum(1, (np.minimum(a, b) > FLOORS).sum(1))
    starts = np.flatnonzero(qualifies(rise) & (rise.sum(1) >= 0.35 * support))
    ends = np.flatnonzero(qualifies(fall) & (fall.sum(1) >= 0.35 * support))
    for s in starts:
        for e in ends[(ends > s) & ((ends - s) * dt >= 0.06) & ((ends - s) * dt <= 1.5)]:
            both = rise[s] & fall[e]
            if not qualifies(both[None])[0]:
                continue
            baseline = np.maximum(a[s, both], b[e, both])
            fast = np.median(speed[s + 1 : e + 1, both] / baseline, axis=0)
            if np.median(fast) > 1.3:
                yield (
                    int(s + 2),
                    int(e + 2),
                    float(min(rise[s].sum() / support[s], fall[e].sum() / support[e])),
                )
                break


def noise_probe(m, sigmas=(0.0, 0.01, 0.025, 0.05, 0.1), seeds=(2026, 2027, 2028)):
    """Exhaustive virtual gaps on a single dev take. Noise is injected before FK."""
    from .counterfactual import J1, from_raw

    if m.sha256 != J1 or len(m.time) != 1140 or m.raw is None:
        raise ValueError("requires the original J1 trajectory")
    channels = []
    cursor = 0
    for i, node in enumerate(m.nodes):
        for name in node.channels:
            if i in m.human and "Estimated" not in node.name and name.endswith("rotation"):
                channels.append(cursor)
            cursor += 1
    if len(channels) != 72:
        raise ValueError("unexpected rotation layout")
    result = []
    for sigma in sigmas:
        for seed in seeds if sigma else seeds[:1]:
            x = m.raw.copy()
            x[:, channels] += np.random.default_rng(seed).normal(0, sigma, (len(x), len(channels)))
            rel, q = pose_channels(from_raw(m, x))
            unchanged = {}
            for skip in (0, 1, 3, 6):
                for w in (1, 3, 5):
                    row = survey(rel, q, w, skip)
                    if not skip:
                        unchanged[w] = row
                    common = (row["j"] >= 6) & (row["j"] < len(rel) - skip - 5)
                    clean = unchanged[w]["simple"][: len(common)]
                    result.append(
                        dict(
                            skip=skip,
                            seed=seed,
                            sigma_deg=sigma,
                            channels=len(channels),
                            window=w,
                            n=len(row["j"]),
                            common_n=common.sum(),
                            simple=row["simple"].sum(),
                            simple_common=row["simple"][common].sum(),
                            prior_same_location=(clean & common).sum(),
                            simple_added=(common & row["simple"] & ~clean).sum(),
                            strict=row["strict"].sum(),
                            strict_common=row["strict"][common].sum(),
                            three_locations=row["j"][
                                row["simple"] & np.isin(row["j"], [280, 450, 570])
                            ].tolist(),
                        )
                    )
    return result


def rate_probe(m):
    """Same pre-gap source time and 4 source periods lost. Decimation only."""
    rel, q = pose_channels(m)
    positions = np.arange(40, 1090, 4)
    out = []
    for stride in (1, 2, 4):
        for count in (0, 4 // stride):
            r = survey(rel[::stride], q[::stride], skip=count)
            j = np.searchsorted(r["j"], positions // stride + 1)
            out.append(
                dict(
                    stride=stride,
                    dt=m.dt * stride,
                    skip_s=count * stride * m.dt,
                    n=len(j),
                    simple=r["simple"][j].sum(),
                    strict=r["strict"][j].sum(),
                )
            )
    return out


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .core import write
    from .counterfactual import J1
    from .inventory import environment, frozen, load_source

    cli = argparse.ArgumentParser()
    for a in ("run", "root", "out"):
        cli.add_argument(a, type=Path)
    args = cli.parse_args()
    meta = next(r for r in frozen(args.run) if r["sha256"] == J1 and r["split"] == "development")
    write(
        args.out,
        dict(
            environment=environment(),
            sha256=J1,
            scope="single_take_development_only",
            probes=noise_probe(load_source(args.root, meta)),
            decimation=rate_probe(load_source(args.root, meta)),
        ),
    )
