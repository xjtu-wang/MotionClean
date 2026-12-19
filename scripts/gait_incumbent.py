"""Losses on old clips with every proposed addition disabled.

The same evidence omission as a closure study has a different estimand
here. No original gap can be re-admitted. A rule can only account for the
old samples it removes or the footage those removals shorten.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

if __package__:
    from . import check_gait as g
    from . import check_speed as sp
    from .gait_witnesses import remove_unanchored
else:
    import check_gait as g
    import check_speed as sp
    from gait_witnesses import remove_unanchored


def costs(name, base, tiers, ms, band, cuts, dt):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from motionclean.gait_costs import GROUPS

    rows = g.matching(g.table("run-gait-end/flags"), family="run", group="all")
    controls = {}
    for r in rows:
        mask = controls.setdefault(r["flag"], np.zeros_like(base))
        if r["take"] == name:
            mask[int(r["start"]) : int(r["end"])] = True
    flags = np.stack(list(controls.values()))
    names = list(controls)
    total = flags.sum(axis=0)
    plans = {key: (key,) for key in controls}
    plans.update(GROUPS)
    audit = []
    omissions = []
    for scope in ("original", "symmetric"):
        symmetric = scope == "symmetric"
        initial = tiers["symmetric_base"] if symmetric else base
        witness = tiers["symmetric_no_new"] if symmetric else tiers["no_new"]
        pre = sp.long(initial, cuts, dt)
        x = remove_unanchored(initial & (total == 0), ms["contact"], cuts)
        g.need(np.array_equal(x, witness), "original veto mismatch")
        post = sp.long(x, cuts, dt)
        for a, b in sp.intervals(pre, cuts):
            hot = np.flatnonzero(flags[:, a:b].any(axis=1))
            lost = ~post[a:b]
            direct = ~x[a:b]
            v = band[a:b]
            audit.append(
                dict(
                    take=name,
                    scope=scope,
                    start=a,
                    end=b,
                    frames=b - a,
                    direct=int(direct.sum()),
                    shortened=int((lost & ~direct).sum()),
                    lost=int(lost.sum()),
                    unknown=int((lost & (v < 0)).sum()),
                    below_1_5=int((lost & (v == 0)).sum()),
                    over_2=int((lost & (v >= 2)).sum()),
                    flags="|".join(names[k] for k in hot),
                    authority="review_only",
                )
            )
        for label, keys in plans.items():
            changed = np.zeros_like(total)
            for key in keys:
                if key in controls:
                    changed += controls[key]
            revised = remove_unanchored(initial & (total == changed), ms["contact"], cuts)
            bigger = sp.long(revised, cuts, dt)
            g.need(not (bigger & ~pre).any() and not (post & ~bigger).any(), "non-monotone omission")
            delta = bigger & ~post
            omissions.append(
                dict(
                    take=name,
                    scope=scope,
                    omitted=label,
                    group=int(label in GROUPS),
                    recovered=int(delta.sum()),
                    direct=int((delta & ~x).sum()),
                    indirect=int((delta & x).sum()),
                    over_2=int((delta & (band >= 2)).sum()),
                    authority="review_only",
                )
            )
    return audit, omissions
