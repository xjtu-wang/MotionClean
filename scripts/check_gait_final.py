"""Cross-check review combinations and ballistic bounds with independent algorithms."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

if __package__:
    from . import check_gait as g
    from . import check_register as reg
    from . import check_speed as sp
else:
    import check_gait as g
    import check_register as reg
    import check_speed as sp


def ledger(key):
    return g.table("run-gait-final/" + key)


def optimal(joint, masks):
    rows = ledger("joins")
    frontier = ledger("frontier")
    spans = g.matching(ledger("clips"), scope="mixed", long=1)
    g.need(len(spans) == 82 and len(rows) == 449, "wrong main population")
    need = g.need
    certified = set()
    for r in rows:
        if int(r["complete_evidence"]):
            certified.add(r["id"])
    need(len(certified) == 84, "wrong strict population")
    options = sorted(set(r["policy"] for r in frontier))
    need(len(options) == 6, "policy count")
    for opt in options:
        enabled = set()
        for r in rows:
            if not int(r["long"]) or r["id"] in certified:
                continue
            if opt != "any_review" and r["start_cycle"] == "":
                continue
            if opt in ("local_support", "without_peak") and int(r["rejected"]) > 0:
                continue
            if opt == "without_peak" and int(r["strong"]) > 0:
                continue
            if opt in ("local_clear", "assigned_clear") and r["frames"] != r[opt]:
                continue
            enabled.add(r["id"])
        items = g.matching(frontier, policy=opt)
        need(len(items) == len(enabled) + 1, "incomplete budget")
        blocks = []

        def score(picks):
            value = 0
            checks = set()
            for r in spans:
                name = r["take"]
                a, b = int(r["start"]), int(r["end"])
                slots = sorted(
                    (int(q["start"]), int(q["end"]), q["id"])
                    for q in by_name[name]
                    if a <= int(q["start"]) < b and q["id"] not in certified
                )
                k = a
                prior = 0
                for i, j, key in slots:
                    if picks is None:
                        blocks.append((i - k, prior))
                        prior = j - i if key in enabled else 0
                    elif key in picks:
                        checks.add(key)
                        continue
                    if i - k >= 61 and masks[name]["contact"][k:i].any():
                        value += i - k
                    k = j
                if picks is None:
                    blocks.append((b - k, prior))
                if b - k >= 61 and masks[name]["contact"][k:b].any():
                    value += b - k
            if picks is not None:
                need(checks == picks, "unreachable selected ids")
            return value

        by_name = {name: g.matching(rows, take=name) for name in joint}
        need(score(None) == 9318, "strict total")
        answers = reg.score(blocks, len(enabled))
        for i, r in enumerate(items):
            picks = set(filter(None, r["checks"].split("|")))
            need(len(picks) == i and picks <= enabled, "ineligible priority")
            need(score(picks) == answers[i] == int(r["frames"]), "priority score")
        k = next(i for i, v in enumerate(answers) if v >= min(10019, answers[-1]))
        need([i for i, r in enumerate(items) if int(r["picked"])] == [k], "selected budget")
        chosen = g.matching(ledger("targets"), policy=opt)
        need({r["id"] for r in chosen} == set(items[k]["checks"].split("|")), "incorrect target list")
    return len(frontier)


def audit(rows, archive, runs, joint):
    sys.path.insert(0, str(g.ROOT.parents[1]))
    from motionclean.dynamics import G
    from motionclean.gait_dynamics import mass_tracks
    from motionclean.inventory import load_arrays
    from motionclean.lafan import load, members
    from motionclean.run_flight import trace

    checked = 0
    for name in g.TAKES:
        m, _ = load(archive, members(archive)[name])
        t = trace(m, load_arrays(runs / "bridge-r1" / "masks" / (name + ".npz")))
        z = mass_tracks(m, t)[:, :, 2]
        valid = t.f["valid"] & (t.f["quality"] == 0) & ~t.contact & np.isfinite(z).all(0)
        seen = valid & np.isfinite(t.z).all(1)
        masks = dict(
            vacant=valid,
            nominal3=seen & (t.low > 0.003),
            all3=seen & (t.low_min > 0.003),
            all10=seen & (t.low_min > 0.010),
        )
        cuts = joint[name][1]
        g.need(cuts - {0} == set(np.flatnonzero(t.cuts)) - {0}, "source cuts")
        # Remove gravity with a local time origin. Explicitly enumerate triples
        # by their three absolute source indices, not by middle-column arrays.
        for r in g.matching(rows, take=name):
            a, b, u, v = (int(r[k]) for k in ("left", "right", "start", "end"))
            support = masks[r["arm"]]
            ok = support.copy()
            ok[:a] = False
            ok[b:] = False
            best = np.zeros(2)
            centers = set()
            for x, y in sp.intervals(ok, cuts):
                if not (x + 1 < v and y - 1 > u):
                    continue
                f = z[:, x:y] + 0.5 * G * (m.dt * np.arange(y - x)) ** 2
                for i, j, k in combinations(range(x, y), 3):
                    if not u <= j < v:
                        continue
                    centers.add(j)
                    h = (j - i) / (k - i)
                    e = (f[:, j - x] - (f[:, i - x] * (1 - h) + h * f[:, k - x])) * 0.5
                    best[0] = max(best[0], abs(e[0]))
                    best[1] = max(best[1], min(e), -max(e))
            g.need(len(centers) == int(r["centers"]), "center count")
            for label, val in zip(("reference", "common"), best, strict=True):
                reported = r[label + "_nm"]
                if not centers:
                    g.need(not reported, "no stencil")
                    continue
                i, j, k = (int(r[label + "_" + x]) for x in "ijk")
                g.need(
                    a <= i < j < k < b
                    and u <= j < v
                    and ok[i : k + 1].all()
                    and not any(i < c <= k for c in cuts),
                    "invalid extremum",
                )
                # Independently validate the actual reported triple, including ties.
                v0 = (z[:, j] - z[:, i]) / (j - i)
                v1 = (z[:, k] - z[:, j]) / (k - j)
                e = (v1 - v0 + G * (k - i) * 0.5 * m.dt**2) * (0.5 * (k - j) * (j - i) / (k - i))
                raw = abs(e[0]) if label == "reference" else max(0, min(e), -max(e))
                g.need(abs(raw - val) < 1e-9 and abs(int(reported) - 1e9 * val) <= 1.01, "gravity chord")
            checked += 1
    return checked


def proof(archive=None, runs=None):
    joint = g.decode()
    _, masks = reg.source_masks(joint)
    g.provenance("run-gait-ballistic")
    records = g.table("run-gait-ballistic/spans")
    ref = g.table("run-gait-ballistic/summary")
    need = g.need
    need(len(records) == 3036 and len(ref) == 20, "gravity cells")
    scopes = {}
    for key, idx, group in (("candidate", "mixed", "clips"), ("sustained", "sustained", "clips")):
        scopes[key] = {
            (r["take"], r["start"], r["end"]) for r in g.matching(ledger(group), scope=idx, long=1)
        }
    scopes["gap"] = {
        (r["take"], r["start"], r["end"]) for r in g.matching(reg.fetch("requests"), scope="sustained")
    }
    for mode in ("original", "bout"):
        scopes[mode] = set()
        for take in g.TAKES:
            labels, cut = joint[take]
            y = masks[take]["fast"] if mode == "bout" else np.frombuffer(labels["CJH"], np.uint8) > 0
            scopes[mode].update((take, str(a), str(b)) for a, b in sp.intervals(y, cut) if b - a >= 61)
    for r in ref:
        s = r["scope"]
        group = g.matching(records, scope=s, arm=r["arm"])
        need({(p["take"], p["start"], p["end"]) for p in group} == scopes[s], "mismatched source mask")
        need(len(group) == int(r["segments"]) == len(scopes[s]), "missing or repeated test")
        need(
            sum(int(x["common_nm"] or 0) > 3000000 for x in group) == int(r["common_over3"]), "over 3 mm"
        )
    return dict(
        budgets=optimal(joint, masks),
        conditional_gravity=len(records),
        reimported=audit(records, archive, runs, joint) if archive else 0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path)
    p.add_argument("--runs", type=Path)
    args = p.parse_args()
    if bool(args.archive) != bool(args.runs):
        p.error("pass archive and runs together")
    print(json.dumps(proof(**vars(args)), indent=2))
