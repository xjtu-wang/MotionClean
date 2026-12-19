"""Evaluate archived development choices unaltered on calibration and unpack paired contrasts.

This is retrospective sensitivity analysis. No split is re-fit or ranked here.
No inputs are individual motion records or ratings.
"""

from __future__ import annotations

import argparse
import csv
import io
import math

if __package__:
    from .evidence_tables import EVIDENCE, verified_tables
else:
    from evidence_tables import EVIDENCE, verified_tables

COHORTS = ("development", "calibration")
INPUTS = (
    "quality",
    "faults",
    "quality_paired",
    "proxy_budget",
    "record_controls",
    "scene",
    "scene_paired",
)


def tables():
    base = verified_tables(INPUTS)
    data = {}
    for name in INPUTS:
        with (base / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
            rows = [
                r for r in csv.DictReader(stream) if r.get("fault", "all_injected") == "all_injected"
            ]
        if any(r.get("split", COHORTS[0]) not in COHORTS for r in rows):
            raise ValueError("unexpected split")
        data[name] = rows
    return data


def index(rows, *keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate rows for " + str(keys))
    return result


def difference(row, base, key):
    return round(float(row[key]) - float(base[key]), 7)


def pair_scale(row, name, delta, n):
    # Published deltas are rounded means per injection (A) or per parent (B).
    if n <= 0 or not math.isclose(float(row[name]), delta / n, rel_tol=0, abs_tol=1.1e-7):
        raise ValueError("incompatible denominator for " + name)


def transfer(data):
    """Carry each archived dev choice to calibration, including failures and empty cells."""
    original = index(data["quality"], "split", "method")
    faults = index(data["faults"], "split", "method")
    controls = index(data["record_controls"], "method")
    dev = [r for r in data["proxy_budget"] if r["split"] == "development"]
    index(dev, "center_loss_cap", "review_cap", "family")
    for point in dev:
        arm = point["method"]
        if bool(arm) != (int(point["eligible"]) > 0):
            raise ValueError("missing choice or inconsistent eligibility")
        report = {k: point[k] for k in ("center_loss_cap", "review_cap", "family", "method", "eligible")}
        status = "no_candidate"
        for split in COHORTS:
            fields = dict(
                center_loss=None, review=None, new_hit=None, total=None, unsafe_s=None, excess_s=None
            )
            if arm:
                q = original[split, arm]
                f = faults[split, arm]
                if q["takes"] != f["takes"]:
                    raise ValueError("different budgets and injection cohorts")
                loss = float(q["lost_center_s"]) / float(q["base_center_s"])
                review = float(q["review_s"]) / float(q["source_s"])
                fields.update(
                    center_loss=round(loss, 10),
                    review=round(review, 10),
                    new_hit=int(float(f["new_hit"])),
                    total=int(float(f["event_count"])),
                    unsafe_s=f["unsafe_centers_s"],
                    excess_s=f["excess_lost_centers_s"],
                )
                misses = []
                if loss > float(point["center_loss_cap"]) + 1e-10:
                    misses.append("loss")
                if review > float(point["review_cap"]) + 1e-10:
                    misses.append("review")
                status = "over_" + "_and_".join(misses) if misses else "within"
                if split == "development":
                    if misses:
                        raise ValueError("development choice violates its caps")
                    pair_scale(point, "new_recall", fields["new_hit"], fields["total"])
            report.update({split + "_" + k: v for k, v in fields.items()})
        control = controls[arm,] if arm else {}
        yield dict(
            **report,
            calibration_status=status,
            controls_affected=control.get("affected"),
            controls_n=control.get("cases"),
        )


def reference(method):
    if method.startswith("fusion-"):
        return "fusion"
    if method.startswith("raw-") or method in {"fusion", "raw_adaptive"}:
        return "rawclean"
    return "A1"


def quality_contrasts(data):
    """Unmodified time, injection windows and scripted controls have separate denominators."""
    original = index(data["quality"], "split", "method")
    faults = index(data["faults"], "split", "method")
    controls = index(data["record_controls"], "method")
    pairs = index(data["quality_paired"], "split", "method", "reference")
    for (split, arm), q in original.items():
        if arm == "A1":
            continue
        ref = reference(arm)
        p = pairs[split, arm, ref]
        f = faults[split, arm]
        base = faults[split, ref]
        n = int(float(f["event_count"]))
        if (
            f["event_count"] != base["event_count"]
            or f["takes"] != p["takes"]
            or q["takes"] != p["takes"]
        ):
            raise ValueError("unpaired input")
        row = dict(
            split=split,
            method=arm,
            reference=ref,
            takes=p["takes"],
            injections=n,
            takes_more_matches=p["gains"],
            takes_fewer_matches=p["losses"],
            delta_matches=int(difference(f, base, "matches")),
            delta_prior_hit=int(difference(f, base, "prior_hit")),
        )
        for k in ("new_hit", "strict", "unsafe_centers_s", "excess_lost_centers_s"):
            delta = difference(f, base, k)
            pair_scale(p, k, delta, n)
            row["delta_" + k] = int(delta) if k in ("new_hit", "strict") else delta
            for suffix in ("", "_lo", "_hi"):
                row["mean_" + k + suffix] = p[k + suffix]
        for k in ("lost_center_s", "review_s", "short_s"):
            row["delta_original_" + k] = difference(q, original[split, ref], k)
        parent = controls[ref,]
        control = controls[arm,]
        if parent["cases"] != control["cases"]:
            raise ValueError("unpaired normal controls")
        yield dict(
            **row,
            controls=control["cases"],
            delta_affected=int(control["affected"]) - int(parent["affected"]),
            delta_control_lost_s=difference(parent, control, "center_s"),
        )


def scene_contrasts(data):
    scene = index(data["scene"], "split", "variant")
    for p in data["scene_paired"]:
        split, arm, ref = p["split"], p["method"], p["reference"]
        current, base = scene[split, arm], scene[split, ref]
        if any(current[k] != base[k] for k in ("takes", "eligible_a_s", "source_s", "missing_labels_s")):
            raise ValueError("unpaired scene inputs")
        n = int(p["takes"])
        if current["takes"] != p["takes"]:
            raise ValueError("missing scene pairs")
        row = {
            k: p[k] for k in ("split", "method", "reference", "takes", "more_centers", "fewer_centers")
        }
        for k in ("center_s", "review_s", "unassessed_s", "reject_s", "kept_s", "unknown_in_flat_s"):
            delta = difference(current, base, k)
            row["delta_" + k] = delta
            name = {"kept_s": "flat_s", "reject_s": "rejected_s"}.get(k, k)
            if name not in p:
                continue
            pair_scale(p, name, delta, n)
            if k == "center_s":
                for suffix in ("", "_lo", "_hi"):
                    row["mean_" + name + suffix] = p[name + suffix]
        yield row


def outputs():
    data = tables()
    for name, fn in (
        ("budget_transfer", transfer),
        ("quality_effects", quality_contrasts),
        ("scene_effects", scene_contrasts),
    ):
        entries = list(fn(data))
        buf = io.StringIO(newline="")
        writer = csv.DictWriter(buf, fieldnames=entries[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)
        yield EVIDENCE / (name + ".csv"), buf.getvalue(), len(entries)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    for path, content, count in outputs():
        if args.check:
            if path.read_bytes() != content.encode("utf-8"):
                raise SystemExit("stale " + path.name)
        else:
            path.write_bytes(content.encode("utf-8"))
        print(path.name, count)
