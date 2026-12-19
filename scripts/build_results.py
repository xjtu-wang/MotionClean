"""Build the self-contained comparison page from checksummed, aggregate-only CSV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json

if __package__:
    from .audit_choices import outputs
    from .evidence_tables import EVIDENCE, ROOT, verified_tables
else:
    from audit_choices import outputs
    from evidence_tables import EVIDENCE, ROOT, verified_tables

TEMPLATE = ROOT / "scripts" / "results.html"
OUTPUT = EVIDENCE / "index.html"
FIELDS = {
    "faults": "split method fault event_count matches new_hit strict required_blocked_s unsafe_centers_s excess_lost_centers_s",
    "quality": "split method source_s review_s short_s lost_center_s alerts_proxy_h",
    "quality_paired": "split method reference fault new_hit new_hit_lo new_hit_hi",
    "record_controls": "method affected cases",
    "scene": "split variant source_s kept_s review_s unassessed_s reject_s center_s unknown_in_flat_s",
    "scene_paired": "split method reference center_s center_s_lo center_s_hi",
    "fast": "split arm fast_s fast_center_s center_events events",
    "assets": "split observation arm takes gained_n gained_center_in_original_core gained_window_touches_original_core",
    "coverage": "split view metric part spatial_coverage mass_coverage overlap",
    "family": "split family known tail reference_parents selected_parents reference_s selected_s",
    "sampling": "budget_s method metric part spatial_coverage mass_coverage overlap",
}
TEXT = set(
    "split method fault reference variant view metric part family arm observation calibration_status group".split()
)


def include(table, row):
    if table == "quality_paired":
        return row["method"] == "fusion" and row["reference"] in ("rawclean", "A1")
    if table == "scene_paired":
        return row["method"] == "fusion" and row["reference"] == "G+D+V"
    if table == "coverage":
        return (
            row["reference"] == "center"
            and row["weight"] == "seconds"
            and (
                row["metric"] == "position"
                and row["bins"] == "64"
                or row["metric"] in {"phase", "transition", "family", "tail_family"}
            )
        )
    if table == "sampling":
        return row["weight"] == "seconds" and (
            row["metric"] == "position"
            and row["bins"] == "64"
            or row["metric"] in {"transition", "tail_family"}
        )
    if table == "family":
        return row["view"] == "joint_centers"
    if table == "assets":
        return row["arm"] == "default" and row["observation"] == "masked"
    return True


def value(k, v):
    if v in ("", None):
        return None
    if k in TEXT:
        return v
    x = float(v)
    return int(x) if x.is_integer() else x


def decisions(p):
    # Join the independent threshold run to the exact archived A experiment.
    root = EVIDENCE / "thresholds"
    info = json.loads((root / "summary.json").read_text())
    if (
        info["freeze_sha256"] != p["freeze_sha256"]
        or info["input_sha256"] != p["studies"]["a-v3"]["sha256"]
        or info["test_inputs_opened"]
        or info["authority"] != "diagnostic"
        or info["independent_labels"]
        or info["splits"] != {k: p["partitions"][k] for k in ("development", "calibration")}
    ):
        raise ValueError("incompatible calibration experiment")
    for name in ("thresholds.csv", "normal_controls.csv"):
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != info["output_sha256"][name]:
            raise ValueError("changed threshold output")
    for path, generated, _ in outputs():
        if (EVIDENCE / path.name).read_bytes() != generated.encode("utf8"):
            raise ValueError("stale comparison: " + path.name)
    data = {}
    for table, path, fields in (
        (
            "choices",
            EVIDENCE / "budget_transfer.csv",
            "center_loss_cap review_cap family method eligible calibration_status development_new_hit development_total calibration_new_hit calibration_total calibration_center_loss calibration_review controls_affected controls_n",
        ),
        (
            "thresholds",
            root / "thresholds.csv",
            "split group takes method injections new_hit strict unsafe_s excess_s same_as_A2 new_hit_vs_A2_delta new_hit_vs_A2_lo new_hit_vs_A2_hi",
        ),
        ("fixed_controls", root / "normal_controls.csv", "method affected"),
    ):
        names = fields.split()
        with path.open(encoding="utf-8") as stream:
            data[table] = [names] + [
                [value(k, r[k]) for k in names]
                for r in csv.DictReader(stream)
                if r.get("stratum", "all") in ("all", "rate")
            ]
    return data


def page():
    tables = verified_tables(FIELDS, EVIDENCE)
    data = {}
    for name, fields in FIELDS.items():
        columns = fields.split()
        with (tables / (name + ".csv")).open(encoding="utf-8") as stream:
            data[name] = [columns] + [
                [value(k, r[k]) for k in columns] for r in csv.DictReader(stream) if include(name, r)
            ]
    p = json.loads((tables / "provenance.json").read_text())
    r = json.loads((EVIDENCE / "source_replay.json").read_text())
    if (
        r["status"] != "passed"
        or r["source_freeze"] != p["freeze_sha256"]
        or set(r["scans"]) != {"fusion", "pairedA1"}
        or set(r["results"]) != set(r["scans"])
        or not all(sha == p["scans"][tag]["sha256"] for tag, sha in r["scans"].items())
        or r["takes"] != p["recordings"]
        or r["approved_training_seconds"] != 0
        or r["frames"] != p["frames"]
        or any(scan["differences"] for scan in r["results"].values())
        or r["labels_opened"]
        or p["independent_labels"]
        or p["training_launched"]
        or p["authority"] != "review"
    ):
        raise ValueError("review evidence no longer matches")
    data.update(decisions(p))
    content = {
        "tables": data,
        "meta": {
            k: p[k]
            for k in (
                "recordings",
                "seconds",
                "partitions",
                "frames",
                "views",
                "packages",
                "review",
                "freeze_sha256",
            )
        },
        "centers": r["results"]["fusion"]["centers"]["flat_candidate"],
        "counts": [len(p["tables"]), sum(p["tables"].values())],
    }
    raw = json.dumps(content, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    # Even an untrusted table cell cannot close the JSON script element.
    raw = raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = TEMPLATE.read_text()
    if template.count("<!--EVIDENCE-->") != 1:
        raise ValueError("invalid template")
    return template.replace("<!--EVIDENCE-->", raw)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload = page()
    if args.check:
        if OUTPUT.read_text() != payload:
            raise SystemExit("rebuild with python scripts/build_results.py")
    else:
        OUTPUT.write_text(payload, encoding="utf8")
    print(OUTPUT.relative_to(ROOT), len(payload.encode()), "bytes")
