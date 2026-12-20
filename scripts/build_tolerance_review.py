"""Prepare a self-contained HTML view of decisions, with no recording data."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from scripts.document_report import CELLS, cells, unpack
from scripts.tolerance_inputs import require

VIEWS = {
    "A": ("doc", "now"),
    "native": ("doc_native", "now_flat"),
    "ungated": ("doc_nogate", "now_flat"),
    "matched": ("doc1_v4", "now1_flat"),
    "same_A": ("both_doc", "both_now"),
    "trial_practical_solved5": ("doc_native", "practical_solved5"),
    "vs_R2_practical_solved5": ("now_flat", "practical_solved5"),
}


def enc(mask):
    # Encode short runs by boundaries, dense records by bits.
    if mask.dtype != bool:
        raise ValueError("unexpected decision values")
    compact = base64.b64encode(np.packbits(mask).tobytes()).decode()
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False])).tolist()
    return bounds if len(bounds) * 5 < len(compact) else compact


def matrix(tables, tracks, raw, run):
    check = {(r["take"], r["view"]): r for r in tables["doc_by_take"]}
    cases = {}
    for r in raw:
        name = r["take"]
        arms = tracks[name]
        z = unpack(r)
        eligible = z["doc"] & z["now"]
        fields = {}
        indexes = {}
        totals = {}
        for key, (a, b) in VIEWS.items():
            if a not in arms or b not in arms:
                continue
            expected = check[name, key]
            d = eligible if key == "same_A" else None
            require(
                cells(arms[a][0], arms[b][0], d) == {k: expected[k] for k in CELLS},
                "inconsistent cross count",
            )
            totals[key] = [expected[k] for k in CELLS]
            for label in (a, b):
                y, c = arms[label]
                fields[label] = enc(y)
                indexes[label] = np.flatnonzero(c).tolist()
        for k in (
            "doc1",
            "doc_sem",
            "doc_kin",
            "current_terrain",
            "current_edge",
            "current_policy",
            "current_asset",
            "current_slide",
            "current_conflict",
            "current_unavailable",
        ):
            fields[k] = enc(z[k])
        why = {k: v for k, v in r["events"].items() if "/review/" in k or "/invalidate/" in k}
        if name in run:
            for variant in ("incomplete", "cycle_all"):
                y, c = arms[variant]
                fields[variant] = enc(y)
                indexes[variant] = np.flatnonzero(c).tolist()
        cases[name] = dict(
            family=r["family"],
            dt=r["dt"],
            n=r["n"],
            sha=r["source"],
            masks=fields,
            cuts=indexes,
            totals=totals,
            causes=why,
        )
    return cases


def render(tables, tracks, raw, run):

    content = {
        "views": VIEWS,
        "takes": matrix(tables, tracks, raw, run),
        "sweep": [
            [
                r[k]
                for k in (
                    "layer",
                    "position_mm",
                    "foot_mm",
                    "peak",
                    "duration_ms",
                    "kept",
                    "clips",
                    "short",
                    "long_frames",
                    "sustained",
                )
            ]
            for r in tables["sweep"]
        ],
        "controls": [
            r
            for r in tables["doc_controls"]
            if r["method"] in ("doc", "now", "doc_native", "now_flat", "incomplete", "practical_solved5")
            and (r["group"].startswith(("cross_", "scene/")))
        ],
        "g1": [r for r in tables["paired"] if r["panel"] == "human"],
        "post": [r for r in tables["tracking_cells"] if r["panel"] == "extended"],
        "cases": [r for r in tables["controls"] if r["group"] in ("load", "load/>10")],
        "reset": [r for r in tables["tracking"] if r["panel"] == "init" and r["condition"] == "dr"],
        "ankles": [
            r for r in tables["feet"] if r["scope"] == "mixed" and r["variant"] == "practical_solved5"
        ],
    }
    for name in (
        "summary",
        "by_take",
        "review_groups",
        "solutions",
        "doc_single_totals",
        "doc_locality_totals",
        "doc_inject",
        "doc_references",
        "doc_hold",
        "doc_reasons",
        "doc_foot",
        "doc_threshold_totals",
        "doc_new_locations",
        "doc_chain_totals",
        "human_quality",
    ):
        content[name] = tables[name]
    source = Path(__file__).with_name("tolerance_review.html").read_text(encoding="utf8")
    payload = json.dumps(
        content, separators=(",", ":"), allow_nan=False, ensure_ascii=False, default=lambda x: x.item()
    ).replace("<", r"\u003c")
    require(source.count("__MC_DATA__") == 1, "template data marker")
    return source.replace("__MC_DATA__", payload).encode("utf8")
