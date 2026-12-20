"""Produce a self-contained explorer. Only numeric tables and synthetic waveforms enter the page."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from scripts.noise_signals import PROFILES, SOURCE, waveform
from scripts.tolerance_inputs import require


def compact(rows, columns):
    return [[r[name] for name in columns.split()] for r in rows]


def render(tables, *, source_only=False):
    page = Path(__file__).with_name("noise_review.html").read_text(encoding="utf-8")
    require(page.count("__MEASUREMENTS__") == 1, "invalid noise template")
    if source_only:
        arms = trials = []
        require("paired" not in tables, "unexpected policy data")
        # Keep the source-only page entirely free of absent file links.
        i = page.index('<section id="policy"')
        page = page[:i] + page[page.index("</section>", i) + len("</section>") :]
        i = page.index('<button data-tab="policy"')
        page = page[:i] + page[page.index("</button>", i) + len("</button>") :]
    else:
        arms = [r for r in tables["paired"] if r["take"] == "all" and r["base_condition"] == "clean"]
        trials = [r for r in tables["common"] if r["take"] == "all"]
        require(len(arms) == 44 and len(trials) == 46, "incomplete policy panel")
    total = [dict(r, take="all") for r in tables["source"]]
    labels = "condition gate take kept clips short long_clips long_frames entered_long left_long direct fragmented sustained"
    same = [dict(r, take="all") for r in tables["crossed"]]
    cross = [r for r in same + tables["crossed_take"] if r["metric"] == "long_frames"]
    metric = "relative_mm_delta ankle_z_mm_delta root_z_mm_delta original_relative_mm_delta original_ankle_z_mm_delta original_root_z_mm_delta"
    bank = dict(
        curves={
            p: np.round(waveform(p + "_3", 0) / 0.003, 5).tolist()
            for p in (*PROFILES, "resample1", "resample2")
        },
        takes=list(SOURCE),
        source=compact(total + tables["by_take"], labels),
        profiles=compact(tables["signals"], "condition rms_mm rms_g mean_mm"),
        cross=compact(cross, "condition gate take clean labels poses both"),
        features=[] if source_only else tables["features"],
        peaks=tables["peak_controls"],
        peakSource=tables["peak_source"],
        pairs=compact(
            arms, "setting stage condition trials shared left_ok right_ok lost gained " + metric
        ),
        all=compact(trials, "setting stage condition trials shared completed " + metric),
        contacts=tables["contact_summary"],
        stability=tables["bridge_summary"],
        individual=compact(
            tables["bridge_trials"],
            "tier group take start end condition connected in_long intact first pressure0 practical_solved5",
        ),
        groups=tables["group_checks"],
        stress=tables["stress"],
        drift=tables["drift"],
        challenge=tables["challenge_summary"],
        loads=[
            {
                field: record[field]
                for field in (
                    "tier",
                    "condition",
                    "category",
                    "cases",
                    "whole",
                    "partial",
                    "extra_whole",
                    "extra",
                    "extra_above3",
                )
            }
            for record in tables["load_summary"]
        ],
        warning=[
            dict(panel=panel, **r)
            for panel in ("load", "followup")
            for r in tables[panel + "_summary"]
            if r["category"] in ("zero", "beyond5")
        ],
        boundary=[r for r in tables["boundary"] if r["condition"] == "clean"],
    )
    data = json.dumps(bank, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return page.replace("__MEASUREMENTS__", data).encode("utf-8")
