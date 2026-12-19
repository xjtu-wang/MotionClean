import numpy as np
import pytest

from motionclean.build_views import build_views
from motionclean.lafan_report import (
    DT,
    ROOT,
    compare_mask,
    flat_outcomes,
    grouped,
    read_refs,
    route_rows,
    samplers,
    verify_index,
    with_rates,
)
from motionclean.lafan_scan import analyze
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig


def paired():
    m = control_motion("stairs", 30)
    old, *_ = analyze(m, SceneConfig(terrain_mode="global"))
    d, _, f, control = analyze(m, SceneConfig())
    meta = dict(
        m.metadata(),
        family="synthetic",
        split="external_audit",
        difficulty="unknown",
        frames=len(m.frames),
    )
    idx = build_views(meta, f, b_only=control)
    return old, d, meta, idx


def test_audit_index_completeness_and_status():
    old, d, meta, idx = paired()
    assert verify_index(d, meta, idx)["flat_candidate"] > 0
    with pytest.raises(ValueError):
        verify_index(d, meta, idx[1:])
    with pytest.raises(ValueError):
        verify_index(d, meta, [*idx, idx[0]])
    with pytest.raises(ValueError):
        verify_index(d, meta, [dict(idx[0], windows=None), *idx[1:]])
    out = with_rates(flat_outcomes(meta, old, d))
    assert out["net"] == out["gained"] - out["lost"]
    assert out["local_kept_s"] == round(out["local_kept"] * DT, 6)
    old["cut_edges"][2] ^= True
    with pytest.raises(AssertionError):
        flat_outcomes(meta, old, d)


def test_report_gate_conservation_and_interval_checks():
    x, y, meta, _ = paired()
    routes = route_rows(meta, x, y)
    g = grouped([{k: r[k] for k in ("version", "first")} for r in routes], ["version"])
    assert len(g) == 2 and all(r["first"] == meta["frames"] for r in g)
    views, stats = samplers(meta, x, y)
    assert len(stats) == 20
    strict = views["local", "strict"]
    for mask in (np.ones(meta["frames"], bool), ~y["fusion"], y["fusion"]):
        c = compare_mask(mask, x, y, views)
        assert c["strict_new_touch"] == (
            0 if not (mask & y["fusion"]).any() else int(strict.centers.sum())
        )
        if not (mask & y["fusion"]).any():
            assert c["return_new_touch"] == 0


def test_corrected_labels_preserve_original_cohort():
    from collections import defaultdict

    r = read_refs(ROOT, defaultdict(lambda: {"frames": 50000}))
    labels = sum(r.values(), [])
    assert len(labels) == 124

    def tally(tag):
        return sum(v["end"] - v["start"] for v in labels if v["kind"] == "mixed" and v["cohort"] == tag)

    assert (tally("initial"), tally("revised"), tally("extension")) == (256, 232, 53)
