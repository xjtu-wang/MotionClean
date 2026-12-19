import numpy as np

from motionclean.build_views import _level_ranges
from motionclean.sample_audit import Dependencies
from motionclean.scene_controls import control_motion
from motionclean.scene_scan import SceneConfig, classify, scene_scan
from motionclean.training import Windows, center_mask
from motionclean.wrench_ablation import run_arms
from motionclean.wrench_report import (
    DT,
    fragmentation,
    gate_pairs,
    make_refs,
    reference_scores,
    segment_edges,
    split,
)


def test_segment_and_sampler_counts_recover_clip_read_implementation():
    rng = np.random.default_rng(4312)
    for i in range(50):
        size = 437
        q = rng.random(size) > (i / 100)
        f = dict(
            frame=np.arange(size),
            time=np.arange(size) * DT,
            dt=DT,
            cut_edges=rng.random(size) < 0.01,
            plane=np.cumsum(rng.random(size) < 0.015),
        )
        c = segment_edges(f)
        clips = list(zip(*split(q, c)))
        assert list(_level_ranges(q, f)) == clips
        stats = fragmentation(q, c)
        for name, mode in (("strict", "strict"), ("return_starts", "return")):
            assert stats[name] == center_mask(f, q, constant_plane=True, mode=mode).sum()
        assert stats["short_frames"] + stats["full_second_frames"] == q.sum()


def test_risk_exposure_can_increase_even_without_new_core_frame():
    n = 366
    refs = make_refs([dict(start=180, end=181, kind="stairs_over", cohort="initial")], {}, n)
    mask = np.ones(n, bool)
    base = mask.copy()
    base[181:200] = False
    cut = np.zeros(n, bool)
    clips = list(zip(*split(base, cut)))
    deps = {k: Dependencies.of(n, clips, Windows.from_seconds(DT), k) for k in ("strict", "return")}
    stat = list(reference_scores(refs, mask, base, cut, deps))
    assert len(stat) == 1 and stat[0]["gained"] == 0 and stat[0]["strict_gained_touch"] > 0


def test_intervention_totals_conserve_frames():
    m = control_motion("stairs", 30)
    cfg = SceneConfig()
    f, _ = scene_scan(m, np.zeros(len(m.frames)), cfg)
    f.update(classify(f, cfg, "fusion"))
    x = run_arms(m, f, cfg, priors=("reference",), sweep=False)
    for r in gate_pairs(x):
        assert r["loss"] == r["lost_from_gain"] + r["lost_from_baseline"]
        assert r["net"] == r["gain"] - r["loss"]
        if r["comparison"] in ("heel_moment", "toe_moment", "pressure_at_rest"):
            assert not r["gain"]
