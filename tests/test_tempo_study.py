from dataclasses import replace

import numpy as np
import pytest
from scipy.ndimage import median_filter

from motionclean.build_views import Windows
from motionclean.quality_scan import rotation_increment
from motionclean.tempo import pose_channels, survey
from motionclean.tempo_study import (
    ARMS,
    aggregate,
    lost_centers,
    noisy,
    probe,
    rotation_columns,
    sample,
    use_scale3,
    votes,
)


def test_positions_have_equal_coverage_and_no_cross_group_inference(original):
    m = sample(original, "case")
    rows = list(probe(m, "case", sigmas=(0, 0.05), seeds=(1, 2, 3)))
    at_rate = [r for r in rows if r["study"] == "noise"]
    assert {r["n"] for r in at_rate} == {len(m.time) - 20}
    assert all(r["added"] <= min(r["hit"], r["n"] - r["prior"]) for r in rows)
    dec = [r for r in rows if r["study"] == "decimation"]
    assert {r["rate"] for r in dec} == {30, 60, 120}
    assert len({r["n"] for r in dec}) == len({r["gap_s"] for r in dec}) == 1
    row = dict(
        split="calibration",
        rate=120,
        family="synthetic",
        difficulty="other",
        status="passed",
        parent_take="one",
        estimates=rows,
    )
    pooled = [r for r in aggregate([row]) if r["stratum"] == "all"]
    assert all(r["ci_low"] is None and r["ci_high"] is None for r in pooled)
    assert {r["draws"] for r in pooled if r["sigma_deg"]} == {3}
    with pytest.raises(ValueError, match="parent"):
        list(aggregate([row, row]))
    pairs = [r for r in aggregate([row, dict(row, parent_take="two")], n_boot=40) if r["arm"] == "vote"]
    assert all(r["ci_low"] == r["ci_high"] == 0 and r["takes"] == 2 for r in pairs)


@pytest.mark.parametrize("skip", (0, 1, 3, 6))
@pytest.mark.parametrize("sigma", (0, 0.015, 0.1))
def test_each_virtual_edge_agrees_with_reencoded_observations(original, skip, sigma):
    m = noisy(original, rotation_columns(original), sigma, "x", 1)
    rel, q = pose_channels(m)
    js = np.array([7, 66, 97, 130, 331, len(q) - skip - 8])
    results = votes(rel, q, js, skip)
    gated = use_scale3(q, js, skip)
    assert tuple(results) == ARMS
    for i, j in enumerate(js):
        ix = np.delete(np.arange(len(q)), slice(j, j + skip))
        actual = m.select(ix)
        rel2, q2 = pose_channels(actual)
        angle = rotation_increment(q2)
        diff = np.linalg.norm(np.diff(angle, axis=0), axis=-1)
        raw = (np.rad2deg(np.quantile(diff, 0.25, axis=1)) / np.sqrt(6)).astype(np.float32)
        gate = median_filter(raw, 13, mode="nearest")[j - 1] >= 0.015
        assert gated[i] == gate
        for w, key in [(1, "vote"), (3, "scale3"), (5, "scale5")]:
            observed = survey(rel2, q2, w)
            p = np.where(observed["j"] == j)[0].item()
            assert results[key][i] == observed["simple"][p]
            if w == 1:
                assert results["strict"][i] == observed["strict"][p]
        assert results["noise"][i] == results["scale3" if gate else "vote"][i]


def test_discontinuous_clock_proxy_and_noise_exclusions(original):
    clock = original.time.copy()
    clock[81] += 0.02 * original.dt
    with pytest.raises(ValueError, match="irregular"):
        sample(replace(original, time=clock), "clip")
    columns = rotation_columns(original)
    before = original.raw.copy()
    obj = noisy(original, columns, 0.1, "clip", 4)
    np.testing.assert_array_equal(original.raw, before)
    other = list(set(range(before.shape[1])) - set(columns))
    np.testing.assert_array_equal(obj.raw[:, other], before[:, other])
    assert (obj.raw[:, columns] != before[:, columns]).all()
    dt = 1 / 120
    w = Windows.from_seconds(dt)
    cuts = np.array([2, 145, 150, 270, 350])
    naive = sum(
        any(i - w.history - w.derivative < c <= i + w.future + w.derivative for c in cuts)
        for i in range(w.history + w.derivative, 360 - w.future - w.derivative)
    )
    assert lost_centers(360, dt, cuts) == naive
