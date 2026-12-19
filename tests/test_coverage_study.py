import numpy as np
import pytest

from motionclean.coverage_study import _sample_input, _views


def arrays():
    n = 360
    yes = np.ones(n, bool)
    no = ~yes
    timeline = dict(dt=np.array(1 / 120.0), time=np.arange(n) / 120.0, frame=np.arange(n))
    x = dict(**timeline, valid=yes, cut_edges=no, span=np.zeros(n, int))
    centers = np.zeros(n, bool)
    centers[45:75] = True
    s = dict(
        **timeline,
        native=yes,
        native_centers=centers,
        raw_pass=yes,
        raw_kept=yes,
        raw_centers=centers,
        raw_cut=no,
        quality=yes,
        quality_cut=no,
        quality_centers=centers,
        fusion_quality=yes,
        fusion_cut=no,
        fusion_quality_centers=centers,
        legacy_kept=yes,
        legacy_centers=centers,
        hoi=no,
        terrain=no,
        scene_union=no,
        joint=yes,
        joint_cut=no.copy(),
        joint_centers=centers.copy(),
        G=yes,
        G_centers=centers,
        common_cut=no,
    )
    s["joint_cut"][150] = True
    return x, s


def test_sampling_preserves_complete_segments_and_excludes_empty_ones():
    x, s = arrays()
    s["joint_cut"][240] = True
    allowed, cuts = _sample_input(x, s)
    assert allowed[:150].all() and not allowed[150:].any()
    assert cuts.sum() == 2
    s["joint_centers"][60] = False
    assert np.array_equal(allowed, _sample_input(x, s)[0])


def test_center_cost_and_cut_are_view_specific():
    x, s = arrays()
    masks, cuts, centers, edges = _views(x, s, ["G"])
    assert cuts["joint"][150] and not edges["G_centers"][150]
    assert masks["joint"].all() and centers["joint_centers"].sum() == 30
    s["joint_centers"][200] = True
    with pytest.raises(ValueError, match="out-of-view"):
        _views(x, s, ["G"])
    with pytest.raises(ValueError, match="denominator"):
        _views(x, dict(s, frame=x["frame"] + 1), ["G"])
