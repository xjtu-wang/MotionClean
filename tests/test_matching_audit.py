from motionclean.matching_audit import _costs


def test_matching_changes_labels_not_windows():
    def event(peak):
        return dict(start=peak, end=peak + 1, peak=peak, matching="peak", action="invalidate", score=1.0)

    true = event(150)
    pred = dict(event(155), action="review")
    records = list(_costs(true, [pred], [], (0, 360), 1 / 120))
    inc = [r for r in records if r["policy"] == "include_review"]
    assert [r["matches"] for r in inc] == [0, 1, 1]
    assert [r["hit_still_unsafe"] for r in inc] == [0, 1, 1]
    assert all(r["unsafe_s"] == 5 / 120 for r in inc)
    assert all(r["unsafe_s"] == 121 / 120 for r in records if r["policy"] == "direct_only")
    assert all(r["added"] == 0 for r in _costs(true, [pred], [pred], (0, 360), 1 / 120))
