"""Budget transfer is strictly one way, and a null in development stays null."""

from collections import Counter

import pytest

from scripts.audit_choices import outputs, quality_contrasts, scene_contrasts, tables, transfer


def test_in_sample_reranking_never_changes_transfer():
    data = tables()
    base = list(transfer(data))
    for row in data["proxy_budget"]:
        if row["split"] == "calibration":
            row.update(method="not_a_method", eligible="999")
    assert base == list(transfer(data))
    assert len(base) == 10 * 5 * 3
    assert Counter(r["calibration_status"] for r in base) == {
        "within": 87,
        "no_candidate": 18,
        "over_loss": 21,
        "over_review": 19,
        "over_loss_and_review": 5,
    }
    for r in base:
        if not r["method"]:
            assert r["calibration_status"] == "no_candidate"
            assert r["controls_affected"] is None and r["calibration_new_hit"] is None
        else:
            assert r["calibration_total"] == 1512 and r["development_total"] == 4704
            assert (r["calibration_status"] == "within") == (
                r["calibration_center_loss"] <= float(r["center_loss_cap"])
                and r["calibration_review"] <= float(r["review_cap"])
            )


def test_all_relative_effects_and_units():
    data = tables()
    a = {(r["split"], r["method"]): r for r in quality_contrasts(data)}
    assert len(a) == 2 * 46
    sync = a["development", "fusion-no-sync"]
    assert sync["reference"] == "fusion"
    assert sync["delta_new_hit"] == -173
    assert sync["delta_strict"] == -478
    assert sync["delta_unsafe_centers_s"] > 174
    assert a["development", "raw-no-slip"]["delta_original_lost_center_s"] < -469
    assert a["calibration", "raw-no-slip"]["delta_new_hit"] == 8
    for row in a.values():
        assert row["delta_new_hit"] / row["injections"] == pytest.approx(
            float(row["mean_new_hit"]), abs=1e-7
        )
    pairs = list(scene_contrasts(data))
    assert len(pairs) == 48
    for row in pairs:
        assert row["delta_center_s"] / int(row["takes"]) == pytest.approx(
            float(row["mean_center_s"]), abs=1.1e-7
        )
        assert sum(
            row["delta_" + k + "_s"] for k in ("review", "reject", "unassessed", "kept")
        ) == pytest.approx(0, abs=1e-6)


def test_invalid_pairing_is_visible():
    data = tables()
    data["scene"][0]["takes"] = "0"
    with pytest.raises(ValueError, match="unpaired scene"):
        list(scene_contrasts(data))
    data["quality"].append(data["quality"][0])
    with pytest.raises(ValueError, match="duplicate rows"):
        list(quality_contrasts(data))


def test_all_derived_sheets_are_current():
    for path, content, _ in outputs():
        assert path.read_bytes() == content.encode("utf8")


def test_threshold_experiment_replayed_exact_frozen_a_and_its_controls():
    import csv

    from motionclean.core import digest, read
    from scripts.audit_choices import EVIDENCE

    d = EVIDENCE / "thresholds"
    m = read(d / "summary.json")
    p = read(EVIDENCE / "tables/provenance.json")
    assert m["freeze_sha256"] == p["freeze_sha256"]
    assert m["input_sha256"] == p["studies"]["a-v3"]["sha256"]
    assert m["authority"] == "diagnostic" and not m["test_inputs_opened"]
    assert m["replayed_event_lists"] == 13320 and m["interventions"] == 6216
    for name, sha in m["output_sha256"].items():
        assert digest(d / name) == sha
    with (d / "thresholds.csv").open() as stream:
        results = list(csv.DictReader(stream))
    with (d / "normal_controls.csv").open() as stream:
        controls = list(csv.DictReader(stream))
    assert len(results) == len(m["methods"]) * 2 * (1 + 2 + 28)
    assert len(controls) == 4 * m["controls"]
    assert {(r["split"], r["stratum"]) for r in results} == {
        (s, t) for s in ("development", "calibration") for t in ("all", "rate", "fault")
    }
    main = {(r["split"], r["method"]): r for r in results if r["stratum"] == "all"}
    assert sum(int(r["affected"]) for r in controls if r["method"] == "position_only") == 5
    for r in tables()["faults"]:
        if r["method"] not in {"A1", "A2"}:
            continue
        x = main[r["split"], r["method"]]
        assert int(x["injections"]) == float(r["event_count"])
        assert int(x["new_hit"]) == float(r["new_hit"])
        assert int(x["strict"]) == float(r["strict"])
        assert float(x["unsafe_s"]) == pytest.approx(float(r["unsafe_centers_s"]), abs=1.0e-6)
    for r in results:
        if r["method"] == "fixed_where_fitted":
            assert r["same_as_A2"] == r["injections"]
            if r["stratum"] != "fault":
                assert r["original_same_as_A2"] == r["takes"]
    for (split, arm), r in main.items():
        for stratum in ("rate", "fault"):
            sub = [
                q for q in results if (q["split"], q["method"], q["stratum"]) == (split, arm, stratum)
            ]
            for k in (
                "injections",
                "strict",
                "new_hit",
                "changed_group",
                "changed_support",
                "unsafe_s",
                "excess_s",
            ):
                assert sum(float(q[k]) for q in sub) == pytest.approx(float(r[k]), abs=1e-6)
