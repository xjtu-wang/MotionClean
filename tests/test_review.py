import numpy as np
import pytest

from motionclean.core import read
from motionclean.render import ReviewRenderer, probe, render_case, video_indices
from motionclean.sample_review import stratify, uniform_time


def test_detail_mapping_both_frame_rates(tmp_path, original):
    from motionclean.core import lines
    from motionclean.delivery import verify_batch
    from motionclean.review import write_app

    out = tmp_path / "CB00ABB123"
    entry = render_case(original, dict(case_id=out.name, start=90, end=210, peak=145), out)
    assert entry["overview_frames"] == list(range(90, 210, 4))
    assert entry["detail_frames"] == list(range(90, 210))
    assert [k["frame"] for k in entry["keys"]] == list(range(143, 148))
    assert probe(out / "detail.mp4") == 120
    assert "source" not in read(out / "overview.json")
    assert np.array_equal(video_indices(np.arange(241) * 0.016683, True), np.arange(241))
    with pytest.raises(ValueError):
        video_indices([0, 0.1, 0.5])
    with pytest.raises(ValueError):
        ReviewRenderer(original, 0, 4, "leaks-class")
    with pytest.raises(FileExistsError):
        render_case(original, dict(case_id=out.name, start=90, end=210, peak=145), out)
    lines(tmp_path / "index.jsonl", [entry])
    write_app(tmp_path, [entry], blind=True, prefix="", source="synthetic", info=[])
    assert verify_batch(tmp_path, True)[1]["decoded_frames"] == 150
    (tmp_path / "private.txt").write_text("exclude this")
    with pytest.raises(ValueError, match="unexpected or missing"):
        verify_batch(tmp_path, True)
    (out / "frame-0.png").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="image content"):
        verify_batch(tmp_path, True)


def test_shortage_redistribution_and_time_weights():
    cells = [dict(case_id=f"C{k:06X}", sampling_group="controls") for k in range(10)]
    chosen, s = stratify(cells, {"risk": 3, "controls": 3}, 12)
    assert s["redistributed"] == 3 and len(chosen) == 6
    assert all(r["inclusion_probability"] == 0.6 for r in chosen)
    common = dict(
        source="hold", family="test", split="test", duration_s=1.0, frame_range=[0, 100], dt=0.01
    )
    draws = uniform_time(
        [
            dict(common, id="a", sha256="aa"),
            dict(common, id="b", sha256="bb", duration_s=3.0, frame_range=[0, 300]),
        ],
        1000,
        42,
    )
    assert all(d["draw_probability"] == 0.0025 for d in draws)
    assert 0.7 < sum(d["id"] == "b" for d in draws) / len(draws) < 0.8


def test_control_cannot_hide_fixture_pulse(tmp_path, fixture_path):
    from motionclean.inventory import inventory
    from motionclean.pipeline import scan
    from motionclean.sample_review import _candidates, draw_queue

    run = tmp_path / "single"
    (m,) = inventory("synthetic", fixture_path.parent, run)
    scan(fixture_path.parent, run, "v3")
    cells = _candidates(m, run / "scans/v3", True, 20261219)
    chosen, report = draw_queue(cells, 100, 20261219)
    assert len(chosen) == 1 and report["unfilled"] == 99
    assert chosen[0]["peak"] == 145 and chosen[0]["sampling_group"] == "severe"
    assert chosen[0]["case_id"] == "CE9F61BDBC" and chosen[0]["inclusion_probability"] == 1


def test_risk_and_control_disjoint():
    from motionclean.sample_review import draw_queue

    cells = []
    for i in range(240):
        item = dict(case_id=f"C{i:09x}", id=str(i // 4), sampling_interval=[i, i + 1])
        ctrl = dict(item, sampling_group="random_pass" if i % 3 else "random_excluded")
        cells.append(
            dict(item, reference=ctrl, sampling_group=["severe", "near", "disagreement", "rare"][i % 4])
        )
    chosen, report = draw_queue(cells, 100, 21)
    assert len({x["case_id"] for x in chosen}) == 105 and report["redistributed"] == 0
    assert report["drawn"] == report["requested"] and chosen == draw_queue(cells, 100, 21)[0]
    for x in chosen:
        group = x["sampling_group"]
        assert report["drawn"][group] / report["available"][group] == x["inclusion_probability"]


def test_ballots_are_a_new_version_and_keep_unresolved(tmp_path):
    from motionclean.core import digest, lines, write
    from motionclean.review import adjudicate, decisions, write_app

    folder = tmp_path / "blind"
    sample = [dict(case_id="C000DE1120", render_status="render_error")]
    lines(folder / "index.jsonl", sample)
    with pytest.raises(ValueError):
        write_app(
            folder, [dict(sample[0], evidence={})], blind=True, prefix="", source="synthetic", info=[]
        )
    write_app(folder, sample, blind=True, prefix="", source="synthetic", info=[])
    batch = read(folder / "batch.json")
    before = digest(folder / "index.jsonl")
    vote = dict(
        case_id=sample[0]["case_id"],
        recorded=True,
        quality="uncertain",
        interaction=["touch", "carry"],
        flat_support="unassessed",
    )
    ballot = dict(schema=1, package_id=batch["package_id"], decisions=[vote])
    write(tmp_path / "v1.json", ballot)
    write(
        tmp_path / "v2.json",
        dict(ballot, decisions=[dict(vote, interaction=["carry", "touch"], quality="pass")]),
    )
    for invalid in (
        [vote, vote],
        [dict(vote, recorded=False)],
        [dict(vote, interaction=["none", "carry"])],
        [dict(vote, flat_support="")],
        [dict(vote, case_id="C0000BAD")],
    ):
        with pytest.raises(ValueError):
            decisions(folder, dict(ballot, decisions=invalid))
    with pytest.raises(ValueError):
        decisions(folder, dict(ballot, package_id="bad"))
    out = tmp_path / "results"
    adjudicate(folder, tmp_path / "v1.json", out, tmp_path / "v2.json")
    report = read(out / "adjudication.json")
    assert not report["approved"] and report["overlap"] == 1
    assert report["agreement"] == dict(quality=0, interaction=1, flat_support=1)
    with pytest.raises(FileExistsError):
        adjudicate(folder, tmp_path / "v1.json", out)
    assert digest(folder / "index.jsonl") == before


def test_human_opinions_are_not_counterfactual_truth():
    from motionclean.assess import compare_human, independent_support

    key = dict(case_id="A", sha256="file", peak=25)
    vote = dict(quality="pass", interaction=["push", "touch"], flat_support="dependent")
    r = dict(
        case_id="A", id="take", pred_quality="uncertain", interaction=["touch", "push"], ballot=vote
    )
    summary = compare_human([r, dict(r, ballot=None)])
    assert (
        summary["unsubmitted"] == 1
        and summary["independent_takes"] == 1
        and summary["interaction_agreements"] == 1
    )
    reference = dict(
        case_id="A",
        source_sha256="file",
        source_frame=25,
        evidence="matched_counterfactual",
        evidence_id="test",
        protocol="synthetic",
        flat_support="dependent",
    )
    assert independent_support([], [key]) == {}
    assert independent_support([reference], [key]) == {"A": "dependent"}
    for invalid in (
        dict(reference, evidence="skeleton"),
        dict(reference, evidence="observed_contact"),
        dict(reference, source_frame=26),
    ):
        with pytest.raises(ValueError):
            independent_support([invalid], [key])


def test_sealed_synthetic_assessment(tmp_path, fixture_path, original, monkeypatch):
    from motionclean import inventory as inv
    from motionclean.assess import assess
    from motionclean.core import digest, lines, write
    from motionclean.pipeline import scan
    from motionclean.review import blind_app

    # A new synthetic-only evaluation batch. No real split or task label is used.
    monkeypatch.setattr(inv, "freeze", lambda records, seed: [r.update(split="test") for r in records])
    run = tmp_path / "unit"
    (m,) = inv.inventory("synthetic", fixture_path.parent, run)
    scan(fixture_path.parent, run, "test")
    batch = run / "study"
    private = batch / "evaluation_only"
    blind = batch / "blind"
    case = dict(
        case_id="CAAAAAA001",
        start=138,
        peak=145,
        end=154,
        sampling_group="uniform_time",
        id=m["id"],
        sha256=m["sha256"],
    )
    lines(private / "test_key.jsonl", [case])
    write(
        private / "protocol.json",
        dict(
            snapshot=digest(run / "scans/test/checksums.json"),
            keys=dict(test=digest(private / "test_key.jsonl")),
        ),
    )
    lines(blind / "index.jsonl", [render_case(original, case, blind / case["case_id"])])
    write(private / "render_status.json", dict(blind=dict(index_sha256=digest(blind / "index.jsonl"))))
    blind_app(batch)
    from motionclean.delivery import verify_batch

    assert verify_batch(blind, True)[1]["videos"] == 3
    assert read(blind / case["case_id"] / "extended.json")["source_frames"] == list(range(0, 360, 4))
    vote = dict(
        case_id=case["case_id"],
        recorded=True,
        quality="corrupt",
        interaction=["unknown"],
        flat_support="dependent",
    )
    write(
        tmp_path / "ballot.json",
        dict(package_id=read(blind / "batch.json")["package_id"], schema=1, decisions=[vote]),
    )
    res = assess(run, "test", batch, tmp_path / "ballot.json", tmp_path / "scored")
    assert res["opinion"]["quality_matrix"] == {"corrupt/corrupt": 1}
    assert res["status"] == "insufficient_labels" and not res["approved"]
    assert res["variants"]["G+D+V"]["R"] is None and res["counterfactual_draws"] == 0


def test_targeted_pairs_reuse_one_cell_once_and_disclose_absence():
    from motionclean.sample_review import add_contrasts

    r = dict(case_id="CAA11", id="sample", sampling_interval=(0, 100), start=0, end=200, peak=55)
    s = dict(r, case_id="CBB22", sampling_interval=(100, 200), peak=143)
    cells = [
        dict(contrasts=dict(walking=dict(r, peak=60))),
        dict(contrasts=dict(potential_seat=s, level_transition=s)),
    ]
    report = dict(available={}, drawn={}, requested={})
    batch = add_contrasts([r], cells, report, 2)
    assert len(batch) == 2 and report["drawn"]["contrast"] == 1
    assert report["contrasts"]["walking"]["selection"] == "existing_context"
    assert report["contrasts"]["high_swing"]["status"] == "missing_data"
    assert batch[1]["inclusion_probability"] == 1


def test_second_pass_preserves_lock_and_original_ballot_space(tmp_path):
    from motionclean.core import digest, lines, rows, write
    from motionclean.reconsider import add_checks
    from motionclean.review import write_app

    desk = tmp_path / "first"
    key = "C099988877"
    note = dict(case_id=key, observation="test observation")
    media = dict(case_id=key, evidence=dict(fields={}))
    raw = dict(
        case_id=key,
        agent=note,
        human=None,
        prediction=dict(quality="uncertain"),
        regression_triggered=False,
    )
    lines(desk / "agent_lock.jsonl", [note])
    write(desk / "agent_lock.json", dict(sha256=digest(desk / "agent_lock.jsonl")))
    lines(desk / "agent_review.jsonl", [raw])
    write(desk / "report.json", dict(protocol=dict(source="synthetic")))
    lines(desk / "index.jsonl", [media])
    (desk / "cases.csv").write_text("case_id\n" + key)
    write_app(desk, [media], blind=False, prefix="raw/", source="synthetic", info=[])
    changes = tmp_path / "changes.csv"
    changes.write_text("case_id,checked,after,regression\n")
    final = tmp_path / "next"
    with pytest.raises(ValueError, match="incomplete"):
        add_checks(desk, changes, final)
    changes.write_text("case_id,checked,after,regression\n" + key + ",feet,unresolved,\n")
    add_checks(desk, changes, final)
    assert read(desk / "batch.json")["package_id"] != read(final / "batch.json")["package_id"]
    assert next(rows(final / "agent_review.jsonl"))["prediction"] == raw["prediction"]
    assert next(rows(desk / "agent_review.jsonl")) == raw
    assert digest(final / "agent_lock.jsonl") == digest(desk / "agent_lock.jsonl")


def test_paired_evidence_does_not_confuse_eligibility_and_centers():
    from collections import defaultdict

    from motionclean.review import _paired_fields, _review_flags

    assert _paired_fields({}) == {}
    bits = defaultdict(lambda: dict(peak=False, seconds=0.0))
    bits["joint"] = dict(peak=True, seconds=1.1)
    fields = _paired_fields(
        dict(
            paired=bits,
            pair="full",
            sampling_group="paired_gained",
            eligible_s=90,
            draw_probability=0.0001,
        )
    )
    assert "联合 留 1.10" in fields["实际导出"] and "联合中心 出" in fields["实际导出"]
    assert "full 组 gained" in fields["追加抽样"]
    assert "道具可观测 否（2 帧）" in _review_flags(
        {"interaction_observed": np.array([True, False, True])}, 1, slice(None)
    )
