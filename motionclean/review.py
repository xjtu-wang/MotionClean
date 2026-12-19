"""Keep true blind media and expert review separate. Human decisions are new immutable records."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .core import digest, encode, lines, read, rows, write
from .geometry import TERRAINS
from .inventory import ROOT, environment, frozen, load_arrays, load_source, parallel
from .pipeline import verify_snapshot
from .render import diagnostic
from .scene_scan import SUPPORT, interaction_names

QUALITY = ("pass", "uncertain", "corrupt")
INTERACTIONS = {"touch", "carry", "push", "pull", "support", "human", "none", "unknown"}
PRIORITY = ["长尾拟排除", "跨模块冲突", "高风险未决", "回放失败", "临界复核", "排除对照", "通过对照"]
Q_TEXT = {"pass": "可用", "uncertain": "不确定", "corrupt": "损坏"}
SUPPORT_TEXT = {
    "compatible": "可解释",
    "dependent": "依赖场景",
    "uncertain": "不确定",
    "unassessed": "未评估",
}
I_TEXT = {
    "touch": "触碰",
    "carry": "搬运",
    "push": "推",
    "pull": "拉",
    "support": "支撑",
    "human": "人与人",
    "none": "未见",
    "unknown": "未知",
}
T_TEXT = {"single_plane": "单平面", "multiple_levels": "多高度", "slope": "坡面", "unknown": "未知"}
PROBE_TEXT = {
    "walking": "普通行走",
    "moving_with_object": "携物移动",
    "squat_style": "下蹲样式",
    "potential_seat": "疑似坐下",
    "high_swing": "抬脚",
    "level_transition": "高度过渡",
}


def write_app(folder, media, *, blind, prefix, source, info):
    title = "独立盲审" if blind else ("合成样例" if source.lower() == "synthetic" else "动作精审")
    package_id = hashlib.sha256(encode([blind, media]).encode()).hexdigest()[:14]
    data = dict(
        title=title,
        package_id=package_id,
        info=info,
        cases=media,
        prefix=prefix,
        label=f"MotionClean   /   {source}   /   {package_id}",
    )
    if blind and any("evidence" in r for r in media):
        raise ValueError("private evidence in blind directory")
    template = Path(__file__).with_name("review_app.html").read_text()
    rendered = template.replace("__MOTIONCLEAN_DATA__", encode(data).replace("<", "\\u003c"))
    with (folder / "index.html").open("x", encoding="utf8") as f:
        f.write(rendered)
    write(
        folder / "batch.json",
        dict(
            package_id=package_id,
            blind=blind,
            index_hash=digest(folder / "index.jsonl"),
            count=len(media),
            schema=1,
        ),
    )
    shutil.copy2(ROOT / "SOURCES.md", folder / "SOURCES.md")


def blind_app(folder):
    public = folder / "blind"
    media = list(rows(public / "index.jsonl"))
    if not media:
        return
    write_app(
        public,
        media,
        blind=True,
        prefix="",
        source="CC BY 4.0",
        info=[
            "按原始时间独立抽样。记录质量、交互证据与平地反事实各自判断。",
            "任何看不清或缺乏外力证据的情形可以保留未知。不要调用算法输出或开发记录。",
            "请导出独立裁决，与评测人员保存的匿名键在独立进程中匹配。",
        ],
    )


def _lock(observations, case_ids, final):
    notes = {}
    with observations.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["case_id"]
            if (
                key not in case_ids
                or key in notes
                or not all(
                    row.get(field)
                    for field in (
                        "observation",
                        "alternative",
                        "check",
                        "quality",
                        "interaction",
                        "flat_support",
                    )
                )
            ):
                raise ValueError("incomplete or duplicate observation " + key)
            if (
                row["quality"] not in QUALITY
                or row["flat_support"] not in SUPPORT
                or not set(row["interaction"].split("+")) <= INTERACTIONS
            ):
                raise ValueError("invalid observation codes")
            notes[key] = row
    if set(case_ids) != set(notes):
        raise ValueError(f"review lock incomplete: {len(notes)} / {len(case_ids)}")
    lines(final / "agent_lock.jsonl", notes.values())
    write(
        final / "agent_lock.json",
        dict(
            sha256=digest(final / "agent_lock.jsonl"),
            input_sha256=digest(observations),
            context="non_independent_self_audit",
            truth=False,
            records=len(notes),
        ),
    )
    return notes


def _observation(f, j):
    if not f["support"][j]:
        return ["unknown"]
    observed = bool(f["interaction_observed"][j]) if "interaction_observed" in f else False
    return interaction_names(int(f["interaction_bits"][j]), observed)


def _paired_fields(c):
    """Explain local retention under shared eligibility separately from end-to-end export."""
    if "paired" not in c:
        return {}
    compare = c["paired"]

    def show(label, key):
        value = compare[key]
        choice = "留" if value["peak"] else "出"
        return f"{label} {choice} {value['seconds']:.2f} s"

    fields = {
        "配对读法": "留或出表示峰帧入选与否，时长为本窗入选秒数。旧方法按文档可用分支复现。下方 B 对照共享 A1 和同一导出规则。",
        "记录筛选": " · ".join(
            (
                show("Rawclean", "raw_pass"),
                show("加 1 秒门槛", "raw_kept"),
                show("A1", "quality"),
                show("融合 A", "fusion_quality"),
            )
        ),
        "旧版分支": " · ".join(show(k, k) for k in ("HOI_sem", "HOI_kin", "HOI_v4")),
        "场景筛选": " · ".join(show(k, k) for k in ("S", "G", "G+D", "G+V", "G+D+V", "fusion")),
        "实际导出": " · ".join(
            (
                show("旧流程", "legacy_kept"),
                show("旧中心", "legacy_centers"),
                show("联合", "joint"),
                show("联合中心", "joint_centers"),
            )
        ),
        "保留上下文": " · ".join((show("交互", "hoi"), show("地形", "terrain"))),
    }
    if c.get("pair"):
        fields["追加抽样"] = (
            f"{c['pair']} 组 {c['sampling_group'].removeprefix('paired_')}，可抽 {c['eligible_s']:.2f} 秒，本帧单次概率 {c['draw_probability']:.3g}。"
        )
    return fields


def _review_flags(f, j, frames):
    rows = []
    for name, key in (
        ("道具可观测", "interaction_observed"),
        ("道具复核", "asset_review"),
        ("接触策略复核", "policy_review"),
        ("旧规则复核", "v4_review"),
        ("力学争议", "conflict"),
        ("断边", "cut_edges"),
    ):
        if key in f:
            rows.append(f"{name} {'是' if f[key][j] else '否'}（{np.count_nonzero(f[key][frames])} 帧）")
    return " · ".join(rows) or "旧缓存未分项记录"


def _evidence(job):
    m, c, note, scan, root, folder, prior, raw = job
    start = perf_counter()
    uid = c["id"]
    case = c["case_id"]
    j0 = c["peak"]
    f = load_arrays(scan / "cache" / (uid + ".b.npz"))
    q = load_arrays(scan.parents[1] / "cache" / (uid + ".a.npz"))
    j = int(np.searchsorted(f["frame"], j0))
    ix = slice(max(0, j - 2), j + 3)
    k = int(f["quality"][j])
    support = SUPPORT[f["support"][j]]
    names = _observation(f, j)
    terrain = TERRAINS[f["terrain"][j]]
    current = dict(quality=QUALITY[k], interaction=names, flat_support=support, terrain=terrain)
    record = read(scan / "records" / (uid + ".json"))
    a_events = [
        e for e in record["quality"]["events"] if e["start"] < c["end"] and e["end"] > c["start"]
    ]
    b_events = [e for e in record["scene"]["contacts"] if e["start"] <= j0 < e["end"]]
    frames = (f["frame"] >= c["start"]) & (f["frame"] < c["end"])
    dyn = f["dynamic"][frames]
    has = np.isfinite(dyn)
    peak_force = float(np.nanmax(dyn)) if has.any() else None
    movement = np.diff(q["hip"][ix], axis=0)
    max_step = float(np.linalg.norm(movement, axis=1).max())
    root_delta = (q["hip"][j + 2] - q["hip"][j - 2]) * 100
    angles = q["angle"][j - 1 : j + 3]
    u, v = np.unravel_index(np.nanargmax(angles), angles.shape)
    largest_joint = str(q["joint"][v])
    peak_angle = float(np.rad2deg(angles[u, v]))
    rotation_frame = int(f["frame"][j - 1 + u])
    moving_joints = int((angles[u] >= 0.4 * angles[u, v]).sum()) if peak_angle > 0.05 else 0
    feet = f["sites"][j, f["kinds"] == "foot", 2]
    plane = f["plane"][j]
    close = f["nearest_prop"][j]
    holder = dict(
        force_residual_max=peak_force,
        force_n=int(has.sum()),
        moment_residual=None,
        max_root_step_m=max_step,
        max_joint_step_deg=peak_angle,
        largest_joint=largest_joint,
        joint_frame=rotation_frame,
        coordinated_count=moving_joints,
        plane_m=float(plane) if np.isfinite(plane) else None,
        root_delta_cm=root_delta.tolist(),
        feet_z_m=feet.tolist(),
        nearest_prop_m=float(close) if np.isfinite(close) else None,
    )
    for key in (
        "interaction_observed",
        "asset_review",
        "policy_review",
        "hoi_proposal",
        "v4_review",
        "common_slide",
        "contact_gap",
    ):
        holder[key] = bool(f[key][j]) if key in f else None
    missing = [name for name, status in record["scene"]["assets"].items() if status == "missing"]
    amended = False
    if prior is not None:
        old = load_arrays(prior / "cache" / (uid + ".b.npz"))
        earlier = dict(
            quality=QUALITY[int(old["quality"][j])],
            interaction=_observation(old, j),
            flat_support=SUPPORT[old["support"][j]],
            terrain=TERRAINS[old["terrain"][j]],
        )
        amended = any(
            not np.array_equal(f[v][frames], old[v][frames])
            for v in (
                "support",
                "terrain",
                "interaction_bits",
                "quality",
                "interaction_observed",
                "asset_review",
                "policy_review",
                "cut_edges",
            )
            if v in f and v in old
        )
        before_after = f"窗口内{'有变化' if amended else '无变化'}。峰值帧地形 {T_TEXT[earlier['terrain']]} → {T_TEXT[terrain]}，平地 {SUPPORT_TEXT[earlier['flat_support']]} → {SUPPORT_TEXT[support]}"
    else:
        earlier = None
        before_after = "首版候选，尚无上版同窗预测"
    if c["sampling_group"] in {"random_excluded", "random_pass"}:
        rank = 5 if c["flat_excluded_at_peak"] else 6
    elif c.get("rare") and c.get("flat_excluded_at_peak"):
        rank = 0
    elif (
        amended
        or f["conflict"][frames].any()
        or c["sampling_group"] in {"disagreement", "paired_gained", "paired_lost"}
    ):
        rank = 1
    elif c["sampling_group"] == "severe" or k:
        rank = 2
    elif c["sampling_group"] in ("near", "contrast", "reserve"):
        rank = 4
    else:
        rank = 5 if c["flat_excluded_at_peak"] else 6
    facts = (
        f"源帧 {j0 - 2} 至 {j0 + 2}，根点净位移 XYZ 为 "
        + ", ".join(f"{x:+.1f}" for x in root_delta)
        + " 厘米，最大单步 "
        + f"{max_step * 100:.2f} 厘米。"
    )
    facts += f"局部转角单步最大值在 {rotation_frame} 帧的 {largest_joint}，约 {peak_angle:.2f}°。"
    if moving_joints:
        facts += f"同一步有 {moving_joints} 个关节的转角达到此值的 40%。"
    if np.isfinite(plane):
        facts += f"该帧最低足端与候选平面的竖直距离为 {(min(feet) - plane) * 100:+.1f} 厘米。"
    if np.isfinite(close):
        facts += (
            f"第 {j0} 帧手臂到估计道具框的最小有符号距离 {close * 100:+.1f} 厘米。负值表示在估计框内。"
        )
    if b_events:
        facts += f"该帧有 {len(b_events)} 处低速提议，{sum(e['surface'] == 'horizontal_candidate' for e in b_events)} 处接近候选平面。"
    force = (
        f"窗口内 {int(has.sum())} 个求解点，最大归一化力残差 {peak_force:.3f}。"
        if has.any()
        else "没有可信的求解窗口。"
    )
    force += "缺少个体惯量，未评价角动量项。"
    fields = {
        "优先级": PRIORITY[rank],
        "算法原判": f"第 {j0} 帧 · 质量{Q_TEXT[QUALITY[k]]} · {'、'.join(I_TEXT[x] for x in names)} · {T_TEXT[terrain]} · 平地{SUPPORT_TEXT[support]}",
        "画面观察": note["observation"],
        "替代解释": note["alternative"],
        "反证检查": note["check"],
        "原帧核对": facts,
        "力学依据": force,
        "峰值与窗内": _review_flags(f, j, frames),
        "载荷限制": "没有实测载荷或策略验证。未知交互可能保留低风险平地候选，仍需核实。",
        "自审初判": f"质量{Q_TEXT[note['quality']]} · {'、'.join(I_TEXT[x] for x in note['interaction'].split('+'))} · 平地{SUPPORT_TEXT[note['flat_support']]}",
        "复核结论": note.get("after") or "保留观察和算法分歧，等待人工裁决。",
        "版本比较": before_after,
        "缺失证据": "、".join(missing) or "仍需独立标签",
    }
    fields.update(_paired_fields(c))
    if c.get("contrast_probes"):
        fields["易混淆对照"] = (
            "、".join(
                f"{PROBE_TEXT[name]}候选在 {frame} 帧" for name, frame in c["contrast_probes"].items()
            )
            + "。仅用于排错。"
        )
    overlay = f"overlays/{case}/"
    render_error = None
    try:
        motion = load_source(root, m)
        diagnostic(motion, f, c, folder / overlay)
    except (OSError, ValueError, RuntimeError, IndexError, subprocess.SubprocessError) as exc:
        render_error = type(exc).__name__
        overlay = None
        rank = 3
        fields["优先级"] = PRIORITY[rank]
        fields["回放"] = "叠加渲染异常。请按原片判断，不计为记录损坏。"
    review = dict(
        **c,
        views=raw["views"],
        mapping=f"raw/{case}/detail.json",
        overview_mapping=f"raw/{case}/overview.json",
        extended_mapping=f"raw/{case}/extended.json" if raw.get("extended_frames") else None,
        config_sha256=digest(scan / "params.json"),
        prediction=current,
        previous_prediction=earlier,
        basis="raw_FK_and_cached_scores",
        agent=note,
        independent=False,
        missing=missing,
        evidence=holder,
        regression_triggered=bool(note.get("regression")),
        changed_in_window=amended,
        rank=rank,
        overlay_error=render_error,
        a_events=a_events,
        contacts=b_events,
        assets=record["scene"]["assets"],
        human=None,
        elapsed_s=perf_counter() - start,
    )
    return review, dict(raw, evidence=dict(fields=fields, overlay=overlay))


def build(run, tag, root, folder, observations, final, workers=1, previous=None):
    scan = run / "scans" / tag
    verify_snapshot(scan)
    prior = run / "scans" / previous if previous else None
    if prior is not None:
        verify_snapshot(prior)
    meta = {m["id"]: m for m in frozen(run)}
    private = folder / "evaluation_only"
    key = list(rows(private / "development_key.jsonl"))
    protocol = read(private / "protocol.json")
    if protocol["snapshot"] != digest(scan / "checksums.json"):
        raise ValueError("different source snapshot")
    if protocol["keys"]["development"] != digest(private / "development_key.jsonl"):
        raise ValueError("modified development mapping")
    if read(private / "render_status.json")["development"]["index_sha256"] != digest(
        folder / "development/index.jsonl"
    ):
        raise ValueError("changed development media")
    if any(
        c["split"] != "development"
        or meta[c["id"]]["split"] != "development"
        or meta[c["id"]]["sha256"] != c["sha256"]
        for c in key
    ):
        raise ValueError("review has a non-development take or stale source")
    raw = {r["case_id"]: r for r in rows(folder / "development/index.jsonl")}
    final.mkdir(parents=True, exist_ok=False)
    ok = [r["case_id"] for r in key if raw[r["case_id"]]["render_status"] == "passed"]
    notes = _lock(observations, ok, final)

    def link_or_copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)

    shutil.copytree(folder / "development", final / "raw", copy_function=link_or_copy)
    tasks = [
        (meta[c["id"]], c, notes[c["case_id"]], scan, root, final, prior, raw[c["case_id"]])
        for c in key
        if c["case_id"] in notes
    ]
    joined = []
    for i, pair in enumerate(parallel(_evidence, tasks, workers)):
        joined.append(pair)
        if i % 10 == 0:
            print(i + 1, len(tasks), "second pass", flush=True)
    for c in key:
        if c["case_id"] not in notes:
            joined.append(
                (
                    dict(c, rank=3, agent=None, human=None, render_status="render_error"),
                    raw[c["case_id"]],
                )
            )
    joined.sort(key=lambda pair: (pair[0]["rank"], pair[0]["case_id"]))
    lines(final / "agent_review.jsonl", (v[0] for v in joined))
    public = [v[1] for v in joined]
    lines(final / "index.jsonl", public)
    with (final / "cases.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(
            [
                "case_id",
                "priority",
                "start",
                "end",
                "peak",
                "player",
                "overview",
                "detail",
                "mapping",
                "extended",
                "center_image",
                "hypothesis",
                "evidence",
            ]
        )
        for review, row in joined:
            k = row["case_id"]
            paths = (
                [f"raw/{k}/{name}" for name in ("overview.mp4", "detail.mp4", "detail.json")]
                if k in notes
                else [""] * 3
            )
            image = final / f"overlays/{k}/evidence.png"
            out.writerow(
                [
                    k,
                    PRIORITY[review["rank"]],
                    review["start"],
                    review["end"],
                    review["peak"],
                    f"index.html#{k}",
                    *paths,
                    f"raw/{k}/extended.mp4" if row.get("extended_frames") else "",
                    f"raw/{k}/frame-2.png" if k in notes else "",
                    f"overlays/{k}/hypothesis.mp4" if image.exists() else "",
                    str(image.relative_to(final)) if image.exists() else "",
                ]
            )
    summary = read(scan / "summary.json")
    cost = sum(
        (len(r["overview_frames"]) + len(r["detail_frames"])) / 30
        for r in public
        if r["render_status"] == "passed"
    )
    minutes = (cost + len(public) * 45) / 60
    extra = sum(len(r.get("extended_frames", [])) for r in public) / 30
    stats = protocol["summary"]
    info = [
        f"样本覆盖 {protocol['total_originals']} 条原始记录，已知时长 {summary['source_seconds_known']:.1f} 秒。精审 {len(public)} 例，预估 {minutes:.0f} 分钟，按每例看两段视频并记录 45 秒估算。",
        f"长概览最多覆盖 24 秒。全部播放另需 {extra / 60:.1f} 分钟。切换视图时注意标尺变化，各自的相机固定。",
        "开发集先抽随机通过和排除对照，再按剩余的互斥时间段分层。前后画面可以重叠。以下为各阶段入样数和候选数，不代表总体故障率。",
        "　".join(f"{k} {v}/{stats['available'][k]}" for k, v in stats["drawn"].items())
        + f"。不足名额调配 {stats['redistributed']} 个，未补足 {stats.get('unfilled', 0)} 个。",
        "各动作族原始开发录制数　"
        + "　".join(f"{k} {v}" for k, v in protocol["original_denominators"].items()),
        "尚无独立质量真值、反事实支撑标签、实测负载或机器人评测结果。全部视图仅供复核。",
        "旧版保留在 scans 目录，切换到原版本名后先运行 verify。人工记录导出为新文件，不能改写预测。",
    ]
    if "extension" in protocol:
        supplement = protocol["extension"]
        info.append(
            f"另有 {sum(supplement['counts'].values())} 例按开发集原时长有放回追加。A 比较 Rawclean 和融合 A，B 比较 HOI v4 和融合 B，G 比较 G+D+V 和融合 B，full 比较两套完整导出。每个有样本的格抽 {supplement['n_each']} 次，可与首批重叠。"
        )
    write_app(final, public, blind=False, prefix="raw/", source=protocol["source"].upper(), info=info)
    write(
        final / "report.json",
        dict(
            environment=environment(),
            protocol=protocol,
            estimated_review_min=minutes,
            counts=Counter(PRIORITY[r["rank"]] for r, _ in joined),
            player_seconds=cost,
            optional_extended_seconds=extra,
            overlay_seconds=sum(r.get("elapsed_s", 0) for r, _ in joined),
            authority="review",
            prior=previous,
            tag=tag,
            overlay_errors=sum(bool(r.get("overlay_error")) for r, _ in joined),
        ),
    )
    if not (folder / "blind/index.html").exists():
        blind_app(folder)
    print("desk", len(public), "locked", len(notes), flush=True)


def decisions(folder, ballot):
    spec = read(folder / "batch.json")
    if (
        digest(folder / "index.jsonl") != spec["index_hash"]
        or ballot["package_id"] != spec["package_id"]
        or ballot["schema"] != 1
    ):
        raise ValueError("mismatched ballot or modified index")
    known = {r["case_id"] for r in rows(folder / "index.jsonl")}
    valid = {}
    for r in ballot["decisions"]:
        k = r["case_id"]
        ints = r["interaction"]
        if (
            k in valid
            or k not in known
            or r["recorded"] is not True
            or r["quality"] not in QUALITY
            or r["flat_support"] not in SUPPORT
            or not isinstance(ints, list)
            or not ints
            or len(set(ints)) != len(ints)
            or not set(ints) <= INTERACTIONS
            or (len(ints) > 1 and set(ints) & {"none", "unknown"})
        ):
            raise ValueError("invalid case or duplicate ballot")
        valid[k] = r
    return valid


def adjudicate(folder, ballot, out, compare=None):
    """Validation/consistency check only. No changes to scan outputs or approval state."""
    first = decisions(folder, read(ballot))
    second = decisions(folder, read(compare)) if compare else {}
    common = set(first) & set(second)
    out.mkdir(parents=True, exist_ok=False)
    lines(out / "human_review.jsonl", first.values())
    agree = {
        key: sum(
            first[k][key] == second[k][key]
            if key != "interaction"
            else set(first[k][key]) == set(second[k][key])
            for k in common
        )
        / len(common)
        if common
        else None
        for key in ("quality", "interaction", "flat_support")
    }
    write(
        out / "adjudication.json",
        dict(
            approved=False,
            authority="review",
            ballot=digest(ballot),
            index=digest(folder / "index.jsonl"),
            other=digest(compare) if compare else None,
            submitted=len(first),
            overlap=len(common),
            agreement=agree,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    make = subs.add_parser("build")
    make.add_argument("run", type=Path)
    make.add_argument("tag")
    make.add_argument("--root", type=Path, required=True)
    make.add_argument("--folder", type=Path, required=True)
    make.add_argument("--notes", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    make.add_argument("--previous")
    apply = subs.add_parser("adjudicate")
    apply.add_argument("folder", type=Path)
    apply.add_argument("ballot", type=Path)
    apply.add_argument("out", type=Path)
    apply.add_argument("--compare", type=Path)
    a = p.parse_args()
    if a.action == "build":
        build(a.run, a.tag, a.root, a.folder, a.notes, a.out, a.workers, a.previous)
    else:
        adjudicate(a.folder, a.ballot, a.out, a.compare)
