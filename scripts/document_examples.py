"""Rebuild a small personal inspection page from an existing LAFAN archive.

Only the generator belongs in Git. The output embeds selected native joint
positions, so it stays in the ignored, local .work folder.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from motionclean.core import ranges
from motionclean.document_cross import quality_pair
from motionclean.gait_tolerance import measures
from motionclean.lafan import load as motion
from motionclean.lafan import members
from motionclean.quality_scan import rotation_increment
from motionclean.run_flight import trace
from motionclean.tolerance_segments import cuts, mask
from motionclean.tolerance_verify import pressure_check
from scripts.document_report import unpack
from scripts.document_stress import intervene, native_views
from scripts.tolerance_inputs import DEST, ROOT, load, require

# The intervals are for presentation, never provided to detectors.
CHOICES = (
    (
        "walk3_subject3",
        148,
        154,
        "RightToeBase",
        "source",
        "滑步还是换脚",
        "右踝与右脚尖在六帧内分别移动 98 和 97 mm。另一只脚的脚尖三维活动范围约 1.74 mm。文档版拦下六帧，当前版全留。对侧可能支撑，真实受力未知。",
    ),
    (
        "walk3_subject3",
        196,
        202,
        "LeftToeBase",
        "source",
        "对侧支撑也有疑问",
        "同一条步行。左脚尖移动 91 mm，右脚尖的活动范围约 24 mm，超过对侧稳定的 20 mm 描述条件。这个条件只用于解释，未参与两版决策。",
    ),
    (
        "run2_subject4",
        6018,
        6019,
        "RightFoot",
        "source",
        "断边和拒绝一帧有何区别",
        "右足局部旋转在一帧间变化约 64.1°。两版都在 6018 前切开。文档版仍保留 6018 这帧，当前版将它送审。",
    ),
    (
        "aiming1_subject1",
        3563,
        3565,
        "RightFoot",
        "source",
        "两版都发现换向",
        "右脚快速反向，两个质量模块都提示复核。位置变化很小，倍速和窗口选择都会影响肉眼判断。",
    ),
    (
        "walk2_subject3",
        3898,
        3899,
        "LeftToeBase",
        "missing",
        "两版都漏掉的隐性丢帧",
        "只删除第 3898 帧并重排时钟，两版都让左右端点连续通过。此处画出相邻帧的直线中点供对照。它与原左脚尖相差 62.39 mm，骨盆只差 0.65 mm。检测器没有看到这个中点。",
    ),
    (
        "obstacles1_subject2",
        102,
        105,
        "LeftFoot",
        "repeat",
        "重复三帧的取舍",
        "把 102 至 104 都替换成第 101 帧，身体点最大偏差 13.27 mm。文档版挡住三帧，当前版只作提示，R2 平地将三帧都留在长片中。",
    ),
    (
        "obstacles4_subject2",
        2143,
        2144,
        "RightForeArm",
        "rot_45",
        "一帧扭转波及前 71 秒",
        "给右前臂一个局部轴增加 45°。骨架点位移最大约 0.0034 mm，放大图显示局部坐标轴。文档版因重估地面连带复核前 2143 帧，当前版只复核改动帧。",
    ),
    (
        "obstacles4_subject3",
        1789,
        1796,
        "RightToeBase",
        "source",
        "参照区间边缘",
        "两种平地方案都留下这七帧。右脚仍在原来的低处，约 1816 帧出现下一次高位稳定落脚。拖动到高位查看。宽参照相交七帧不等于通过了整次上楼。",
    ),
    (
        "run1_subject5",
        3309,
        3312,
        "RightToeBase",
        "source",
        "接回三帧带来一段",
        "上轮步态在这里断开。整段 5 mm 试验接入三帧，使 [3271,3338) 连续 67 帧。人体合力解的逐轴位移上界为 4.051 mm。所有姿态仍是原始记录。",
    ),
    (
        "walk3_subject3",
        164,
        175,
        "LeftToeBase",
        "source",
        "两版都保留的近邻",
        "同一录制里选一段两版都保留的步行作为对照。看一下左右脚的交替顺序，再与前面的滑步提示比较。",
    ),
)
LABELS = {
    "doc": "文档质量",
    "now": "当前质量",
    "doc_native": "文档导出",
    "now_flat": "R2 平地",
    "incomplete": "上轮步态",
    "practical_solved5": "整段 5 mm",
}


def clips():
    with (DEST / "fragments.csv").open() as stream:
        yield from csv.DictReader(stream)


def bridge_checks():
    """Join only after testing on complete recordings. All replay poses stay unedited."""
    from scripts.noise_bridges import PANEL

    folder = DEST.parent / "run-noise"
    if not folder.exists():
        # The two optional tables are produced by the private paired-data study.
        return lambda *_: {}
    with (folder / "bridge_trials.csv").open(newline="") as stream:
        trials = [r for r in csv.DictReader(stream) if r["tier"] == "practical_solved5"]
    with (folder / "group_checks.csv").open(newline="") as stream:
        bounds = list(csv.DictReader(stream))
    data = {(int(r["group"]), r["calendar"]): r for r in bounds}
    signals = {(r["take"], int(r["start"]), int(r["end"]), r["condition"]): r for r in trials}
    require(len(data) == len(bounds) == 96 and len(signals) == len(trials) == 152, "replay summary")

    def check(idx, name, a, b, portions):
        estimates = []
        for mode in ("observed", "low3", "material", "half"):
            r = data[idx, mode]
            require((r["take"], int(r["start"]), int(r["end"])) == (name, a, b), "wrong clip")
            estimates.append([float(r["lower_mm"]), float(r["upper_mm"])])
        tests = []
        for i, j in portions:
            out = []
            for test in PANEL:
                r = signals[name, i, j, test]
                require(int(r["group"]) == idx, "incorrect replay id")
                out.append([int(r[k]) for k in ("connected", "in_long", "intact", "pressure0")])
            tests.append(out)
        return dict(bounds=estimates, tests=tests)

    return check


def bridge_playback(archive):
    """Compute the two foot height estimates and load evidence before cutting clips."""
    annotations = {r["take"]: unpack(r) for r in load(DEST, "doc-raw") if r["family"] == "run"}
    names = members(archive)
    source = list(clips())
    results = {}
    check = bridge_checks()
    with (DEST / "review_groups.csv").open(newline="") as stream:
        groups = list(csv.DictReader(stream))
    for row in load(DEST, "raw"):
        if row["family"] != "run":
            continue
        name = row["take"]
        selected = [g for g in groups if g["take"] == name]
        if not selected:
            continue
        m, _ = motion(archive, names[name])
        require(m.sha256 == row["sha256"], "recording mismatch")
        t = trace(m)
        np.testing.assert_array_equal(t.cuts, cuts(row))
        np.testing.assert_array_equal(t.contact, mask(row, "contact"))
        field = measures(t, 10)
        notice = pressure_check(t, field, minimum=0)
        fast = mask(row, "fast")
        flag = annotations[name]
        # Do not infer new segment boundaries by clipping the motion before analysis.
        decisions = {}
        for key in ["incomplete", "pressure0", "practical_solved5"]:
            y = np.zeros(row["n"], bool)
            for r in source:
                if r["take"] == name and r["variant"] == key:
                    y[int(r["start"]) : int(r["end"])] = True
            decisions[key] = y
        for g in selected:
            a, b = int(g["start"]), int(g["end"])
            sl = slice(a, b)
            require(
                decisions["practical_solved5"][sl].all() and not t.cuts[a + 1 : b].any(),
                "invalid full clip",
            )
            portions = [(a + i, a + j) for i, j in ranges(~decisions["pressure0"][sl])]
            require(" ".join(f"[{i},{j})" for i, j in portions) == g["intervals"], "different gap list")
            nav = []
            for i, j in portions:
                require(not decisions["incomplete"][i:j].any() and notice[i:j].any(), "unexplained gap")
                side = int(np.argmin(t.z[i]) % 2)
                nav.append([i, j, m.names.index(("LeftToeBase", "RightToeBase")[side])])
            points = m.xyz[sl].copy()
            points[:, :, :2] -= m.xyz[a, 0, :2]
            axis = points[-1, 0, :2] - points[0, 0, :2]
            tracks = {}

            def lane(key, title, y, cut):
                tracks[key] = dict(
                    label=title, keep=y[sl].astype(int).tolist(), cuts=np.flatnonzero(cut[sl]).tolist()
                )

            lane("doc", "文档质量", flag["doc"], flag["doc_cut"])
            lane("now", "当前质量", flag["now"], flag["now_cut"])
            lane("doc_native", "文档导出", flag["doc_native"], flag["doc_cut"])
            lane("now_flat", "R2 平地", flag["now_flat"], flag["now_cut"] | flag["floor_change"])
            for key, title in (
                ("incomplete", "上轮步态"),
                ("pressure0", "载荷复核"),
                ("practical_solved5", "整段 5 mm"),
            ):
                lane(key, title, decisions[key], t.cuts)
            lane("fast", "≥ 2 m/s", fast, t.cuts)
            lane("load", "载荷提示", notice, t.cuts)

            def values(x, scale=1.0):
                return [round(float(v) * scale, 4) if np.isfinite(v) else None for v in x[sl]]

            extra = int(g["added"])
            long = int(g["gain_long"])
            speedy = int(g["gain_sustained"])
            idx = int(g["group"])
            results[idx] = dict(
                take=name,
                start=a,
                lo=nav[0][0],
                hi=nav[0][1],
                mode="source",
                title=f"第 {idx:02} 组　{len(nav)} 处断口",
                note=(
                    f"相对额外载荷复核，整组补入 {extra} 帧，带入原有 {long - extra} 帧。"
                    f"满两秒多 {long * m.dt:.2f} 秒，持续快跑多 {speedy * m.dt:.2f} 秒。两者分开计数。"
                    f"全段质心每轴修正上界 {float(g['merged_upper_mm']):.3f} mm。"
                ),
                names=m.names,
                parents=[n.parent for n in m.nodes],
                dt=m.dt,
                angle=float(np.arctan2(axis[1], axis[0])),
                focus=nav[0][2],
                original=np.round(points * 1000, 3).tolist(),
                traces=tracks,
                bridges=dict(
                    index=idx,
                    gaps=nav,
                    **check(idx, name, a, b, portions),
                    sustained=speedy,
                    long=long,
                    plane=values(t.f["plane"], 1000),
                    low=values(t.low, 1000),
                    lower=values(t.low_min, 1000),
                    upper=values(t.low_max, 1000),
                    vertical=values(field.q[:, 2]),
                    side=t.side[sl].tolist(),
                ),
            )
    require(len(results) == len(groups), "missing review window")
    return [results[i] for i in range(1, len(groups) + 1)]


def produce(archive):
    records = {x["take"]: x for x in load(DEST, "doc-raw")}
    names = members(archive)
    run_spans = list(clips())
    run_edges = {r["take"]: cuts(r) for r in load(DEST, "raw") if r["family"] == "run"}
    for take, a, b, focus, mode, title, note in CHOICES:
        m, _ = motion(archive, names[take])
        require(m.sha256 == records[take]["source"], "mismatched source")
        start = a - 46
        end = b + 47
        sl = slice(start, end)
        f = m.names.index(focus)
        points = m.xyz[sl]
        shift = points[a - start, 0].copy()
        shift[2] = 0
        d = unpack(records[take])
        missing = mode == "missing"
        if mode == "source":
            shown = m
            flags = d.copy()
        else:
            shown, _ = intervene(m, np.array([a]), mode)
            flags, _, old = quality_pair(shown)
            native_views(shown, flags, old)
        on = np.arange(start, end, dtype=int)
        if missing:
            on[on > a] -= 1
        positions = shown.xyz[on].copy()
        if missing:
            positions[a - start] = (m.xyz[a - 1] + m.xyz[a + 1]) / 2
        series = {}
        for k, v in LABELS.items():
            if k in ("incomplete", "practical_solved5"):
                if not take.startswith("run") or mode != "source":
                    continue
                spans = [r for r in run_spans if r["take"] == take and r["variant"] == k]
                y = np.zeros(len(m.frames), bool)
                for r in spans:
                    y[int(r["start"]) : int(r["end"])] = True
                edge = run_edges[take]
            else:
                y = flags[k]
                edge = flags["doc_cut"] if k.startswith("doc") else flags["now_cut"]
                if k == "now_flat":
                    edge = edge | flags["floor_change"]
            count = y[on].astype(int)
            visible = edge[on].copy()
            if missing:
                count[a - start] = -1
                visible[a - start] = False
            series[k] = dict(label=v, keep=count.tolist(), cuts=np.flatnonzero(visible).tolist())
        if a == 164:
            require(
                all(flags[k][a:b].all() for k in ("doc", "now", "doc_native", "now_flat")),
                "control blocked",
            )
        if missing:
            for k in ("doc", "now", "doc_native", "now_flat"):
                require(flags[k][a - 1 : a + 1].all(), "unmatched seam")
        # Compute world-space bounds once. Use the motion direction for the initial view.
        axis = points[-1, 0, :2] - points[0, 0, :2]
        angle = np.arctan2(axis[1], axis[0]) if np.linalg.norm(axis) > 0.1 else 0.0
        speed = np.r_[0, np.linalg.norm(np.diff(points[:, f], axis=0), axis=1) * 1000]
        degrees = np.r_[0, np.rad2deg(np.linalg.norm(rotation_increment(m.local[sl, f]), axis=1))]

        def pos(pts):
            return np.round((pts - shift) * 1000, 3).tolist()

        def vectors(mat):
            return np.round(mat.transpose(0, 2, 1) * 120, 3).tolist()

        yield dict(
            take=take,
            start=start,
            lo=a,
            hi=b,
            mode=mode,
            title=title,
            note=note,
            names=m.names,
            parents=[n.parent for n in m.nodes],
            dt=m.dt,
            angle=float(angle),
            focus=f,
            original=pos(points),
            delta=np.round(np.linalg.norm(positions - points, axis=2).max(1) * 1000, 5).tolist(),
            edited=pos(positions) if mode != "source" else None,
            axes=vectors(m.world[sl, f]),
            other_axes=vectors(shown.world[on, f]) if mode == "rot_45" else None,
            metrics=dict(mm=np.round(speed, 3).tolist(), degrees=np.round(degrees, 3).tolist()),
            traces=series,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument(
        "--bridges",
        action="store_true",
        help="Review whole Run clips where the load veto affects continuous duration.",
    )
    args = p.parse_args()
    data = bridge_playback(args.archive) if args.bridges else list(produce(args.archive))
    tpl = Path(__file__).with_name("document_examples.html").read_text(encoding="utf-8")
    page = tpl.replace(
        "__CASES__",
        json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
            "<", r"\u003c"
        ),
    )
    output = ROOT / ".work/quality-examples" / ("bridges.html" if args.bridges else "index.html")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(page, encoding="utf-8")
    print(output, len(data), len(page))
