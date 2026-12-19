"""Build a standalone rule index. Only an ignored local copy can use the reviewed film."""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from pathlib import Path

if __package__:
    from .check_joint import ARMS, decode
    from .check_lafan import ROOT, digest, need, table, verify
else:
    from check_joint import ARMS, decode
    from check_lafan import ROOT, digest, need, table, verify

PROJECT = ROOT.parents[1]
VIDEO = "run-13-breaks.mp4"
MOVIE_SHA = "8201251899d3a22096dcd32c7fe3bb7f4b9d03d93236e4281db69ba7798bec5f"
# First original frame, number of source frames, representative source frame,
# and gap numbers in the sorted Run table. Each source frame occupies three video frames.
CHAPTERS = (
    (3112, 59, 3142, [750, 751], "侧向腾空，起落都被切断"),
    (2798, 59, 2827, [230], "六帧换脚，整段被筛"),
    (4166, 59, 4195, [1260], "快跑时双脚离地"),
    (1304, 59, 1333, [1535], "短暂离地与换脚"),
    (2440, 59, 2469, [691], "近地的虚拟脚跟"),
    (1320, 59, 1349, [1537], "脚尖贴地但速度过高"),
    (1242, 59, 1271, [71], "相邻抽查带来的冲突"),
    (3148, 59, 3177, [1191, 1192], "一次换脚，两个缺口"),
    (6024, 71, 6059, [1785], "长达 39 帧的支撑缺失"),
    (3965, 59, 3994, [349], "有触点，合力仍超限"),
    (3143, 59, 3172, [1190], "关节抖动进入质量复核"),
    (7061, 69, 7095, [489], "低速时的换层判定"),
    (2148, 59, 2177, [665], "原始切边的两侧保护"),
)
CODES = "keep empty supported spread nearby quality guard terrain".split()


def comparison(names, gaps):
    """Pack eight frame decisions in one byte, preserving the original clip references."""
    masks = decode()
    bits = []
    for name in names:
        decision = masks[name][0]
        packed = bytes(
            sum(v << i for i, v in enumerate(entry))
            for entry in zip(*(decision[k] for k in ARMS), strict=True)
        )
        bits.append(base64.b64encode(packed).decode("ascii"))
    data = {}
    events = {}
    for e in table("run-joint/events"):
        events[e["take"], e["start"]] = len(data)
        data[len(data)] = [
            int(e["start"]),
            int(e["end"]),
            int(e["free"]),
            int(e["high"]),
            float(e["fitted_rms_mm"]),
            float(e["joint_rms_mm"]),
        ]
    ledgers = {arm: [] for arm in ("base", "CJH")}
    for r in table("run-joint/gaps"):
        i = names.index(r["take"])
        a, b = int(r["start"]), int(r["end"])
        parent = next(j + 1 for j, g in enumerate(gaps) if g[0] == i and g[2] > a and g[1] < b)
        linked = [events[r["take"], u] for u in r["events"].split(",") if u]
        ok = sum(int(r[k + "_joined"]) << j for j, k in enumerate(ARMS))
        ledgers[r["arm"]].append([i, a, b, r["cause"], ok, parent, linked])
    summaries = [
        {k: int(r[k]) for k in ("clips", "short", "kept", "joined", "gain", "loss", "two_seconds")}
        for arm in ARMS
        for r in table("run-joint/summary")
        if r["family"] == "run" and r["arm"] == arm
    ]
    need(
        len(summaries) == 8
        and all(
            sum(r[4] >> j & 1 for r in ledgers["base"]) == s["joined"] for j, s in enumerate(summaries)
        ),
        "comparative ledger",
    )
    return dict(methods=ARMS, frames=bits, summary=summaries, rows=ledgers, events=list(data.values()))


def payload(local):
    verify(ROOT / "run", public=True)
    stats = table("run/takes")
    names = [r["take"] for r in stats]
    source = [[] for _ in names]
    for r in table("run/spans"):
        row = source[names.index(r["take"])]
        need(len(row) == int(r["start"]), "source index")
        row.extend(str(CODES.index(r["reason"])) * int(r["frames"]))
    need([len(x) for x in source] == [int(r["frames"]) for r in stats], "per-take coverage")
    data = sorted(table("run/gaps"), key=lambda r: (r["take"], int(r["start"])))
    gaps = []
    for r in data:
        t = names.index(r["take"])
        row = [t] + [
            int(r[k])
            for k in ("start", "end", "left", "right", "flight", "explicit_cut", "has_level_change")
        ]
        block = source[t][row[1] : row[2]]
        need(
            "0" not in block and all(block.count(str(i)) == int(r[k]) for i, k in enumerate(CODES) if i),
            "rule mismatch",
        )
        row.extend(float(r[k]) if r[k] else None for k in ("peak_mm", "min_force", "max_force"))
        gaps.append(row)
    chapters = []
    offset = 0
    for begin, n, focus, ids, label in CHAPTERS:
        g = gaps[ids[0] - 1]
        t, a, b = g[0], g[1], gaps[ids[-1] - 1][2]
        need(
            all(gaps[i - 1][0] == t for i in ids)
            and 0 <= begin <= a <= focus < b <= begin + n <= len(source[t]),
            "sample alignment",
        )
        need(source[t][focus] != "0", "missing focus")
        chapters.append([t, begin, n, offset, focus, ids, label])
        offset += n
    need(offset == 789 and len(gaps) == 1898, "film duration and audit count")
    return dict(
        names=names,
        chapters=chapters,
        source=["".join(r) for r in source],
        gaps=gaps,
        video=VIDEO if local else "",
        compare=comparison(names, gaps),
    )


def verify_movie(path, details):
    need(path.name == VIDEO and path.is_file() and digest(path) == MOVIE_SHA, "reviewed movie only")
    need((PROJECT / ".work").resolve() in path.resolve().parents, "local review stays in .work")
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_chapters",
                "-show_streams",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    (stream,) = meta["streams"]
    need(stream["r_frame_rate"] == "30/1" and int(stream["nb_frames"]) == 2367, "timing")
    need(len(meta["chapters"]) == len(CHAPTERS), "chapter count")
    for mark, (take, _, n, offset, _, ids, _) in zip(meta["chapters"], details["chapters"]):
        need(
            float(mark["start_time"]) == offset / 10 and float(mark["end_time"]) == (offset + n) / 10,
            "chapter length",
        )
        _, name, a, _ = mark["tags"]["title"].split(" ", 3)
        need(
            name == details["names"][take] and int(a) == details["gaps"][ids[0] - 1][1],
            "chapter reference",
        )


def build(movie=None, check=False):
    content = payload(movie is not None)
    if movie:
        verify_movie(movie, content)
    dest = movie.parent / "index.html" if movie else ROOT / "run-review.html"
    data = json.dumps(content, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("run_review.html").read_text("utf-8")
    need(template.count("/*RUN_DATA*/") == 1, "template")
    result = template.replace("/*RUN_DATA*/", data)
    if check:
        need(dest.read_text("utf-8") == result, "stale Run review")
    else:
        dest.write_text(result, encoding="utf-8")
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--movie", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    print(build(args.movie, args.check))
