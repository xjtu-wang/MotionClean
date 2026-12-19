"""Audit a review batch and package media without exporting the evaluation keys."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from PIL import Image

from .core import digest, encode, read, rows, write
from .inventory import environment, frozen, parallel
from .render import H, W, probe, video_indices

PUBLIC = {
    "case_id",
    "render_status",
    "start",
    "end",
    "dt",
    "views",
    "keys",
    "overview_frames",
    "extended_frames",
    "detail_frames",
    "scale_px_m",
    "detail_scale_px_m",
}
BASE = {"index.html", "index.jsonl", "SOURCES.md", "batch.json"}
DESK = {
    "agent_lock.json",
    "agent_lock.jsonl",
    "agent_review.jsonl",
    "cases.csv",
    "report.json",
    "raw/index.jsonl",
}
MAP = {
    "case_id",
    "start",
    "end",
    "source_frames",
    "source_time_s",
    "source_dt",
    "video_fps",
    "speed",
    "sha256",
    "decoded_frames",
    "all_source_frames",
    "scale_px_m",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_movie(folder, name, case):
    path = folder / (name + ".mp4")
    meta = read(folder / (name + ".json"))
    require(set(meta) == MAP and meta["case_id"] == case["case_id"], "bad map fields")
    a, b = meta["start"], meta["end"]
    dt = case["dt"]
    covers = (
        a <= case["start"] < case["end"] <= b
        if name == "extended"
        else case["start"] <= a < b <= case["end"]
    )
    require(covers and meta["source_dt"] == dt, "clock or range mismatch")
    source = np.arange(a, b)
    slow = name not in ("overview", "extended")
    expected = source[video_indices(source * dt, slow)].tolist()
    require(
        meta["source_frames"] == expected
        and np.allclose(meta["source_time_s"], np.array(expected) * dt, rtol=0, atol=1e-8),
        "source map mismatch",
    )
    require(
        not slow or (meta["all_source_frames"] and len(set(expected)) == b - a), "missing slow sample"
    )
    require(
        meta["video_fps"] == 30 and probe(path) == len(expected) == meta["decoded_frames"],
        "decoded count mismatch",
    )
    require(meta["sha256"] == digest(path), "movie content changed")
    if name != "hypothesis":
        require(case[name + "_frames"] == expected, "player mapping differs")
    return len(expected)


def validate_case(job):
    folder, case, blind = job
    uid = case["case_id"]
    require(re.fullmatch(r"C[0-9A-F]{9}", uid), "invalid anonymous ID")
    if case["render_status"] == "render_error":
        require(set(case) <= {"case_id", "render_status", "error"}, "unexpected error data")
        return [], Counter(render_error=1)
    require(
        case["render_status"] == "passed" and set(case) == (PUBLIC if blind else PUBLIC | {"evidence"}),
        "private or missing case fields",
    )
    raw = Path(uid) if blind else Path("raw") / uid
    allowed = []
    count = Counter(cases=1)
    for name in ["overview", "detail"] + (["extended"] if case["extended_frames"] else []):
        count["decoded_frames"] += validate_movie(folder / raw, name, case)
        count["videos"] += 1
        allowed.extend([raw / (name + s) for s in [".mp4", ".json"]])
    mid = case["keys"][2]["frame"]
    require(
        [r["frame"] for r in case["keys"]] == list(range(mid - 2, mid + 3)), "not a five-frame series"
    )
    for i, r in enumerate(case["keys"]):
        require(
            set(r) == {"frame", "file", "sha256"}
            and r["file"] == f"frame-{i}.png"
            and r["frame"] in case["detail_frames"],
            "key map mismatch",
        )
        p = raw / r["file"]
        require(digest(folder / p) == r["sha256"], "image content changed")
        with Image.open(folder / p) as image:
            require(image.size == (W, H) and image.format == "PNG", "invalid key image")
            image.verify()
        allowed.append(p)
        count["key_images"] += 1
    if not blind:
        if case["evidence"]["overlay"]:
            rel = Path("overlays") / uid
            require(case["evidence"]["overlay"] == str(rel) + "/", "unrecognized overlay path")
            count["decoded_frames"] += validate_movie(folder / rel, "hypothesis", case)
            count["videos"] += 1
            with Image.open(folder / rel / "evidence.png") as image:
                require(image.size == (W, H + 295), "invalid evidence panel")
                image.verify()
            count["evidence_panels"] += 1
            allowed.extend(rel / p for p in ("hypothesis.json", "hypothesis.mp4", "evidence.png"))
        else:
            count["overlay_error"] += 1
    return [str(p) for p in allowed], count


def verify_batch(folder, blind, workers=1):
    batch = read(folder / "batch.json")
    media = list(rows(folder / "index.jsonl"))
    require(
        batch["blind"] == blind
        and batch["count"] == len(media)
        and batch["index_hash"] == digest(folder / "index.jsonl"),
        "batch provenance mismatch",
    )
    require(len({r["case_id"] for r in media}) == len(media), "duplicate ID")
    expected = hashlib.sha256(encode([blind, media]).encode()).hexdigest()[:14]
    require(batch["package_id"] == expected, "batch content mismatch")
    html = (folder / "index.html").read_text(encoding="utf-8")
    data = json.loads(
        html.split('<script id="dataset" type="application/json">')[1].split("</script>")[0]
    )
    require(
        data["cases"] == media
        and data["package_id"] == expected
        and data["prefix"] == ("" if blind else "raw/"),
        "player does not match index",
    )
    if blind:
        require(
            "evaluation_only" not in html
            and "agent_review" not in html
            and "development_key" not in html,
            "private data in player",
        )
    else:
        require(
            read(folder / "agent_lock.json")["sha256"] == digest(folder / "agent_lock.jsonl"),
            "changed observations",
        )
        require(
            [r["case_id"] for r in rows(folder / "agent_review.jsonl")] == [r["case_id"] for r in media],
            "incomplete review index",
        )
    files = BASE.copy() if blind else BASE | DESK
    counts = Counter()
    for paths, totals in parallel(validate_case, [(folder, r, blind) for r in media], workers):
        files.update(paths)
        counts.update(totals)
    if blind:
        actual = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file() or p.is_symlink()}
        require(actual == files, "unexpected or missing file in the blind batch")
    for name in files:
        require(
            (folder / name).resolve() == folder.resolve() / name and (folder / name).is_file(),
            "unsafe media path",
        )
    return sorted(files), dict(counts)


def verify_partitions(run, review, desk):
    meta = {m["id"]: m for m in frozen(run)}
    private = review / "evaluation_only"
    used = set()
    ids = set()
    protocol = read(private / "protocol.json")
    require(
        protocol["snapshot"]
        == digest(run / "scans" / read(desk / "report.json")["tag"] / "checksums.json"),
        "snapshot mismatch",
    )
    for group, kind, folder in [
        ("development", "development", desk),
        ("test", "blind", review / "blind"),
    ]:
        key_path = private / (group + "_key.jsonl")
        require(protocol["keys"][group] == digest(key_path), "changed anonymous mapping")
        key = list(rows(key_path))
        public = {r["case_id"]: r for r in rows(folder / "index.jsonl")}
        require(
            len(key) == len(public) and {v["case_id"] for v in key} == set(public),
            "batch differs from selection",
        )
        parents = set()
        for row in key:
            m = meta[row["id"]]
            require(
                m["split"] == row["split"] == group and m["sha256"] == row["sha256"],
                "selection crosses a partition",
            )
            parents.add(m["parent_take"])
            r = public[row["case_id"]]
            if r["render_status"] == "passed":
                require(
                    all(r[k] == row[k] for k in ("start", "end", "dt"))
                    and r["keys"][2]["frame"] == row["peak"],
                    "unrelated frame map",
                )
        require(not parents & used and not ids & public.keys(), "blind and development overlap")
        used |= parents
        ids.update(public)
        require(
            read(private / "render_status.json")[kind]["index_sha256"]
            == digest(review / kind / "index.jsonl"),
            "changed media index",
        )
    return True


def package(run, review, desk, out, workers):
    verify_partitions(run, review, desk)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(environment=environment(), partitions_disjoint=True, batches={})
    for name, folder, blind in (("development", desk, False), ("blind", review / "blind", True)):
        if blind and not (folder / "index.jsonl").stat().st_size:
            continue
        files, counts = verify_batch(folder, blind, workers)
        archive = out / ("MotionClean-" + name + ".zip")
        checks = {p: digest(folder / p) for p in files}
        with ZipFile(archive, "x", compression=ZIP_STORED) as zipped:
            for p in files:
                zipped.write(folder / p, arcname=name + "/" + p)
            zipped.writestr(name + "/SHA256SUMS", "".join(f"{v}  {p}\n" for p, v in checks.items()))
        with ZipFile(archive) as zipped:
            require(zipped.testzip() is None, "bad archive")
        report["batches"][name] = dict(
            **counts,
            files=len(files),
            sha256=digest(archive),
            bytes=archive.stat().st_size,
            package_id=read(folder / "batch.json")["package_id"],
        )
        print(name, counts, flush=True)
    write(out / "receipt.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "review", "desk", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = p.parse_args()
    package(**vars(args))
