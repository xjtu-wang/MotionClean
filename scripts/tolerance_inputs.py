"""Pack numeric experiment records, without simulator logs, BVHs, weights or trajectories."""

from __future__ import annotations

import argparse
import json
import lzma
from pathlib import Path

import numpy as np

from motionclean.tolerance_segments import (
    bridge_windows,
    complete_clips,
    read,
    requests,
    selection,
)
from scripts.run_tolerance_tracker import CHECKPOINT, EVALUATOR, SOURCE

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "evidence/lafan/run-tolerance"
STRICT = ROOT / "evidence/lafan/run-gait-final/cycle_all.csv"

COUNTS = {
    "raw": 21,
    "lp": 3483,
    "merged": 632,
    "ik": 2662,
    "batch": 4200,
    "single": 4200,
    "controls": 1250,
    "inject": 64,
    "verify": 1271,
}
# Output panel, condition/method combinations, windows in each, trials under DR.
BENCH = {
    "extended": ("clean", 2, 240, 6),
    "eight": ("clean", 2, 118, 10),
    "long": ("clean", 2, 30, 16),
    "human": ("human", 28, 48, 10),
    "after": ("height", 28, 48, 10),
    "init": ("init", 14, 271, 10),
    "accepted": ("complete", 4, 275, 8),
    "aligned": ("aligned", 6, 275, 12),
    "onset": ("onset", 28, 6, 96),
    "robot": ("robot", 8, 275, 12),
}


DOCUMENT = {
    "raw": 77,
    "feet": 77,
    "originals": 924,
    "aligned": 64,
    "controls": 1250,
    "slide": 144,
    "hold": 90,
    "single": 462,
    "edges": 462,
    "context": 8,
    "isolated": 1386,
    "repeat": 462,
    "tempo": 79,
    "thresholds": 409,
    "fresh": 539,
    "chain": 32,
}


def require(value, message):
    if not value:
        raise ValueError(message)


def strict_rows():
    import csv

    with STRICT.open(newline="") as f:
        return list(csv.DictReader(f))


def schedules(raw, gaps, merged):
    """Use only the frozen native interval experiment to schedule G1 trials."""
    clips = complete_clips(raw, strict_rows(), gaps, merged)
    orders = selection(clips)
    corrected = {}
    for r in raw:
        if r["family"] != "run":
            continue
        name = r["take"]
        corrected[name] = []
        for a, b in orders[name]:
            offsets = [
                dz for k in ("ceiling", "original") for i, j, dz in r["spans"][k] if i <= a and b <= j
            ]
            require(offsets and np.ptp(offsets) < 1e-9, "mixed floor")
            corrected[name].append([a, b, offsets[0]])
    onset = {}
    for (name, a, b), tags in sorted(clips.items()):
        if ("sustained", "practical_wide_solved5") not in tags or b - a < 64:
            continue
        parents = [
            i
            for (t, i, j), scopes in clips.items()
            if t == name and i <= a and b <= j and ("mixed", "practical_wide_solved5") in scopes
        ]
        require(len(parents) == 1, "non-unique parent")
        if parents[0] <= a - 6:
            onset.setdefault(name, []).append([parents[0], a, b])
    return dict(init=selection(bridge_windows(raw)), complete=orders, aligned=corrected, onset=onset)


def packed(stream):
    # One xz stream per experiment supports verification with limited RAM.
    compressor = lzma.LZMACompressor(preset=3)
    buf = bytearray()
    for item in stream:
        string = json.dumps(item, separators=(",", ":"), allow_nan=False)
        buf.extend(compressor.compress(string.encode("utf-8") + b"\n"))
    buf.extend(compressor.flush())
    return bytes(buf)


def load(folder, key):
    with lzma.open(folder / "measures" / (key + ".jsonl.xz"), "rt") as f:
        return [json.loads(line) for line in f]


def bits(string, n):
    y = np.unpackbits(np.frombuffer(bytes.fromhex(string), np.uint8))
    require(0 <= len(y) - n < 8 and not y[n:].any(), "invalid packed mask")
    return y[:n].astype(bool)


def reports(file, prefix="REPORT"):
    with file.open() as f:
        for line in f:
            if line.startswith(prefix + " "):
                yield json.loads(line[len(prefix) + 1 :])


def collect(work, folder):
    out = folder / "measures"
    out.mkdir(parents=True, exist_ok=False)

    def save(key, stream, n):
        data = list(stream)
        require(len(data) == n, f"{key} incomplete {len(data)}/{n}")
        (out / (key + ".jsonl.xz")).write_bytes(packed(data))

    for key, n in COUNTS.items():
        save(key, read(work / f"tol2-{key}.jsonl"), n)
    save("windows", read(work / "tracker-com.jsonl"), 668)
    for k, (_, n, _, _) in BENCH.items():
        save("g1-" + k, reports(work / f"tracker-{k}.log"), n)
    save("g1-feet", reports(work / "tracker-feet.log", "SOLE"), 275)
    save("g1-floor", reports(work / "tracker-robot.log", "FLOOR"), 275)
    save("g1-start", reports(work / "tracker-start.log", "RESET"), 42)
    for key, n in DOCUMENT.items():
        version = 2 if key == "raw" else 1
        save("doc-" + key, read(work / f"doc-{key}{version}.jsonl"), n)


def validate_report(key, records):
    panel, count, windows, trials = BENCH[key]
    out = {}
    random = {}
    for r in records:
        tag = (r["condition"], r["method"])
        require(
            r["source"] == SOURCE and r["controller"] == CHECKPOINT and r["evaluator"] == EVALUATOR,
            "different source, controller or evaluator",
        )
        require(
            r["solver"] == "extended"
            and r["setup"]["iterations"] == 40
            and r["setup"]["linesearch"] == 80,
            "different MuJoCo configuration",
        )
        require(tag not in out and tag[0] in ("dr", "nominal"), "duplicate or unknown method")
        require(r["panel"] == panel and len(r["targets"]) == windows, "wrong panel")
        if key != "onset":
            require(len(r["parity"]) == 4 and max(r["parity"]) < 1e-5, "retarget mismatch")
        repeat = trials if tag[0] == "dr" else 1
        require(r["trials"] == repeat, "wrong trial count")
        match = (r["seed"], r["xi"])
        require(random.setdefault(tag[0], match) == match, "unpaired randomization")
        target = r["targets"]
        lengths = np.broadcast_to(r["frames"], (windows,))
        fail = np.array([x[4] for x in target])
        reason = np.array([x[5] for x in target])
        errors = np.array([x[6] for x in target])
        require(
            fail.shape == reason.shape == (windows, repeat)
            and np.all((fail == -1) == (reason == 0))
            and ((fail == -1) | ((fail > 0) & (fail < lengths[:, None]))).all(),
            "failure log",
        )
        require(
            np.isfinite(errors).all() and errors.shape == (windows, repeat, 7) and (errors >= 0).all(),
            "invalid tracking errors",
        )
        spans = [tuple(x[:3]) for x in target]
        require(
            len(set(spans)) == windows
            and all(
                b > a and length == 1 + (b - a - 1) * 50 // 30
                for (_, a, b), length in zip(spans, lengths, strict=True)
            ),
            "unexpected clock",
        )
        out[tag] = r
    require(len(out) == count, "missing reports")
    require(
        {m for c, m in out if c == "nominal"} == {m for c, m in out if c == "dr"}, "unpaired conditions"
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, help="directory of numeric logs")
    p.add_argument("--plan", choices=("groups", "init", "complete", "aligned", "onset"))
    p.add_argument("--folder", type=Path, default=DEST)
    args = p.parse_args()
    if args.plan:

        def get(k):
            return list(read(args.work / f"tol2-{k}.jsonl"))

        if args.plan == "groups":
            result = requests(get("raw"), get("lp"))
        else:
            result = schedules(get("raw"), get("lp"), get("merged"))[args.plan]
        print(json.dumps(result, separators=(",", ":")))
    else:
        collect(args.work, args.folder)


if __name__ == "__main__":
    main()
