"""Resume the first public Zenodo archive. Confirm every byte range and final digest."""

import re
import shutil
import subprocess
import sys
import zipfile
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__:
    from .hold_objects import check_server
else:
    from hold_objects import check_server

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Motion-Curation-v3"))
import prepare_open_data as data

NAME = "measurement_data_1_to_17.zip"
SIZE = 7259126563
CHUNK = 64 << 20


def fetch(root, workers, proxy):
    check_server(root, "kuopio", proxy)
    root.mkdir(parents=True, exist_ok=True)
    for name in ("readme.txt", "info_participants.xlsx"):
        target = root / name
        if target.exists():
            data.check_payload(target, name)
            continue
        part = root / (name + ".part")
        subprocess.run(
            [
                "curl",
                "-q",
                "-fsSL",
                "--proxy",
                proxy,
                "--noproxy",
                "",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--connect-timeout",
                "15",
                "--max-time",
                "120",
                "--retry",
                "2",
                "-C",
                "-",
                "-o",
                str(part),
                data.BASE + name + "?download=1",
            ],
            check=True,
        )
        data.check_payload(part, name)
        part.rename(target)
    target = root / NAME
    if target.exists():
        data.check_payload(target, NAME)
        return
    partial = root / (NAME + ".part")
    chunks = root / ".chunks"
    chunks.mkdir(exist_ok=True)
    start = partial.stat().st_size if partial.exists() else 0
    if start > SIZE:
        raise ValueError("oversized partial archive")
    if start >= 4:
        with partial.open("rb") as f:
            if f.read(4) != b"PK\x03\x04":
                raise ValueError("not a ZIP")
    if shutil.disk_usage(root).free < SIZE - start + workers * CHUNK:
        raise OSError("insufficient space")

    def get(a):
        b = min(SIZE, a + CHUNK)
        p = chunks / f"{a}-{b}.part"
        header = p.with_suffix(".headers")
        if not p.exists() or p.stat().st_size != b - a:
            subprocess.run(
                [
                    "curl",
                    "-q",
                    "-fsSL",
                    "--proxy",
                    proxy,
                    "--noproxy",
                    "",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--retry",
                    "4",
                    "--connect-timeout",
                    "15",
                    "--max-time",
                    "240",
                    "--range",
                    f"{a}-{b - 1}",
                    "-D",
                    str(header),
                    "-o",
                    str(p),
                    data.BASE + NAME + "?download=1",
                ],
                check=True,
            )
        matches = re.findall(r"(?im)^Content-range:\s*bytes (\d+)-(\d+)/(\d+)", header.read_text())
        if not matches or tuple(map(int, matches[-1])) != (a, b - 1, SIZE) or p.stat().st_size != b - a:
            raise ValueError(f"unexpected range response {a} {b}")
        return p, header

    with partial.open("ab") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        starts = range(start, SIZE, CHUNK)
        # Bound the number of outstanding requests and temporary disk use.
        for i in range(0, len(starts), workers):
            for a, (p, header) in zip(starts[i : i + workers], pool.map(get, starts[i : i + workers])):
                if out.tell() != a:
                    raise RuntimeError("inconsistent offset")
                with p.open("rb") as src:
                    shutil.copyfileobj(src, out, 1 << 20)
                out.flush()
                print(out.tell(), "/", SIZE, flush=True)
                p.unlink()
                header.unlink()
    data.check_payload(partial, NAME)
    with zipfile.ZipFile(partial) as z:
        if not any("/mocap/" in n.lower() and n.lower().endswith(".c3d") for n in z.namelist()):
            raise ValueError("no mocap payload")
    partial.rename(target)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fetch-via", required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = p.parse_args()
    fetch(args.root, args.workers, args.fetch_via)
