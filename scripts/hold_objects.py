"""Check tracked original BVHs against the pinned Git LFS oids, optionally repair missing downloads.

Use on the dataset server only. A fresh checkout must already contain the upstream LFS pointers.
The alternate transfer endpoint is GitHub's public media route for the same immutable Git objects.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess as sp
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PREFIX = "data/bvh/100_percent_scale/"
REMOTE = "https://github.com/rai-opensource/hold.git"


def check_server(root, name, proxy):
    """The acquisition entrypoints are confined to the requested host and loopback proxy."""
    if (
        not proxy
        or not re.fullmatch(r"http://127\.0\.0\.1:\d+", proxy)
        or not 0 < int(proxy.rsplit(":", 1)[1]) < 65536
    ):
        raise ValueError("use a loopback server Mihomo proxy")
    if (
        Path.cwd().resolve() != Path("/data1/wang_hu/MotionClean")
        or root.resolve() != Path("/data1/wang_hu/dataset") / name
        or "172.16.77.62" not in sp.check_output(["hostname", "-I"], text=True).split()
    ):
        raise ValueError("downloads only on 62 in the dedicated dataset directory")


def git(root, *args, input=None):
    return sp.check_output(["git", "-C", str(root), "-c", "protocol.allow=never", *args], input=input)


def manifest(root):
    if git(root, "remote", "get-url", "origin").decode().strip() != REMOTE:
        raise ValueError("unexpected HOLD remote")
    version = git(root, "rev-parse", "HEAD").decode().strip()
    files = git(root, "ls-tree", "--name-only", "-rz", version, "--", PREFIX).decode().split("\0")
    files = [x for x in files if x.endswith(".bvh") and "mirror" not in x.lower()]
    if not files:
        raise ValueError("no tracked originals")
    entries = git(root, "cat-file", "--batch", input="".join(f"{version}:{p}\n" for p in files).encode())
    import io

    stream = io.BytesIO(entries)
    for name in files:
        _, kind, n = stream.readline().split()
        raw = stream.read(int(n))
        if stream.read(1) != b"\n" or kind != b"blob":
            raise ValueError(name)
        m = re.fullmatch(
            rb"version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d+)\n", raw
        )
        if not m or not re.fullmatch(r"[a-zA-Z0-9_./-]+", name) or ".." in Path(name).parts:
            raise ValueError(f"unsupported pointer {name}")
        yield dict(path=name, commit=version, sha256=m[1].decode(), bytes=int(m[2]))


def verified(path, r):
    if not path.is_file() or path.stat().st_size != r["bytes"]:
        return False
    with path.open("rb") as f:
        if not f.read(256).lstrip().startswith(b"HIERARCHY"):
            return False
        f.seek(0)
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest() == r["sha256"]


def hydrate(root, r, proxy):
    dst = root / r["path"]
    if verified(dst, r):
        return "verified"
    if not proxy:
        return "missing_or_mismatch"
    if dst.is_symlink() or (
        dst.exists() and (dst.stat().st_size > 256 or f"oid sha256:{r['sha256']}" not in dst.read_text())
    ):
        raise ValueError("refusing to replace non-pointer " + str(dst))
    cache = root / ".git/lfs/objects" / r["sha256"][:2] / r["sha256"][2:4] / r["sha256"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    part = cache.with_suffix(".part")
    if not cache.exists() and not part.exists() and dst.is_file():
        # A smudge of the exact pointer avoids git-lfs 3.0 enumerating every
        # out-of-scope blob in a partial clone. Keep the canonical LFS cache.
        try:
            sp.run(
                ["git-lfs", "smudge", r["path"]],
                cwd=root,
                input=dst.read_bytes(),
                stdout=sp.DEVNULL,
                stderr=sp.DEVNULL,
                env=dict(
                    os.environ,
                    HTTPS_PROXY=proxy,
                    HTTP_PROXY=proxy,
                    no_proxy="",
                    NO_PROXY="",
                    https_proxy=proxy,
                    http_proxy=proxy,
                    GIT_TERMINAL_PROMPT="0",
                    GIT_LFS_SKIP_SMUDGE="0",
                    GIT_CONFIG_COUNT="4",
                    GIT_CONFIG_KEY_0="credential.helper",
                    GIT_CONFIG_VALUE_0="",
                    GIT_CONFIG_KEY_1="http.proxy",
                    GIT_CONFIG_VALUE_1=proxy,
                    GIT_CONFIG_KEY_2="lfs.activitytimeout",
                    GIT_CONFIG_VALUE_2="45",
                    GIT_CONFIG_KEY_3="lfs.transfer.maxretries",
                    GIT_CONFIG_VALUE_3="2",
                ),
                check=True,
                timeout=1800,
            )
        except (sp.CalledProcessError, sp.TimeoutExpired):
            pass
    if not cache.exists():
        if not verified(part, r):
            url = f"https://media.githubusercontent.com/media/rai-opensource/hold/{r['commit']}/{r['path']}"
            sp.run(
                [
                    "curl",
                    "-q",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "--proxy",
                    proxy,
                    "--noproxy",
                    "",
                    "--connect-timeout",
                    "12",
                    "--retry",
                    "2",
                    "--speed-limit",
                    "8192",
                    "--speed-time",
                    "30",
                    "--max-time",
                    "1800",
                    "-C",
                    "-",
                    "-o",
                    str(part),
                    url,
                ],
                check=True,
            )
        if not verified(part, r):
            raise ValueError("LFS payload integrity " + r["path"])
        if not cache.exists():
            part.rename(cache)
    if not verified(cache, r):
        raise ValueError("corrupt local LFS cache")
    tmp = dst.with_suffix(".bvh.part")
    with tmp.open("wb") as f:
        sp.run(
            ["git", "-C", str(root), "-c", "credential.helper=", "lfs", "smudge", r["path"]],
            input=git(root, "show", r["commit"] + ":" + r["path"]),
            stdout=f,
            env=dict(
                os.environ,
                HTTPS_PROXY=proxy,
                HTTP_PROXY=proxy,
                no_proxy="",
                NO_PROXY="",
                https_proxy=proxy,
                http_proxy=proxy,
                GIT_TERMINAL_PROMPT="0",
                GIT_LFS_SKIP_SMUDGE="0",
            ),
            check=True,
        )
    if not verified(tmp, r):
        raise ValueError("checkout failure " + r["path"])
    tmp.replace(dst)
    return "hydrated"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--fetch-via", help="local server Mihomo proxy URL")
    p.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.root.resolve()
    if args.fetch_via:
        check_server(root, "hold", args.fetch_via)
    if args.output.exists():
        raise FileExistsError(args.output)
    items = sorted(manifest(root), key=lambda r: r["bytes"])
    print("originals", len(items), sum(r["bytes"] for r in items), flush=True)

    def one(r):
        try:
            state = hydrate(root, r, args.fetch_via)
        except (OSError, sp.CalledProcessError, ValueError) as exc:
            state = "failed:" + type(exc).__name__
        print(r["path"], state, flush=True)
        return state

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, items))
    for r in items:
        r["verified"] = verified(root / r["path"], r)
    with args.output.open("x") as f:
        json.dump(items, f, indent=2)
    ok = sum(r["verified"] for r in items)
    print("verified", ok, "/", len(items))
    return int(ok != len(items))


if __name__ == "__main__":
    raise SystemExit(main())
