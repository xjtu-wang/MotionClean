"""Publish the local Git snapshot to a Git-free test directory on 62."""

import hashlib
import io
import json
import subprocess as sp
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST = "wang_hu@172.16.77.62"
REMOTE = "/data1/wang_hu/MotionClean"
# No shell interpolation of file names. Only replace previously deployed code
# when it still matches the last snapshot, never data or experiments.
RECEIVE = """
import sys,json,pathlib,hashlib,tarfile
base=pathlib.Path.cwd()
assert str(base)=="/data1/wang_hu/MotionClean"
work=base/".work"
work.mkdir(exist_ok=True)
state=work/"deployment.json"
last=json.loads(state.read_text()) if state.exists() else {"files":{}}
with tarfile.open(mode="r|*",fileobj=sys.stdin.buffer) as archive:
    snapshot=json.load(archive.extractfile(archive.next()))
    pending={}
    for name,hashcode in snapshot["files"].items():
        item=archive.next()
        dest=base/name
        if (not item.isfile() or item.name!=name or dest.resolve()!=dest or
            not dest.is_relative_to(base) or ".." in dest.parts or
            pathlib.Path(name).parts[0] in {".git",".work","data","runs",".venv"}):
            raise ValueError(name)
        new=archive.extractfile(item).read()
        if hashlib.sha256(new).hexdigest()!=hashcode:
            raise ValueError("transfer mismatch "+name)
        if dest.exists():
            old=hashlib.sha256(dest.read_bytes()).hexdigest()
            if old==hashcode:
                continue
            if old!=last["files"].get(name):
                raise ValueError("unexpected remote edit "+name)
        pending[dest]=new
for name,old in last["files"].items():
    if name not in snapshot["files"]:
        path=base/name
        if path.is_file() and path.resolve()==path and path.is_relative_to(base) and hashlib.sha256(path.read_bytes()).hexdigest()==old:
            backup=work/"retired"/last["commit"]/name
            backup.parent.mkdir(exist_ok=True,parents=True)
            path.rename(backup)
for dest,new in pending.items():
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_bytes(new)
for name,code in snapshot["files"].items():
    if hashlib.sha256((base/name).read_bytes()).hexdigest()!=code:
        raise ValueError(name)
state.write_text(json.dumps(snapshot,indent=2))
print(snapshot["commit"],len(snapshot["files"]),"verified",len(pending),"updated")
"""


def git(*args):
    return sp.check_output(["git", *args], cwd=ROOT)


def deploy():
    import shlex

    commit = git("rev-parse", "HEAD").decode().strip()
    files = {}
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", commit))) as source:
        for member in source:
            if member.isfile():
                files[member.name] = source.extractfile(member).read()
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    output = {"deployment.json": json.dumps(dict(commit=commit, files=manifest)).encode(), **files}
    with sp.Popen(
        ["ssh", HOST, "cd " + REMOTE + " && python3 -c " + shlex.quote(RECEIVE)], stdin=sp.PIPE
    ) as proc:
        with tarfile.open(mode="w|gz", fileobj=proc.stdin) as tar:
            for name, data in output.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        proc.stdin.close()
        if proc.wait():
            raise SystemExit(proc.returncode)


if __name__ == "__main__":
    deploy()
