"""Plan / fetch / check motion-curation datasets on Linux. Python 3.9+.
No network writes or downloads without 'fetch'. Only fetch for permitted uses.
Examples:
  python prepare_open_data.py plan hold kuopio
  python prepare_open_data.py fetch hold --root /data/motion
  python prepare_open_data.py check hold --root /data/motion
Requires curl for Kuopio, git and git-lfs for HOLD. No credentials are collected.
"""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import zipfile

HOLD = "https://github.com/rai-opensource/hold.git"
BASE = "https://zenodo.org/records/10559504/files/"
# Original Zenodo checksums, for transfer integrity only.
CHECKSUMS = {
    "readme.txt":"347ea503f7a19dd6b4f994b083cee6c3",
    "info_participants.xlsx":"013c2dc43224098bdd9ed94885146e50",
    "measurement_data_1_to_17.zip":"edab84684570169b3f0d239b2d9fa629",
}
ARCHIVES = {"kuopio":[BASE+n+"?download=1" for n in CHECKSUMS]}
NOTES = {
    "hold":"CC BY 4.0. Retain attribution. Git LFS, original-scale non-mirrored BVH.",
    "kuopio":"CC BY 4.0. Retain attribution. 7.3 GB first archive plus metadata.",
}


def check_payload(path, name):
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    if digest.hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Zenodo checksum mismatch at {path}. Inspect file before retry.")
    if name.endswith((".zip",".xlsx")):
        with zipfile.ZipFile(path) as archive:
            if not archive.namelist():
                raise ValueError("Empty archive")
    print("Checked", name, digest.hexdigest())


def get_file(root, url, fetch):
    dst = root / url.split("/")[-1].split("?")[0]
    if dst.exists() or not fetch:
        return check_payload(dst,dst.name)
    root.mkdir(parents=True,exist_ok=True)
    part = dst.with_name(dst.name+".part")
    subprocess.run(["curl","--proto","=https","--proto-redir","=https","-fL","--retry","3",
                    "--connect-timeout","30","-C","-","-o",str(part),url],check=True)
    check_payload(part,dst.name)
    part.rename(dst)


def hold(root, fetch):
    if fetch and not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git","clone","--depth","1",HOLD,str(root)],
                       check=True,env=dict(os.environ,GIT_LFS_SKIP_SMUDGE="1"))
    if not (root/".git").is_dir():
        raise ValueError("Expected a dedicated HOLD Git checkout at "+str(root))
    git = ["git","-C",str(root)]
    if fetch:
        if subprocess.check_output(git+["remote","get-url","origin"],text=True).strip()!=HOLD:
            raise ValueError("Unexpected Git remote. Use a fresh destination.")
        subprocess.run(git+["lfs","install","--local"],check=True)
        subprocess.run(git+["lfs","pull","-I","data/bvh/100_percent_scale/**",
                            "-X","**/*_mirrored.bvh"],check=True)
    folder = root/"data/bvh/100_percent_scale"
    tracked = subprocess.check_output(git+["ls-files","-z","--","data/bvh/100_percent_scale"],text=True)
    files = [root/p for p in tracked.split("\0") if p.endswith(".bvh") and not p.endswith("_mirrored.bvh")]
    if not files:
        raise ValueError("No original BVH tracked at "+str(folder))
    for p in files:
        with p.open("rb") as stream:
            if b"HIERARCHY" not in stream.read(256):
                raise ValueError("Missing BVH header (possible LFS pointer): "+str(p))
    print("BVH headers OK", len(files), "commit",
          subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip())


def main():
    p=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode",choices=("plan","fetch","check"))
    p.add_argument("datasets",nargs="+",choices=list(NOTES))
    p.add_argument("--root",type=Path,default=Path("motion_data"))
    args=p.parse_args()
    errors=[]
    for name in dict.fromkeys(args.datasets):
        folder=args.root.expanduser().resolve()/name
        print(name, NOTES[name], flush=True)
        for url in ARCHIVES.get(name,[HOLD]):
            print(args.mode, url, "under", folder, flush=True)
            if args.mode=="plan":
                continue
            try:
                if name=="hold":
                    hold(folder,args.mode=="fetch")
                else:
                    get_file(folder,url,args.mode=="fetch")
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError, zipfile.BadZipFile) as e:
                errors.append((url,str(e)))
                print("FAILED",url,e,file=sys.stderr)
    return int(bool(errors))


if __name__=="__main__":
    sys.exit(main())
