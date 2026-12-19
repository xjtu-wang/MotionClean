"""Local regression. No network required. Run from the extracted directory."""
from pathlib import Path
import json,zipfile,subprocess as sp,tempfile,hashlib
from types import SimpleNamespace
import numpy as np
import render_review as r
import prepare_open_data as d
import check_dynamic_support as c

def git(root,*args):
    sp.run(["git","-C",str(root),*args],check=True)

def verify():
    c.main()
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td)
        git(tmp,'init','-q')
        loc=tmp/"data/bvh/100_percent_scale"
        loc.mkdir(parents=True)
        (loc/"demo.bvh").write_text("HIERARCHY\n")
        (loc/"demo_mirrored.bvh").write_text("ignored")
        git(tmp,'add','data')
        git(tmp,'-c','user.name=test','-c','user.email=test@example.com','commit','-qm','fixture')
        d.hold(tmp,False)
        (loc/"demo.bvh").write_text("version https://git-lfs.github.com/spec/v1")
        try:d.hold(tmp,False)
        except ValueError:pass
        else:raise AssertionError('LFS pointer accepted')
        sample=tmp/"mock.zip"
        with zipfile.ZipFile(sample,'w') as z:z.writestr("test","test")
        d.CHECKSUMS[sample.name]=hashlib.md5(sample.read_bytes(),usedforsecurity=False).hexdigest()
        d.check_payload(sample,sample.name)
        sample.write_bytes(b"broken")
        try:d.check_payload(sample,sample.name)
        except ValueError:pass
        else:raise AssertionError('corrupt archive accepted')
        src=Path("synthetic.bvh")
        nodes,rows,n,dt=r.read_bvh(src)
        data=np.array([[float(x) for x in row.split()] for row in rows])
        assert len(rows)==n==360 and abs(dt*120-1)<1e-7
        tips=[j for j,b in enumerate(nodes) if b[0].endswith("Ankle_tip")]
        poses=np.array([r.fk(nodes,v,1.0,"Z") for v in data])
        assert np.allclose(poses[:,tips,2],0,atol=1e-6)
        assert np.max(np.abs(poses[145,tips,1]-poses[144,tips,1]-.27)) < 1e-6
        for slow in [True,False]:
            target=tmp/("slow.mp4" if slow else "normal.mp4")
            r.render(SimpleNamespace(src=src,out=target,start=90,stop=210,up="Z",floor=0,
                                     scale=1,slow=slow,case="SYNTHETIC   01"))
            mapping=json.loads(target.with_suffix(".json").read_text())["source_frames"]
            assert mapping==list(range(90,210,1 if slow else 4))
            assert (145 in mapping)==slow
            frames=sp.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=nb_frames","-of","csv=p=0",str(target)])
            assert int(frames)==len(mapping)
    print("PASS: dynamics, download guards, FK, original-frame mapping, H.264 frame counts")

if __name__=='__main__':verify()
