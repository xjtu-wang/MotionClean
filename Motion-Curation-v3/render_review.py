"""Fixed-world BVH review video. Positions and rotations use the declared intrinsic BVH order.
Dependencies: Python 3.9+, numpy, Pillow, ffmpeg with libx264. No model files.
Frame intervals are zero-based [start,stop). Single-root, constant frame time, no scaling.
"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def read_bvh(path):
    raw=Path(path).read_text(encoding="utf-8-sig")
    header, body=re.split(r"(?m)^\s*MOTION\s*$",raw,maxsplit=1)
    tokens=iter(re.findall(r"[{}]|[^{}\s]+",header))
    def expect(label):
        value=next(tokens)
        if value!=label:
            raise ValueError(f"Expected {label}, found {value}")
    nodes=[]
    def node(parent,kind):
        name=next(tokens)
        if kind=="End":
            if name!="Site":
                raise ValueError("Malformed End Site")
            name=nodes[parent][0]+"_tip"
        expect("{")
        expect("OFFSET")
        offset=[float(next(tokens)) for _ in range(3)]
        channels=[]
        if kind!="End":
            expect("CHANNELS")
            channels=[next(tokens) for _ in range(int(next(tokens)))]
        idx=len(nodes)
        nodes.append((name,parent,offset,channels))
        while True:
            k=next(tokens)
            if k=="}":break
            if k not in ("JOINT","End"):raise ValueError(k)
            node(idx,k)
    expect("HIERARCHY")
    expect("ROOT")
    node(-1,"ROOT")
    if next(tokens,None) is not None:raise ValueError("Expected one skeleton")
    lines=body.strip().splitlines()
    n=int(lines[0].split(":")[1])
    dt=float(lines[1].split(":")[1])
    if not np.isfinite(dt) or dt<=0:raise ValueError("Invalid sample period")
    return nodes,lines[2:],n,dt


def fk(nodes,values,scale,up):
    pos,rot=[],[]
    k=0
    for name,parent,offset,channels in nodes:
        R=np.eye(3) if parent<0 else rot[parent].copy()
        p=np.array(offset,dtype=float) if parent<0 else pos[parent]+R@offset
        for ch in channels:
            a="XYZ".index(ch[0].upper())
            v=values[k]
            k+=1
            if ch[1:].lower()=="position":
                p+=R[:,a]*v
            elif ch[1:].lower()=="rotation":
                b,c=(a+1)%3,(a+2)%3
                u=math.radians(v)
                M=np.eye(3)
                M[b,b]=M[c,c]=math.cos(u)
                M[b,c],M[c,b]=-math.sin(u),math.sin(u)
                R=R@M
            else:raise ValueError(ch)
        pos.append(p)
        rot.append(R)
    x=np.array(pos)*scale
    if up=="Y":x=x[:,[0,2,1]]*[1,-1,1]
    return x


def font(px):
    try:return ImageFont.truetype("DejaVuSans.ttf",px)
    except OSError:return ImageFont.load_default()


def render(args):
    nodes,lines,n,dt=read_bvh(args.src)
    if n!=len(lines):raise ValueError("Declared frame count mismatch. Log for A and keep source.")
    if not 0<=args.start<args.stop<=n or args.scale<=0 or not np.isfinite(args.scale):
        raise ValueError("Invalid interval or scale")
    width=sum(len(a[3]) for a in nodes)
    samples=[]
    for j in range(args.start,args.stop):
        v=np.array(lines[j].split(),dtype=float)
        if len(v)!=width or not np.isfinite(v).all():raise ValueError(f"Damaged frame {j}")
        samples.append(fk(nodes,v,args.scale,args.up))
    xyz=np.array(samples)
    if not np.isfinite(xyz).all():raise ValueError("Non-finite joint positions")
    fps=1/dt
    rate=30
    step=min(1.0,fps/rate) if args.slow else fps/rate
    indexes=np.floor(np.arange(0,len(xyz)-1e-9,step)).astype(int)
    if args.slow and set(indexes)!=set(range(len(xyz))):raise AssertionError("Source frame lost")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    w,h=1440,648
    panels=[]
    for label,a,pitch in [('01   X / Z',0.,0.),('02   Y / Z',90.,0.),('03   OBLIQUE',40.,18.)]:
        a,b=np.deg2rad([a,pitch])
        u=np.array([np.cos(a),np.sin(a),0.])
        v=np.array([-np.sin(a)*np.sin(b),np.cos(a)*np.sin(b),-np.cos(b)])
        M=np.stack([u,v],axis=-1)
        xy=xyz@M
        mid=(xy.max((0,1))+xy.min((0,1)))/2
        span=np.maximum(np.ptp(xy,axis=(0,1)),0.001)
        panels.append((label,M,mid,float(min(406/span[0],425/span[1],320))))
    base=Image.new('RGB',(w,h),'#101820')
    d=ImageDraw.Draw(base)
    f1,f2,f3=font(23),font(16),font(14)
    d.text((24,17),'MOTION REVIEW    /    '+args.case,font=f1,fill='#F1F5F9')
    speed=step*rate/fps
    d.text((w-25,21),f'WORLD FIXED     •     {fps:.2f} Hz     •     {speed:.2f}x',anchor='ra',font=f2,fill='#98E7D8')
    sc=min(p[3] for p in panels)
    for col,(label,M,mid,_) in enumerate(panels):
        left=480*col
        d.rounded_rectangle((left+11,62,left+469,562),12,fill='#192630')
        d.text((left+28,79),label,font=f2,fill='#AABECD')
        center=np.array([left+240,332])
        for axis in range(2):
            gap=0.25*sc
            if gap<10:continue
            orig=center[axis]-mid[axis]*sc
            lo,hi=(left+26,left+455) if axis==0 else (113,550)
            for s in np.arange(lo+(orig-lo)%gap,hi,gap):
                line=(s,113,s,550) if axis==0 else (left+26,s,left+455,s)
                d.line(line,fill='#243542')
        if args.floor is not None and col<2:
            y=332+(-args.floor-mid[1])*sc
            if 115<y<550:d.line((left+26,y,left+455,y),fill='#F4C879',width=2)
    d.text((24,611),'Skeleton FK   /   '+('reference height supplied' if args.floor is not None else 'no ground assumed')+
           ('   /   projected grid 0.25 m' if 0.25*sc>=10 else ''),font=f3,fill='#AABECD')
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(rate),
         '-i','-','-an','-c:v','libx264','-threads','3','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(args.out)]
    meta=args.out.with_suffix('.json')
    if args.out.exists() or meta.exists():raise FileExistsError("Use a new output name")
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for ix in indexes:
            image=base.copy()
            draw=ImageDraw.Draw(image)
            for col,(_,M,mid,_) in enumerate(panels):
                xy=(xyz[ix]@M-mid)*sc+[col*480+240,332]
                for i,(name,parent,*_) in enumerate(nodes):
                    if parent<0:continue
                    shade='#61D7C0' if re.search('left|^l[_A-Z]',name) else ('#F7B879' if re.search('right|^r[_A-Z]',name) else '#CDD9E1')
                    draw.line([tuple(xy[parent]),tuple(xy[i])],fill=shade,width=6)
                for i,(x,y) in enumerate(xy):
                    radius=5 if i else 7
                    draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill='#EDF5F9' if i else '#CF91F6',outline='#101820')
            j=int(ix)+args.start
            draw.text((24,574),f'SOURCE   {j:06d}      /      t = {j*dt:.4f} s',font=f1,fill='#E5EEF3')
            draw.text((w-24,582),f'[{args.start}, {args.stop})    •    ROOT IN VIOLET',font=f2,anchor='ra',fill='#C8D6E1')
            draw.rectangle((493,593,1036,597),fill='#314450')
            draw.rectangle((493,593,493+543*(ix+1)/len(xyz),597),fill='#61D7C0')
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait()!=0:raise RuntimeError("ffmpeg failed")
    meta.write_text(json.dumps(dict(case=args.case,source_dt=dt,video_fps=rate,scale=args.scale,up=args.up,
        floor=args.floor,source_frames=(indexes+args.start).tolist(),speed=speed,all_source_frames=len(set(indexes))==len(xyz)),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--start',type=int,required=True)
    p.add_argument('--stop',type=int,required=True)
    p.add_argument('--scale',type=float,required=True,help='meters per input unit')
    p.add_argument('--up',choices=['Y','Z'],required=True)
    p.add_argument('--case',default='CASE 001')
    p.add_argument('--floor',type=float,help='optional known horizontal level in meters')
    p.add_argument('--slow',action='store_true',help='preserve each input sample at up to 30 samples per second')
    render(p.parse_args())
