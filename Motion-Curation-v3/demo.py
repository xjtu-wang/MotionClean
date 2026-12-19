"""Make a synthetic squat. This is only an FK/visual QA fixture, not training data."""
from pathlib import Path
import numpy as np

header=["HIERARCHY"]
channels=[]
def bone(name,offset,children):
    root=not header[1:]
    header.extend([("ROOT " if root else "JOINT ")+name,"{","OFFSET "+" ".join(map(str,offset))])
    header.append(("CHANNELS 6 Xposition Yposition Zposition " if root else "CHANNELS 3 ")+"Zrotation Xrotation Yrotation")
    channels.append(name)
    if isinstance(children,tuple):
        header.extend(["End Site","{","OFFSET "+" ".join(map(str,children)),"}"])
    else:
        for child in children:bone(*child)
    header.append("}")
arms=[]
legs=[]
for s,side in [(-1,'Left'),(1,'Right')]:
    hand=(side+"Hand",(0,0,-.26),(0,0,-.09))
    elbow=(side+"Elbow",(s*.04,0,-.30),[hand])
    arms.append((side+"Shoulder",(s*.2,0,0),[elbow]))
    ankle=(side+"Ankle",(0,0,-.43),(0,.16,-.08))
    knee=(side+"Knee",(0,0,-.43),[ankle])
    legs.append((side+"Hip",(s*.125,0,0),[knee]))
torso=('Spine',(0,0,.08),[('Chest',(0,0,.43),[('Neck',(0,0,.095),[('Head',(0,0,.11),(0,0,.095))])]+arms)])
bone('Pelvis',(0,0,0),[torso]+legs)
header.extend(["MOTION","Frames: 360","Frame Time: 0.008333333333333333"])
for t in range(360):
    q=np.sin(np.pi*np.clip((t-40)/280,0,1))**2
    b=54*q
    data=[0,(.27 if t==145 else 0),.08+.86*np.cos(np.deg2rad(b))]
    for c in channels:
        angle=next((a for suffix,a in [('Hip',b),('Knee',-2*b),('Ankle',b),('Spine',-.57*b),
           ('Neck',.57*b),('Shoulder',1.98*b+6),('Elbow',12)] if c.endswith(suffix)),0)
        data.extend([0,angle,0])
    header.append(" ".join(f"{v:.9f}" for v in data))
with Path('synthetic.bvh').open("x") as f:f.write("\n".join(header)+"\n")
