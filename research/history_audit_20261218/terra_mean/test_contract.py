"""Original Terra output parity with synthetic candidates only; no assets/labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from e05_competition_eval import Box
from terra import fuse_mean

OLD_HASH='7abfe4bb5d3de3dab35e9af7115aaf64c36a7fb27f8b79b6c6b3756d30a7b9f5'

def old(per,weights,mode):
    allrows=[]
    for model,(rows,w) in enumerate(zip(per,weights)):
        for b in rows:
            if b.confidence >= .001:
                x=np.clip(b.xyxy,0,1)
                if x[2]>x[0] and x[3]>x[1]:
                    allrows.append((b.category,b.confidence*w,model,x))
    out=[]
    for cls in range(12):
        cand=[v for v in allrows if v[0]==cls]
        if not cand:continue
        cand.sort(key=lambda v:-v[1]); xy=np.array([v[3] for v in cand]); scores=np.array([v[1] for v in cand]); active=np.ones(len(cand),bool)
        area=(xy[:,2]-xy[:,0])*(xy[:,3]-xy[:,1])
        for i in range(len(cand)):
            if not active[i]:continue
            a=xy[i]; inter=np.maximum(0,np.minimum(xy[:,2:],a[2:])-np.maximum(xy[:,:2],a[:2])).prod(axis=1)
            ov=inter/(area+area[i]-inter); ids=np.flatnonzero(active & (ov>.75)); active[ids]=False
            coords=xy[i] if mode=='seed' else np.average(xy[ids],axis=0,weights=scores[ids])
            confidence=float(scores[ids].mean()*min(len(weights),len(ids))/sum(weights))
            x1,y1,x2,y2=coords; out.append(Box(cls,((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),min(confidence,1.0)))
    return out

def fixture():
    rng=np.random.default_rng(87)
    for _ in range(12):
        per=[[] for _ in range(25)]
        wt=rng.choice([.159,.318,1.,2.,4.],size=25).tolist()
        for j in range(55):
            x,y,w,h=rng.uniform([0,0,.06,.06],[1,1,.22,.22])
            cls=j%12
            for c in (.0009,.001,.45,.45,.59,.87):
                dx,dy=rng.normal(0,.006,2)
                per[rng.integers(25)].append(Box(cls,(x+dx,y+dy,w,h),c))
        for dx in (0.,.024,.048):
            per[0].append(Box(0,(.45+dx,.1,.18,.26),.9))
        per[0].extend([Box(11,(.2,.2,0.,.1),.98),Box(11,(.2,.25,.02,.004),.001)])
        assert fuse_mean(per,.75,wt)==old(per,wt,'mean')
    assert fuse_mean([[]]*25,.75,[1.]*25)==[]
    print("PASS 12 synthetic 25-stream cases bit exact vs original Terra reference")
if __name__=='__main__':fixture()
