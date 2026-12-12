"""Use the same GT bins for every arm. Coverage allows shared detections."""
import json
from pathlib import Path
import numpy as np
from e05_competition_eval import iou

def analyze(truth,ref,candidate):
    meta=json.loads(Path('runs/data/mmd-r11-coco/val.json').read_text())
    widths={Path(z['file_name']).stem:z['width'] for z in meta['images']}
    data=[]
    def one(g,boxes):
        match=[(i,iou(g.xyxy,b.xyxy)) for i,b in enumerate(boxes,1) if g.category==b.category]
        return max((v for _,v in match),default=0),min((i for i,v in match if v>=.75),default=101)
    tp=[0,0];num=[0,0]
    for s,gt in truth.items():
        banks=[sorted(b[s],key=lambda x:-x.confidence) for b in (ref,candidate)]
        for g in gt:
            data.append((widths[s],min(g.xywh[2:])*1024,*one(g,banks[0]),*one(g,banks[1])))
        for k,bank in enumerate(banks):
            used=set()
            for b in bank[:10]:
                v,i=max(((iou(g.xyxy,b.xyxy),i) for i,g in enumerate(gt) if i not in used and g.category==b.category),default=(0,None))
                num[k]+=1
                if v>=.75:tp[k]+=1;used.add(i)
    src,l,a,r,b,t=np.array(data).T
    ans=dict(tp75_top10=tp,fp75_top10=[n-v for n,v in zip(num,tp)])
    for key,m in [('all',src>0),('lt16',l<16),('16to32',(l>=16)&(l<32)),('ge32',l>=32),('360p',src==640),('1080p',src==1920)]:
        both=m&(r<=100)&(t<=100)
        z=dict(gt=int(m.sum()),mean_iou=[float(v[m].mean()) for v in (a,b)],
               top10_75=[int((v[m]<=10).sum()) for v in (r,t)],
               common75=int(both.sum()),common75_top10=[int((v[both]<=10).sum()) for v in (r,t)])
        for q in (.75,.90,.95):
            x=a[m]>=q;y=b[m]>=q
            z[str(q)]=[int(x.sum()),int(y.sum()),int((y&~x).sum()),int((x&~y).sum())]
        ans[key]=z
    return ans
