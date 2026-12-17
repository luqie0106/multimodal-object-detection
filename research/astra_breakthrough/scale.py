"""H600 existing chips. Single, fixed, disjoint scale/FOV handoff. No new forwards."""
import sys, json, gzip
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from e05_competition_eval import Box, score_competition, top_predictions, iou, IOU_THRESHOLDS
from r9_cpu.d2_rt_duplicates_lib import nms
root=Path(sys.argv[1])
def read(path):
    with (gzip.open(path) if path.suffix=='.gz' else path.open()) as f:
        return json.load(f)
def unpack(d):
    return {s:[Box(int(c),tuple(b[:4]),b[4]) for c,*b in a] for s,a in d.items()}
def score(d):
    assert set(d)==set(gt)
    m=score_competition(gt,d)
    return dict(overall=100*m['mAP50-95'],per_class={k:100*v['AP50-95'] for k,v in m['per_class'].items()})
def wins(d,s):
    # Native E05 matching, by GT for diagnosis only
    hits=Counter()
    for t in IOU_THRESHOLDS:
        used=set()
        for b in top_predictions(d[s]):
            match=max(((iou(b.xyxy,g.xyxy),-i) for i,g in enumerate(gt[s])
                     if g.category==b.category and i not in used),default=(0,0))
            if match[0]>=t:
                used.add(-match[1])
        hits.update(used)
    return hits
def counts(a,b):
    sums={}
    for s in gt:
        aa,bb=wins(a,s),wins(b,s)
        for i,g in enumerate(gt[s]):
            key='short<32' if min(g.xywh[2:])*1024<32 else 'short>=32'
            q=sums.setdefault(key,Counter())
            q.update(gt=1,base=aa[i],new=bb[i],net=bb[i]-aa[i],better=int(bb[i]>aa[i]),worse=int(bb[i]<aa[i]))
    return sums
gt=unpack(read(root/'val/mmd-r9b/joint-v1/truth.json.gz')['truth'])
assert len(gt)==600 and sum(map(len,gt.values()))==4028
dims={Path(im['file_name']).stem:(im['width'],im['height']) for im in read(root/'data/mmd-r11-coco/val.json')['images']}
rgb=root/'research/z-roi-k-mature-20261216a'
ir=root/'research/irx-real-k-pair-20261217a'
pools={p:unpack(read(root/'research/irx-r12-20261213a/train/fixed_pool'/p/'predictions.json.gz')) for p in ('P2E2','P13E2')}
out={'baseline':{p:score(a) for p,a in pools.items()}}
for label,src,base in [('RGB',rgb,'F0'),('IRX',ir,'REF')]:
    formal=read(src/'formal.json.gz')
    a,b=[unpack(formal['single:'+k]) for k in (base,'K')]
    item=out[label]=dict(full=score(a),original_K=score(b),native_counts=counts(a,b))
    del formal
    windows=read(src/'windows.json')['frames']
    def owned(s,box):
        if not windows[s] or not 16<=1024*max(box.xywh[2:])<=128:
            return False
        w,h=dims[s]
        x,y,X,Y=windows[s]['window']
        u,v,U,V=box.xyxy
        # K's existing 8-model-pixel artificial-edge exclusion, no exclusion at natural edges
        return ((x==0 or u*w>x+(X-x)/128) and (y==0 or v*h>y+(Y-y)/128) and
                (X==w or U*w<X-(X-x)/128) and (Y==h or V*h<Y-(Y-y)/128))
    with gzip.open(src/'crops.jsonl.gz') as f:
        patches=unpack({s:[r[-2] for r in rows if r[-1]=='kept' and r[-2][-1]>=.001] for s,rows in map(json.loads,f)})
    assert len(patches)==563
    local={s:nms([b for b in patches.get(s,[]) if owned(s,b)],.70) for s in gt}
    item['local_count']=sum(map(len,local.values()))
    for p,d in pools.items():
        # Exactly one detector is responsible in each domain. No cross-source votes or calibration.
        pred={s:top_predictions([b for b in rows if not owned(s,b)]+local[s]) for s,rows in d.items()}
        item[p]=dict(result=score(pred),counts=counts(d,pred))
print(json.dumps(out,indent=2))
