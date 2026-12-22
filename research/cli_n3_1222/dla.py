"""Does DLA have intact same-class RAW geometry behind published misses?
The stored rows follow the per-level confidence floor and pre-cap. No decoder replay."""
from collections import defaultdict
from pathlib import Path
import json,gzip
import numpy as np
import e05_competition_eval as E
R=Path('runs/research')
D=R/'astra-r7-dla-s4-lp8-paired-20261220a-temp-off-r1'
G=json.loads((R/'dot62-blank-search-20261221/mature-ledger.json').read_bytes())
idx=defaultdict(list)
for i,x in enumerate(G):idx[x['s']].append(i)
B=np.array([E.Box(0,tuple(v['bbox'])).xyxy for v in G])
C=np.array([E.CLASSES.index(v['c']) for v in G]);th=np.array(E.IOU_THRESHOLDS)
gap=~np.array([np.logical_or(v['P2E2']['wins'],v['P13E2']['wins']) for v in G])
names=['native_S4','LP8'];stages=['raw','source_native','project_native']
best={a:{k:np.zeros(len(G)) for k in stages} for a in names}
n={a:dict.fromkeys(stages,0) for a in names}
seen=set()
for p in sorted((D/'candidate-export').glob('chunk-*.json.gz')):
    for row in json.loads(gzip.decompress(p.read_bytes())):
        s=row['stem'];assert s not in seen;seen.add(s)
        ii=idx[s];b=B[ii]
        for a in names:
            r=row['arms'][a]
            assert r['source_native'][:100]==r['project_native']
            for k in stages:
                u=np.asarray(r[k],float).reshape(-1,9);n[a][k]+=len(u)
                if not len(u) or not ii:continue
                assert np.all(u[:,2]==u[:,3])
                lo=u[:,4:6]-.5*u[:,6:8];hi=u[:,4:6]+.5*u[:,6:8]
                inter=np.maximum(0,np.minimum(hi,b[:,None,2:])-np.maximum(lo,b[:,None,:2])).prod(2)
                iou=inter/((hi-lo).prod(1)+(b[:,2:]-b[:,:2]).prod(1)[:,None]-inter)
                best[a][k][ii]=np.max(iou*(C[ii,None]==u[:,3]),1)
assert seen==set(idx)
out={'rows':n,'thresholds':list(th)}
for a in names:
    x,y,z=[(best[a][k][:,None]>=th)&gap for k in stages]
    out[a]=dict(raw_on_common_misses=x.sum(0).tolist(),native_on_common_misses=z.sum(0).tolist(),
        raw_only_first_lost_before_source_output=(x&~y).sum(0).tolist(),
        lost_only_to_project_cap=(y&~z).sum(0).tolist())
print(json.dumps(out,indent=1))
