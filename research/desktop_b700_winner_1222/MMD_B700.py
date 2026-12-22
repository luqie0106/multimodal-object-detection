"""CPU only. python3 -B MMD_B700.py /path/to/mmd. --fixture is R4A, not B700."""
from pathlib import Path
import sys,os,json,hashlib,gzip,itertools,random,collections,math
import numpy as np
root=Path(sys.argv[1]);sys.path.insert(0,str(root.resolve()))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(root/'e05_competition_eval.py')=='22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
import e05_competition_eval as E
def pin(rel,h):
    p=root/rel;assert sha(p)==h
    return json.load(gzip.open(p) if str(p).endswith('.gz') else p.open())
r=pin('runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2')
scene=r['scene_groups']
if '--fixture' not in sys.argv:
    a=pin('runs/research/c3r-20261214a/A.json','69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665')
    b=pin('runs/research/c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a')
    R=pin('runs/research/r20-lgf-20261215a/R/B.json.gz','a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7')
    D=pin('runs/research/r20-lgf-20261215a/D/B.json.gz','51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0')
    imgs={v['id']:(Path(v['file_name']).stem,v['width'],v['height'])for v in b['images']}
    A={Path(v['file_name']).stem for v in a['images']};B={s for s,w,h in imgs.values()}
    assert len(A)==len(B)==700 and B==set(R)==set(D) and not {scene[s] for s in A}&{scene[s] for s in B}
    assert A|B=={Path(x).stem for x in (root/'.e02-split/multimodal_train_70.txt').read_text(encoding='utf-8-sig').splitlines()}
    assert tuple(z['name']for z in b['categories'])==E.CLASSES
    gt={s:[] for s in B}
    for z in b['annotations']:
        if z['iscrowd']:continue
        s,w,h=imgs[z['image_id']];x,y,u,v=z['bbox']
        box=E.Box(z['category_id'],((x+.5*u)/w,(y+.5*v)/h,u/w,v/h))
        assert E.valid_box(box,max_coordinate=1.01) and not z['iscrowd']
        gt[s].append(box)
    assert sum(map(len,gt.values()))==5296
    fold={c:int(hashlib.sha256(('46/'+str(c)).encode()).hexdigest(),16)%5 for c in set(scene[s] for s in B)}
    splits=[(sorted(s for s in B if fold[scene[s]]!=i),sorted(s for s in B if fold[scene[s]]==i))for i in range(5)]

    F=pin('runs/research/r19-lf-e0-20261215a/inputs/B.json','75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc')['rows']
    assert set(F)==B
    P={'F':F,'R':R,'D':D};name='D';peers=['F','R']
else:
    data=pin('runs/val/mmd-r4a-fold0-candidates.json.gz','1ca05a950e7e4d76febe9fcea157316ce2c50cad157bc026a8573068619161d2')
    Q=r['roles']['quality'];V=r['roles']['evaluate'];splits=[(Q,V)]
    P={m['name']:m['predictions'] for m in data['members']}
    gt={s:E.read_labels(root/'runs/data/r11-ir-uint8/Train2000/labels'/(s+'.txt'))[0] for s in Q+V}
    name='b1024';peers=['b1024_flip','b1152']
def boxes(name,s):
    return E.top_predictions([E.Box(int(k),tuple(z[:4]),z[-1]) for k,*z in P[name][s] if z[-1]>=.001])
def feats(name,seq):
    X=[];ids=[]
    for s in seq:
        b=boxes(name,s);views=[boxes(v,s) for v in peers]
        for j,r in enumerate(b):
            c=r.category;v=r.confidence;w,h=r.xywh[2:]
            old=[t for t in b[:j] if t.category==c]
            others=[t for t in b if t.category!=c]
            def overlap(z):
                a,t=max(((E.iou(r.xyxy,t.xyxy),t.confidence) for t in z),default=(0,0))
                return [a,a*t]
            logit=math.log((v+1e-5)/(1-v+1e-5))
            X.append([logit,v,math.log(w*h),math.log(w/h),math.log1p(len(old)),*overlap(old),*overlap(others),
                *(y for view in views for y in overlap(t for t in view if t.category==c))])
            ids.append((s,r))
    return np.asarray(X),ids
def targets(ids):
    y=[];seen=collections.defaultdict(set)
    for s,b in ids:
        u=sorted([(i,E.iou(b.xyxy,t.xyxy)) for i,t in enumerate(gt[s]) if t.category==b.category],key=lambda v:-v[1])
        hits=0;g=0
        for j,t in enumerate(E.IOU_THRESHOLDS):
            g+=bool(u and u[0][1]>=t)
            win=next((i for i,q in u if q>=t and i not in seen[s,j]),None)
            if win is not None:hits+=1;seen[s,j].add(win)
        y.append([g,hits])
    a=np.array(y,dtype=float);assert (a[:,0]>=a[:,1]).all()
    bins=collections.defaultdict(list)
    for j,(s,b) in enumerate(ids):bins[b.category,a[j,0]].append(j)
    placebo=a[:,1].copy()
    for rows in bins.values():placebo[rows]=np.roll(placebo[rows],1)
    print('Q rows, geom!=winner, placebo!=winner',len(a),sum(a[:,0]!=a[:,1]),sum(placebo!=a[:,1]))
    return np.c_[a,placebo]/10
def fit(X,y,V):
    a=np.zeros(X.shape[1]);penalty=np.eye(len(a));penalty[0,0]=0
    for _ in range(30):
        p=1/(1+np.exp(-np.clip(X@a,-35,35)))
        step=np.linalg.solve(X.T@((p*(1-p))[:,None]*X)+penalty,X.T@(p-y)+penalty@a)
        a-=step
        if abs(step).max()<1e-9:break
    assert np.isfinite(a).all() and abs(step).max()<1e-6
    return 1/(1+np.exp(-np.clip(V@a,-35,35)))

S=sorted(gt);X,ids=feats(name,S); assert all(np.isfinite(X).flat)
indices=collections.defaultdict(list)
for i,(s,b) in enumerate(ids):indices[s].append(i)
assert len(ids)>0
arms={'base':[b.confidence for s,b in ids]}
for t in ('geom10','win10','permuted'):arms[t]=np.full(len(ids),np.nan)
seen=set()
for train,test in splits:
    assert not {scene[s] for s in train}&{scene[s] for s in test} and not seen&set(test)
    seen.update(test)
    it=[i for s in train for i in indices[s]];iv=[i for s in test for i in indices[s]]
    A=X[it];Y=targets([ids[i] for i in it])
    def norm(v):return np.c_[np.ones(len(v)),(v-A.mean(0))/np.maximum(A.std(0),1e-6)]
    for j,t in enumerate(('geom10','win10','permuted')):arms[t][iv]=fit(norm(A),Y[:,j],norm(X[iv]))
order=sorted(seen)
if '--fixture' not in sys.argv: assert len(order)==700
sealed={}
for arm,pr in arms.items():
    out={s:[] for s in order};groups=collections.defaultdict(list)
    for s in order:
        for i in indices[s]:groups[s,ids[i][1].category].append(i)
    for (s,c),ix in groups.items():
        for j,z in zip(ix,sorted((pr[i] for i in ix),reverse=True)):
            b=E.Box(c,ids[j][1].xywh,float(z));assert E.valid_box(b)
            out[s].append(b)
    sealed[arm]=out
for arm,out in sealed.items():
    z=E.score_competition({s:gt[s] for s in order},out)
    print(json.dumps(dict(arm=arm,images=len(order),map_pct=100*z['mAP50-95'],metrics=z),allow_nan=False))
