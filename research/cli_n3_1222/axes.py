"""Archive-only stress test. Partial residual contraction on fixed winners, no rematching/AP."""
from collections import defaultdict,Counter
from pathlib import Path
import gzip,json,statistics as st
import numpy as np
import e05_competition_eval as E
X=Path('runs/research');D=Path.home()/'.local/share/mmd-q-ssd-20261221'
def read(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:return json.load(f)
def xy(a):return E.Box(int(a[0]),tuple(a[1:5])).xyxy
def classify(q,b):
    # GT short/long defined in physical pixels. Move both sides of exactly one axis halfway.
    w,h=b[2]-b[0],b[3]-b[1]
    s=0 if w<h else 1
    v=[E.iou(tuple((u+t)*.5 if i%2==a else u for i,(u,t) in enumerate(zip(q,b))),b) for a in (s,1-s)]
    return ('both' if min(v)>=.75 else 'short' if v[0]>=.75 else 'long' if v[1]>=.75 else 'neither')
def add(table,q,b,scene,cat,missing):
    w,h=b[2]-b[0],b[3]-b[1]
    if max(w,h)<2*min(w,h):return
    x=classify(q,b)
    for group in ['elongated']+(['old_miss'] if missing else []):
        table[group].append((scene,cat,x))
def aggregate(tab):
    out={}
    for k,rows in tab.items():
        sm=defaultdict(int);cat=defaultdict(Counter)
        for s,c,x in rows:sm[s]+=int(x=='short')-int(x=='long');cat[c][x]+=1
        out[k]=dict(n=len(rows),bins=Counter(x for _,_,x in rows),scene_net=Counter('short' if x>0 else 'long' if x<0 else 'tie' for x in sm.values()),classes=dict(cat))
    return out
scene=read(Path('runs/val/mmd-r4a-scene-reviewed.json'))['scene_groups']
rp=X/'rp9-b700-20261217a-recovery'
m=read(rp/'gt-matches.json.gz');meta=read(X/'c3r-20261214a/B.json')
images={v['id']:Path(v['file_name']).stem for v in meta['images']};G=defaultdict(list)
for a in meta['annotations']:
    if not a['iscrowd']:
        x,y,w,h=a['bbox'];G[images[a['image_id']]].append((a['category_id'],(x,y,x+w,y+h)))
t=defaultdict(list);gap=Counter()
with gzip.open(rp/'native.jsonl.gz','rt') as f:
    for line in f:
        stem,ps,keep=json.loads(line);r=m['0.75'][stem]
        lookup={v['query']:v for v in ps};rows=[lookup[j] for j in keep]
        for i,(c,b) in enumerate(G[stem]):
            best=max((E.iou(b,x['xyxy']) for x in rows if x['cls']==c),default=0.)
            a=m['0.5'][stem]['match_detail']['native'].get(str(i))
            if i in r['native_matched']:gap['won75']+=1
            elif best>=.75:gap['has_same_geometry_but_unmatched75']+=1
            elif a:gap['won50_no75_geometry']+=1
            else:gap['other_miss']+=1
            if a and i not in r['native_matched']:
                add(t,rows[a[0]]['xyxy'],b,scene[stem],E.CLASSES[c],i not in r['W0_covered'])
out={'B700_RP':aggregate(t),'B700_75':gap}
ledger=read(X/'dot62-blank-search-20261221/mature-ledger.json')
ss=list(dict.fromkeys(r['s'] for r in ledger))
dims={s:(int(w),int(h)) for s,_,w,h,_ in (x.split('\t') for x in (X/'astra-r9-solov2-r50-native-mask-h600-20261221a/h600-images.tsv').read_text().splitlines())}
for a,path in [('RP',D/'dot-rp9-lineage-1222/score'),('vanilla',X/'astra-mask-vanilla-extend-prep-20261221a/E5/score'),('M2F',X/'dot62-mask2former-native-h600-20261221b/formal/score'),('last',X/'dot62-diffdet-renewal-20261221a/score')]:
    bank=read(path/f'single-{a}-noGT.json.gz')
    with np.load(path/f'single-{a}.npz') as f:
        assert ss==f['stems'].tolist()
        z=f['winners']
    t=defaultdict(list)
    for r,win in zip(ledger,z):
        if win[0]<0 or win[5]>=0:continue
        stem=r['s'];c=r['c'];w,h=dims[stem]
        row=bank[stem][int(win[0])]
        b=E.Box(E.CLASSES.index(c),tuple(r['bbox'])).xyxy;q=xy(row)
        assert row[0]==E.CLASSES.index(c) and E.iou(q,b)>=.50
        def scale(q):return [v*k for v,k in zip(q,(w,h,w,h))]
        add(t,scale(q),scale(b),scene[stem],c,not any(r[p]['wins'][5] for p in ('P2E2','P13E2')))
    out['H600_'+a]=aggregate(t)
print(json.dumps(out,indent=1))
