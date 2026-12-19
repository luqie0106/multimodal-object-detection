"""Deterministic read-only Clean1400 visual-audit sampler. No image/model/metric inference."""
import argparse, collections, csv, gzip, hashlib, json, math
from pathlib import Path
TARGET={4:'sign',6:'car',8:'light'}
LIMIT={"absent":14,"present":14,"control":6}
SEED='20261219-visual-review-fixed-1'
SHA={
 'Clean1400-25.json.gz':'3bfd21efa61a6d4390dda8ea13728ae3dc9da0aed6a4266fd6398fbba34ba2b4',
 'dimensions.json':'28af2194e8ac9171b8c2eac0cbd2aeb5442cb3280ea3662f7a4ea9656bf74188',
 'mmd-r4a-scene-reviewed.json':'2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2',
 'scene_lists.json':'130c5025503c85d13d6a2634d968052f67df1267370f0b7bd4301837ec4a5964',
 'truth.json.gz':'3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
}
def read(root,k):
 b=(root/k).read_bytes()
 if hashlib.sha256(b).hexdigest()!=SHA[k]:raise ValueError(k)
 return json.loads(gzip.decompress(b) if k.endswith('.gz') else b)
def xyxy(r):
 c,x,y,w,h,p=r;return x-w/2,y-h/2,x+w/2,y+h/2
def iou(a,b):
 x,y,X,Y=a;u,v,U,V=b
 t=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
 return t/(max(1e-30,(X-x)*(Y-y)+(U-u)*(V-v)-t))
def news(x):
 return hashlib.sha256(f'{SEED}|{x}'.encode()).hexdigest()

def make(root,out):
 pr=read(root,'Clean1400-25.json.gz')
 gt=read(root,'truth.json.gz')['truth'];dim=read(root,'dimensions.json')
 sc=read(root,'mmd-r4a-scene-reviewed.json')['scene_groups']
 novel=set(read(root,'scene_lists.json')['novel'])
 assert set(pr)==set(gt)==set(dim) and len(pr)==600 and sum(map(len,gt.values()))==4028
 assert len(novel)==145 and len({sc[k] for k in pr})==364
 p0={s:sorted(((i,r) for i,r in enumerate(v) if len(r)==6 and 0<=r[0]<12 and all(0<=x<=1 for x in r[1:]) and min(r[3:5])>0),key=lambda t:-t[1][-1])[:100] for s,v in pr.items()}
 pp={c:sorted(r[5] for z in p0.values() for _,r in z if r[0]==c) for c in TARGET}
 hi={c:v[math.ceil(.9*len(v))-1] for c,v in pp.items()}
 cells=collections.defaultdict(list)
 for s in sorted(pr):
  g=gt[s]; gi=[xyxy(b) for b in g]
  used=set()
  for rank,(ordinal,r) in enumerate(p0[s],1):
   c=r[0]
   if c not in TARGET:continue
   sgi=[iou(xyxy(r),b) if g[j][0]==c else 0. for j,b in enumerate(gi)]
   ogi=[iou(xyxy(r),b) if g[j][0]!=c else 0. for j,b in enumerate(gi)]
   same=max(sgi,default=0.); other=max(ogi,default=0.)
   j=max(range(len(gi)),key=lambda j:(sgi[j] if j not in used else 0.0,-j),default=-1)
   match=j>=0 and j not in used and sgi[j]>=.75
   if match:used.add(j)
   if r[5]<hi[c]:continue
   absent=not any(a[0]==c for a in g)
   if same<.10 and other<.50:key='absent' if absent else 'present'
   elif match:key='control'
   else:continue
   cells[c,key].append(dict(stem=s,scene=sc[s],class_name=TARGET[c],class_id=c,ordinal=ordinal,
        e05_rank=rank,score=r[5],stratum=key,near_same_iou=same,near_other_iou=other,
        novel=s in novel,prediction=r,truth=g,dimensions=dim[s]))
 unique={}
 for k,group in cells.items():
  u={}
  for x in group:
   s=x['scene']
   if s not in u or (-x['score'],x['stem'],x['ordinal'])<(-u[s]['score'],u[s]['stem'],u[s]['ordinal']):u[s]=x
  unique[k]=sorted(u.values(),key=lambda r:(news((k,r['scene'])),r['scene']))
 selected=[]
 remaining={(c,k):LIMIT[k] for c in TARGET for k in LIMIT}
 seen=set()
 while remaining:
  k=min(remaining,key=lambda k:(sum(r['scene'] not in seen for r in unique.get(k,()))/remaining[k],k))
  r=next((r for r in unique.get(k,()) if r['scene'] not in seen),None)
  if not r:remaining.pop(k);continue
  selected.append(r);seen.add(r['scene'])
  remaining[k]-=1
  if not remaining[k]:remaining.pop(k)
 selected.sort(key=lambda r:news((r['stem'],r['ordinal'])))
 for i,r in enumerate(selected,1):r['id']=f'V{i:02}'
 support=dict(rows={f'{TARGET[c]}/{k}':len(cells[c,k]) for c in TARGET for k in LIMIT},
              scenes={f'{TARGET[c]}/{k}':len(unique.get((c,k),[])) for c in TARGET for k in LIMIT},
              selected=dict(collections.Counter(f"{r['class_name']}/{r['stratum']}" for r in selected)),
              novel=sum(r['novel'] for r in selected),support_n=len(selected),score_q90={TARGET[k]:v for k,v in hi.items()},
              seed=SEED,sha=SHA)
 if not 60<=len(selected)<=100:raise ValueError('insufficient fixed strata; no relaxed threshold/replacement')
 out.mkdir(parents=True,exist_ok=False)
 with (out/'sample-private.json').open('x') as f:json.dump(selected,f,indent=1,allow_nan=False)
 with (out/'support.json').open('x') as f:json.dump(support,f,indent=1,allow_nan=False)
 with (out/'index.csv').open('x') as f:
  cols=('id','stem','scene','class_name','ordinal','e05_rank','stratum','novel')
  w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(selected)
 print(json.dumps(support,indent=1))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
 make(a.data,a.output)
