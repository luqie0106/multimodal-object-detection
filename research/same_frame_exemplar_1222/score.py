"""Read-only cached boxes, independent E05 per-target accounting. No images or inference."""
import os,sys,json,time,resource
from pathlib import Path
import numpy as np
from collections import defaultdict,Counter
R=Path.home()/'projects/mmd';V=Path.home()/'.local/share/mmd-q-ssd-20261221';D=V/'astra-intra-exemplar-b96-1222';P=V/'dot-pose-final-1222'
sys.path.insert(0,str(P));from freeze import sha,load,save,cmod
os.chdir(R);sys.path.insert(0,str(R));import e05_competition_eval as E
T=E.IOU_THRESHOLDS; start=time.monotonic();cpu=time.process_time()
assert sys.executable.endswith('/envs/fusion/bin/python') and os.environ['CUDA_VISIBLE_DEVICES']==''
se=load(D/'seal-96.json');ro=load(P/'roster-B.json')
assert se['count']==96 and set(se['shas'])=={v['file'] for v in ro} and se['code']==sha(D/'src/blind.py')
raw={};cost=Counter()
for n,h in se['shas'].items():
 f=D/'blind'/(Path(n).stem+'.json');assert sha(f)==h;z=load(f);assert z['name']==n and len({len(x) for x in z['arms'].values()})==1
 raw[n]=z['arms'];cost.update(dict(zip(('seeds','paired','scales'),z['seed_paired_scale'])))
C=cmod();b=C.load('B');anns=defaultdict(list)
for a in b['annotations']:
 if not a['iscrowd']:anns[a['image_id']].append(a)
prior={}
for k in 'FRD':
 rows=C.load(k);rows=rows['rows'] if k=='F' else rows
 bank={n:np.asarray(rows[Path(n).stem],float) for n in raw};del rows
 prior[k]=bank
gt={};info={};idx={};sc={v['file']:v['scene'] for v in ro}
for im in b['images']:
 n=im['file_name']
 if n not in raw:continue
 W,H=im['width'],im['height'];q=anns[im['id']];s=[]
 for a in q:
  c=int(a['category_id']);x,y,w,h=a['bbox'];s.append(E.Box(c,((x+w/2)/W,(y+h/2)/H,w/W,h/H)))
 gt[n]=s;m=np.vstack([bank[n] for bank in prior.values()]);m=m[(m[:,3]>0)&(m[:,4]>0)];g=[v.xyxy for v in s]
 mat=C.iou(np.asarray(g).reshape(-1,4),C.xy(m[:,1:5]))
 for j,a in enumerate(q):
  id=a['id'];v=mat[j];cl=int(a['category_id']);info[id]=(float(v.max()),float(np.max(v*(m[:,0]==cl))),cl,sc[n]);idx[n,j]=id
assert len(gt)==len(raw)==96
def pred(row):
 cl,p,l,t,r,b=row[:6];return E.Box(int(cl),((l+r)*.5,(t+b)*.5,r-l,b-t),p)
support=Counter();HIT={};out={};G={q:{id for id,v in info.items() if v[0]<q} for q in T}
eligible={q:set() for q in T}
for n,bank in raw.items():
 for j,v in enumerate(gt[n]):
  # Opportunity denominator: same-class seed elsewhere that actually generated a row, whether correct or not.
  if any(int(r[0])==v.category and E.iou(r[6:10],v.xyxy)==0 for r in bank['T']): 
   for q in T:eligible[q].add(idx[n,j])
for arm in 'TXS':
 hit={q:set() for q in T}; overlap_seed={q:0 for q in T}; pbank={};miss={q:0 for q in T}
 for n,s in raw.items():
  rows=sorted(s[arm],key=lambda a:-a[1]);pb=[pred(r) for r in rows]
  assert E.top_predictions(pb)==pb and len(pb)<=12;pbank[n]=pb
  for q in T:
   used=set()
   for row,pp in zip(rows,pb):
    rank=sorted([(E.iou(t.xyxy,pp.xyxy),j) for j,t in enumerate(gt[n]) if t.category==pp.category and j not in used],key=lambda z:(-z[0],z[1]))
    if not rank or rank[0][0]<q:continue
    _,j=rank[0];used.add(j);id=idx[n,j];hit[q].add(id)
    overlap_seed[q]+=int(E.iou(gt[n][j].xyxy,row[6:10])>=q)
 for q in T:assert overlap_seed[q]==0
 HIT[arm]=hit;out[arm]={'official':E.score_competition(gt,pbank),'predictions':sum(len(b) for b in pbank.values()),'actual':{}}
 for q in T:
  H=hit[q];e=H&G[q];ox={i for i in H if info[i][1]<q and info[i][0]>=q}
  out[arm]['actual'][str(q)]={'TP':len(H),'fp_or_duplicate':out[arm]['predictions']-len(H),'strict_old_geometry_absent':len(e),'strict_scenes':len({info[i][3] for i in e}),'strict_classes':dict(Counter(str(info[i][2]) for i in e)),'wrongclass_only_old':len(ox),'classes':dict(Counter(str(info[i][2]) for i in H)),'own_seed_matches_same_GT':overlap_seed[q]}
save(D/'private-matched-ids.json',{k:{str(q):sorted(v) for q,v in h.items()} for k,h in HIT.items()})
paired={}
for k in 'XS':
 paired[k]={}
 for q in T:
  h=HIT['T'][q];z=HIT[k][q];d=h-z;l=z-h
  paired[k][str(q)]={'T_gained':len(d),'T_lost':len(l),'net':len(h)-len(z),'T_gained_scenes':len({info[i][3] for i in d}),'T_lost_scenes':len({info[i][3] for i in l}),'gained_by_class':dict(Counter(str(info[i][2]) for i in d)),'lost_by_class':dict(Counter(str(info[i][2]) for i in l)),'gained_strict':len(d&G[q]),'lost_strict':len(l&G[q])}
save(D/'aggregate.json',{'scope':'96 disjoint training-side B scenes; no H600 or Test1000; no mature pool','n_GT':len(info),'seed_population':dict(cost),'e05_sha':sha(Path(E.__file__)),'seal_sha':sha(D/'seal-96.json'),'evaluator_sha':sha(Path(__file__)),'matched_ids_on_ssd_sha':sha(D/'private-matched-ids.json'),'old_bank_sha':{k:C.P[k][1] for k in 'FRD'},'opportunities':{str(q):{'old_any_absent':len(G[q]),'absent_with_same_class_separate_seed':len(G[q]&eligible[q])} for q in T},'arms':out,'paired':paired})
print(json.dumps({'n':96,'aggregate_sha':sha(D/'aggregate.json'),'cpu':time.process_time()-cpu,'wall':time.monotonic()-start,'rss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
