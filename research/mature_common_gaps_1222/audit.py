"""Only existing hashes and frozen winners, no detector/fusion/scoring work."""
import os,sys,json,gzip,hashlib,resource,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
H=Path.home();R=H/'projects/mmd';V=H/'.local/share/mmd-q-ssd-20261221';D=V/'astra-common-gaps-1222'
sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,load,save
X=R/'runs/research';A=X/'astra-mask-vanilla-extend-prep-20261221a/E5/score'
P0='P2E2';P1='P13E2';TS=[.5,.75,.85,.9,.95]
assert sys.executable.endswith('/envs/fusion/bin/python') and not os.environ['CUDA_VISIBLE_DEVICES']
t=time.monotonic();tc=time.process_time()
def p(f,h):assert sha(f)==h;return f
gt=load(p(R/'runs/val/mmd-r9b/joint-v1/truth.json.gz','3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'))['truth']
g=load(p(R/'runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'))['scene_groups']
atr=load(p(R/'runs/data/mmd-r11-coco/train.json','c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'))['images']
old_scene={g[n] for a in atr if (n:=Path(a['file_name']).stem) in g};novel={n for n in gt if g[n] not in old_scene};assert len(novel)==145
w={}
for k,h in [(P0,'70f5fd7e3e2ee3f945e07c3f992eecea139a52952e9fbd6ed7b4a9f99fda9c09'),(P1,'e56725cddbefb383cd0a35b4f0653ce3221f15d0fc83b27831c05b8f25309ee8')]:
 with np.load(p(A/f'{k}-A.npz',h),allow_pickle=False) as f:
  n=f['stems'].tolist();w[k]=f['winners'];assert w[k].shape==(4028,10) and len(n)==600 and set(n)==set(gt)
  if k==P0:ns=n
  else:assert ns==n
info={(s,i):(g[s],s in novel,int(r[0]),(max(0.,r[3])*max(0.,r[4]))**.5*1024,min(r[3],r[4])*1024) for s in ns for i,r in enumerate(gt[s])};ix={q:i for i,q in enumerate(info)};assert len(ix)==4028
events=X/'dot62-h600-proof-20261221a/output-r2/target-events.jsonl.gz'
strict=defaultdict(lambda:defaultdict(set));hint=defaultdict(lambda:defaultdict(set));matched=defaultdict(lambda:defaultdict(set));known=defaultdict(dict);sources=set()
rows=0
with gzip.open(p(events,'99474ae05f1a812a8233118eeba1e00e19b1cfd856a9cda1790d1e287450b3d9'),'rt') as f:
 for ln in f:
  r=json.loads(ln);rows+=1;th=r['threshold'];j=(r['stem'],r['gt_idx']);k=r['pool'];e=r['experiment'];sources.add(e);assert info[j][2]==r['cat'] and list(gt[j[0]][j[1]])==r['target']
  i=ix[j];l=int(round((th-.5)*20));assert w[k][i,l]==r['base_final_slot']
  prev=known[th].setdefault(j,(r['old_any_iou'],r['old_same_iou']));assert prev==(r['old_any_iou'],r['old_same_iou'])
  if r['native_iou']>=th:hint[th][e].add(j)
  if r['bucket']=='old_any_missing':
   strict[th][e].add(j)
   if r['status']=='gained':matched[th][e,k].add(j)
def describe(ids):
 c=Counter(info[i][2] for i in ids);si=Counter(info[i][0] for i in ids)
 return dict(n=len(ids),novel=sum(info[i][1] for i in ids),cats=dict(c),scenes=len(si),max_one_scene=max(si.values(),default=0),size_geom_eq1024={str(a):sum(info[i][3]<a for i in ids) for a in (16,32,64)},short_eq1024={str(a):sum(info[i][4]<a for i in ids) for a in (16,32,64)})
def f(t,cohort):
 l=int(round((t-.5)*20));xm={k:{j for j in cohort if w[k][ix[j],l]<0} for k in w};both=xm[P0]&xm[P1];k=known[t];reason=defaultdict(set)
 for j in both:
  tag='unwitnessed_geometry' if j not in k else 'no_eligible_old_any' if k[j][0]<t else 'no_eligible_old_same' if k[j][1]<t else 'eligible_old_geometry_unmatched'
  reason[tag].add(j)
 return dict(gt=len(cohort),P2_missing=len(xm[P0]),P13_missing=len(xm[P1]),both=describe(both),reason={u:describe(v) for u,v in reason.items()},any_source_seen_strict=describe(set().union(*strict[t].values())&both),strict_and_gain_both=describe(set().union(*(matched[t][e,P0]&matched[t][e,P1] for e in sources))&both),any_source_native_correct=describe(set().union(*hint[t].values())&both),by_source_strict_either_and_both={e:[len(strict[t][e]&both),len((matched[t][e,P0]|matched[t][e,P1])&both),len(matched[t][e,P0]&matched[t][e,P1]&both)] for e in sorted(sources)})
out={str(t):{'all':f(t,set(ix)),'novel145':f(t,{j for j in ix if j[0] in novel})} for t in TS}
save(D/'aggregate.json',{'scope':'canonical A+L/B maturity baseline only; frozen indices; census of common final misses and selected ledger evidence, not #250 full backend or complete raw-geometry decomposition','events':rows,'sources':sorted(sources),'by_iou':out})
print(sha(D/'aggregate.json'),'CPU',time.process_time()-tc,'wall',time.monotonic()-t,'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
