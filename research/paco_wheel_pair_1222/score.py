"""Open B only after verifying final T/S/O/F/Q candidate seals and source lineage."""
import os,sys,time,resource
from pathlib import Path
from collections import defaultdict,Counter
H=Path.home();R=H/'projects/mmd';V=H/'.local/share/mmd-q-ssd-20261221';D=V/'astra-paco-wheel-support-1222'
sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import load,sha,save
sys.path.insert(0,str(R));import e05_competition_eval as E
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
def pin(p,h):assert sha(p)==h;return load(p)
s=load(D/'pair-seal.json');assert not s['B_GT_read'] and s['n_B']==96 and sha(D/'pair_blind.py')==s['code'] and sha(D/'fit-A.json')==s['fit_sha']
b=pin(D/'paired-B.json.gz',s['paired_sha'])
for n,x in b.items():
 assert len(x['O'])==len(x['T'])==len(x['S'])<=4 and x['Q']==x['F'][:4]
 assert all(z[0]==5 for rows in x.values() for z in rows)
 assert [z[-1]for z in x['O']]==[z[-1]for z in x['T']]==[z[-1]for z in x['S']]
t=time.monotonic();cpu=time.process_time()
spec=pin(R/'runs/research/c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a')
old={i['gt']:i for i in pin(V/'dot-exemplar-final-1222/OOF-GT-T.json','7f7f93cf74004b5c917fd0e7e3947eb32f6215bb3b1cfc282a8c0016d1439b91')}
anno=defaultdict(list)
for v in spec['annotations']:
 if not v['iscrowd']:anno[v['image_id']].append(v)
gt={};ids={};meta={}
for q in spec['images']:
 n=q['file_name']
 if n not in b:continue
 w,h=q['width'],q['height'];G=[]
 for j,r in enumerate(anno[q['id']]):
  c=r['category_id'];l,t0,W,Hh=r['bbox'];box=E.Box(c,((l+W/2)/w,(t0+Hh/2)/h,W/w,Hh/h));G.append(box);ids[n,j]=r['id'];meta[r['id']]=box
 gt[n]=G
assert len(gt)==96 and all(meta[i].category==old[i]['c'] for i in meta)
F={n:[E.Box(v[0],tuple(v[1:5]),v[5]) for v in b[n]['F']] for n in gt}
T=E.IOU_THRESHOLDS
covered={i:max((E.iou(meta[i].xyxy,z.xyxy) for z in F[n]),default=0) for (n,j),i in ids.items() if meta[i].category==5}
truth={i for i in meta if meta[i].category==5}
wins={};out={}
for k in 'OTSFQ':
 u={};wins[k]={q:set() for q in T}
 for n,x in b.items():
  u[n]=E.top_predictions([E.Box(z[0],tuple(z[1:5]),z[5]) for z in x[k]])
  for tau in T:
   used=set()
   for box in u[n]:
    cand=[(E.iou(z.xyxy,box.xyxy),i) for i,z in enumerate(gt[n]) if z.category==5 and i not in used]
    if cand:
     i,j=max(cand,key=lambda a:(a[0],-a[1]))
     if i>=tau:used.add(j);wins[k][tau].add(ids[n,j])
 out[k]={'AP':E.score_competition(gt,u),'rows':sum(map(len,u.values())),'nonempty':sum(bool(z) for z in u.values())}
def n(z):return dict(n=len(z),scenes=len({old[i]['sc'] for i in z}))
z={}
for q in T:
 prior={i for i in truth if old[i]['anyold']<q};prior50={i for i in truth if old[i]['anyold']<.5}
 nc={i for i in prior if covered[i]<q};m={k:y[q] for k,y in wins.items()};p=m['T']
 z[str(q)]=dict(old_gap=n(prior),old_broad_gap=n(prior50),actual={k:dict(tp=n(oldmatch),nonTP=out[k]['rows']-len(oldmatch),strict_old=n(oldmatch&prior),strict_broad=n(oldmatch&prior50),T_gained=n(p-oldmatch),T_lost=n(oldmatch-p),T_strict_gained=n((p-oldmatch)&prior),T_strict_lost=n((oldmatch-p)&prior)) for k,oldmatch in m.items()},T_independent_old_and_F=n(p&nc),T_independent_both_controls_and_F=n((p-m['O']-m['S']-m['F'])&nc))
save(D/'paired-result.json',{'scope':'B96 actual official native; not mature, online, or training','pair_seal':sha(D/'pair-seal.json'),'score_src':sha(Path(__file__)),'n_GT':len(meta),'n_bike':n(truth),'arms':out,'thresholds':z})
print(sha(D/'paired-result.json'),time.process_time()-cpu,time.monotonic()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
