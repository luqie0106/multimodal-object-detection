"""Re-read only the sealed aligned Grid-RCNN B32 detection rows, no network forward."""
from pathlib import Path
import os,sys,time,resource
from collections import defaultdict,Counter
R=Path.home()/'projects/mmd';V=Path.home()/'.local/share/mmd-q-ssd-20261221';D=V/'astra-grid-fresh64-1222';Z=V/'truncation-1222/gridrcnn'
sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,load,save
sys.path.insert(0,str(R));import e05_competition_eval as E
t=time.monotonic();c=time.process_time()
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
def pin(p,h):assert sha(p)==h;return load(p)
s=load(D/'paired-terminal.json');assert sha(D/'pair64.py')==s['pair_src'] and sha(D/'native-terminal.json')==s['native_terminal']
native=load(D/'native-terminal.json');raw=pin(D/'seal.json',native['native_seal'])
assert sha(D/'blind64.py')==native['wrapper_src'] and all(sha(D/'blind'/(n+'.json.gz'))==x for n,x in raw.items())
matched=pin(D/'matched64.json.gz',s['sha']);assert len(matched)==64 and set(raw)==set(matched)
ro=load(D/'roster64.json');assert set(matched)=={Path(a['file_name']).stem for a in ro['images']} and ro['wrapper_src']==native['wrapper_src']
gt=pin(R/'runs/research/c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a')
old={i['gt']:i for i in pin(V/'dot-exemplar-final-1222/OOF-GT-T.json','7f7f93cf74004b5c917fd0e7e3947eb32f6215bb3b1cfc282a8c0016d1439b91')}
an=defaultdict(list)
for r in gt['annotations']:
 if not r['iscrowd']:an[r['image_id']].append(r)
G={};gi={}
for im in gt['images']:
 n=Path(im['file_name']).stem
 if n not in matched:continue
 W,H=im['width'],im['height'];G[n]=[]
 for j,r in enumerate(an[im['id']]):
  x,y,w,h=r['bbox'];id=r['id'];assert old[id]['c']==r['category_id'];gi[n,j]=id
  G[n].append(E.Box(r['category_id'],((x+w/2)/W,(y+h/2)/H,w/W,h/H)))
assert len(G)==64 and len(gi)>0 and len({old[i]['sc'] for i in gi.values()})<=64
def Dsc(q):
 return dict(n=len(q),all_old50_blanks=sum(old[i]['anyold']<.5 for i in q),class_ids=dict(Counter(str(old[i]['c']) for i in q)),scenes=len({old[i]['sc'] for i in q}))
def box(r,k):
 x,y,X,Y=r[k];return E.Box(r['c'],((x+X)/2,(y+Y)/2,X-x,Y-y),r['p'])
native_rows=sum(map(len,matched.values()));no_S=sum('S' not in r for rows in matched.values() for r in rows)
invalid={a:sum((a in r) and not E.valid_box(box(r,a)) for rows in matched.values() for r in rows) for a in 'OTS'}
joint={n:[r for r in rows if all(a in r and E.valid_box(box(r,a)) for a in 'OTS')] for n,rows in matched.items()}
seats=sum(map(len,joint.values()));assert native_rows-no_S-sum(invalid.values())<=seats<=native_rows-no_S
wins={};meta={}
for a in 'OTS':
 A={};wins[a]={q:set() for q in E.IOU_THRESHOLDS}
 for n,rows in joint.items():
  z=[]
  for r in rows:
   x,y,X,Y=r[a];p=E.Box(r['c'],((x+X)/2,(y+Y)/2,X-x,Y-y),r['p'])
   assert E.valid_box(p);z.append(p)
  A[n]=E.top_predictions(z);assert len(A[n])==len(rows)
  for tau in E.IOU_THRESHOLDS:
   used=set()
   for q in A[n]:
    box=[(E.iou(q.xyxy,g.xyxy),j) for j,g in enumerate(G[n]) if g.category==q.category and j not in used]
    if not box:continue
    v,j=max(box,key=lambda x:(x[0],-x[1]))
    if v>=tau:used.add(j);wins[a][tau].add(gi[n,j])
 meta[a]=E.score_competition(G,A)
out={}
for q in E.IOU_THRESHOLDS:
 pick={i for i in gi.values() if old[i]['anyold']<q}
 w={k:v[q] for k,v in wins.items()};out[str(q)]=dict(eligible=Dsc(pick),arms={k:dict(matched=Dsc(u),fp_or_duplicate=seats-len(u),old_absent_match=Dsc(u&pick),gain_vs_T=Dsc(u-w['T']),T_gain_vs=Dsc(w['T']-u),T_strict_gain_vs=Dsc((w['T']-u)&pick),T_strict_loss_vs=Dsc((u-w['T'])&pick)) for k,u in w.items()},T_strict_not_O_or_S=Dsc((w['T']-(w['O']|w['S']))&pick))
save(D/'grid64.json',dict(scope='Scene-disjoint new B64 vs development B32 on existing B700; fixed matched rows/class/conf/ordering; native E05, not mature AP',n_initial_rows=native_rows,n_scored_common_valid=seats,native_invalid_counts=invalid,no_matched_S=no_S,labels_scene_sz=64,n_gt=len(gi),matched_seal_sha=sha(D/'paired-terminal.json'),label_free_roster_sha=sha(D/'roster64.json'),official=meta,by_iou=out,scorer_sha=sha(Path(__file__))))
print('cpu',time.process_time()-c,'wall',time.monotonic()-t,'RSS',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'result',sha(D/'grid64.json'))
