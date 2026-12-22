"""Score only after 96 frame SHAs validated. No detector import, image, or inference."""
from pathlib import Path
import os,sys,json,time,resource
from collections import Counter,defaultdict
import numpy as np
R=Path.home()/'projects/mmd';V=Path.home()/'.local/share/mmd-q-ssd-20261221';D=V/'astra-native-reobserve-1222';sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,save,load
sys.path.insert(0,str(R));import e05_competition_eval as E
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
start=time.monotonic();cpu=time.process_time()
def pin(p,h):assert sha(p)==h;return load(p)
seal=load(D/'seal-96.json');assert seal['src']==sha(D/'blind_r2.py') and seal['prefix69']==sha(D/'seal-partial-69.json') and len(seal['raw'])==96
sh={q['name']:q for p,h in seal['raw'].items() for q in [pin(D/'shards'/p,h)]}
B=pin(R/'runs/research/c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a');sift={r['gt']:r for r in pin(V/'dot-exemplar-final-1222/OOF-GT-T.json','7f7f93cf74004b5c917fd0e7e3947eb32f6215bb3b1cfc282a8c0016d1439b91')}
g=defaultdict(list)
for r in B['annotations']:
 if not r['iscrowd']:g[r['image_id']].append(r)
gt={};info={};ids={}
for im in B['images']:
 n=Path(im['file_name']).stem
 if n not in sh:continue
 z=sh[n];W,H=z['wh'];assert [im['width'],im['height']]==[W,H];gt[n]=[]
 for j,r in enumerate(g[im['id']]):
  x,y,w,h=r['bbox'];pt=((x+w/2)/W,(y+h/2)/H,w/W,h/H);bb=E.Box(r['category_id'],pt);gt[n].append(bb);i=r['id'];assert sift[i]['c']==r['category_id'];ids[n,j]=i
  xx,yy=pt[:2];u=min(5,max(0,int(6*yy)));v=min(7,max(0,int(8*xx)));c=bb.category
  old=sift[i]['anyold'];fc=max((E.iou(bb.xyxy,(a/W,b/H,X/W,Y/H)) for _,_,a,b,X,Y in z['full_raw_COCO']),default=0)
  ok=any(q['uvc']==[u,v,c] for q in z['requests']);info[i]=(old,fc,c,sift[i]['sc'],max(W,H)>1024,ok)
A={};hits={}
def detail(s):return dict(n=len(s),scenes=len({info[i][3] for i in s}),classes=dict(Counter(str(info[i][2]) for i in s)),hires=sum(info[i][4] for i in s))
for a in 'FTDS':
 preds={};hits[a]={t:set() for t in E.IOU_THRESHOLDS}
 for n,z in sh.items():
  rows=[p for p in z['arms'][a] if p is not None];pb=[E.Box(int(c),((l+r)/2,(t+b)/2,r-l,b-t),cf) for c,cf,l,t,r,b in rows]
  q=E.top_predictions(pb);assert len(q)==len(pb);preds[n]=q
  for th in E.IOU_THRESHOLDS:
   used=set()
   for pp in q:
    val=[(E.iou(t.xyxy,pp.xyxy),j) for j,t in enumerate(gt[n]) if t.category==pp.category and j not in used]
    if val:
     ov,j=max(val,key=lambda v:(v[0],-v[1]))
     if ov>=th:used.add(j);hits[a][th].add(ids[n,j])
 A[a]={'official':E.score_competition(gt,preds),'rows':sum(len(v) for v in preds.values()),'images_with_rows':sum(bool(v) for v in preds.values())}
ex={}
for th in E.IOU_THRESHOLDS:
 old={i for i,v in info.items() if v[0]<th};strict={i for i in old if info[i][1]<th};old50={i for i,v in info.items() if v[0]<.5}
 ex[str(th)]={'n_anyold_missing':len(old),'old_missing_in_requested_cls_cell':detail({i for i in old if info[i][5]}),'old_and_whole_donor_missing':len(strict)}
 for a in 'FTDS':
  h=hits[a][th];q=hits['T'][th];ex[str(th)][a]={'actual':detail(h),'nonTP':A[a]['rows']-len(h),'hit_on_anyold_missing':detail(h&old),'hit_also_missing_in_whole_donor':detail(h&strict),'hit_on_broad_old50_missing':detail(h&old50),'T_gained':detail(q-h),'T_lost':detail(h-q),'T_gained_on_strict':detail((q-h)&strict),'T_lost_on_strict':detail((h-q)&strict)}
 ex[str(th)]['T_not_FSD_and_missing_all_old_and_full_donor']=detail((hits['T'][th]-hits['F'][th]-hits['S'][th]-hits['D'][th])&strict)
requests=[q for v in sh.values() for q in v['requests']]
save(D/'aggregate.json',{'scope':'96 prior B training scenes; sparse official scores, not mature/online','n_gt':len(info),'requests':len(requests),'requests_hires':sum(len(z['requests']) for z in sh.values() if max(z['wh'])>1024),'request_classes':dict(Counter(str(q['uvc'][2]) for q in requests)),'exact_ZK':sum(q['coincide_ZK'] for q in requests),'exact_R29':sum(q['coincide_R29'] for q in requests),'distinct_physical_forwards':sum(z['physical'] for z in sh.values()),'seal_sha':sha(D/'seal-96.json'),'ranked':A,'cohorts':ex,'scorer_sha':sha(Path(__file__))})
print('aggregate',sha(D/'aggregate.json'),'cpu',time.process_time()-cpu,'wall',time.monotonic()-start,'RSS KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
