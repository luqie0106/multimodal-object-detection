import os,sys,time,resource
from collections import defaultdict,Counter
from pathlib import Path
V=Path.home()/'.local/share/mmd-q-ssd-20261221';R=Path.home()/'projects/mmd';D=V/'astra-sibling-capsule-1222';sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,save,load
sys.path.insert(0,str(R));import e05_competition_eval as E
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
t=time.monotonic();cpu=time.process_time()
def pin(p,h):
 assert sha(p)==h;return load(p)
sib=pin(R/'runs/research/sib1-exemplar-sibling-20261216a/native.json','2cb3149cd0af873b48c814e419633d65361d5a970785a17ca213c38c62bf40c4')['results']
req=pin(R/'runs/research/sib0-exemplar-sibling-20261216a/requests.json','9b656b9c4fc61977ca2ee3e8cf1d752d207b6409c5feb06042417c41b562092a')['requests']
g=pin(R/'runs/research/c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a')
sift={r['gt']:r for r in pin(V/'dot-exemplar-final-1222/OOF-GT-T.json','7f7f93cf74004b5c917fd0e7e3947eb32f6215bb3b1cfc282a8c0016d1439b91')}
by=defaultdict(list);raw=defaultdict(dict)
for r in g['annotations']:
 if not r['iscrowd']:by[r['image_id']].append(r)
assert len(sib)==len(req)==700 and len(sift)==5296 and set(sift)=={r['id'] for rr in by.values() for r in rr}
for im in g['images']:
 k=Path(im['file_name']).stem;w,h=im['width'],im['height'];gt=[]
 for r in by[im['id']]:
  x,y,b,d=r['bbox'];gt.append((r['id'],r['category_id'],(x/w,y/h,(x+b)/w,(y+d)/h)))
 for rr in req[k]:
  c,l,t0,r,b,p=rr;c=int(c);gs=[(i,box) for i,cl,box in gt if cl==c]
  if not gs:continue
  seed=max(gs,key=lambda v:E.iou(v[1],(l,t0,r,b)));seed=seed[0] if E.iou(seed[1],(l,t0,r,b))>=.5 else None
  for a in 'EN':
   row=sib[k]['requests'][str(c)][a]['row']
   if not row:continue
   i,bb=max(gs,key=lambda v:E.iou(v[1],row['box_xyxy']));assert i not in raw[a]
   raw[a][i]=(E.iou(bb,row['box_xyxy']),seed is not None and seed!=i)
out={}
for j,tau in enumerate(E.IOU_THRESHOLDS):
 G={i for i,r in sift.items() if r['anyold']<tau};S={i for i,v in sift.items() if v['matched'][j]};s=G&S
 d={a:{i for i,(ov,ok) in raw[a].items() if ok and ov>=tau} for a in 'EN'}
 def ns(ids):return dict(n=len(ids),scenes=len({sift[i]['sc'] for i in ids}),by_class=dict(Counter(str(sift[i]['c']) for i in ids)))
 out[str(tau)]={'raw_old_anyclass_absent':len(G),'SIFT_strict':ns(s),'E_no_native_geom':ns(d['E']&G),'N_no_native_geom':ns(d['N']&G),'both_EN_on_missing':ns(d['N']&d['E']&G),'E_not_N_or_SIFT':ns((d['E']-d['N']-S)&G),'N_not_E_or_SIFT':ns((d['N']-d['E']-S)&G),'E_ordinary_true_sibling_hits':len(d['E']),'N_ordinary_true_sibling_hits':len(d['N'])}
save(D/'capsule.json',{'split':'B700 existing native outputs only; one query per class and image, max 6; no GPU AP or rerun','n':len(sift),'by_iou':out})
print('SHA',sha(D/'capsule.json'),'cpu',time.process_time()-cpu,'wall',time.monotonic()-t,'RSS_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
