"""Only open B GT after verifying the frozen label-free location generator and archive SHA."""
import os,sys,time,resource
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
R=Path.home()/'projects/mmd';V=Path.home()/'.local/share/mmd-q-ssd-20261221';D=V/'astra-window-mass-1222';sys.path.insert(0,str(V/'dot-pose-final-1222'));from freeze import sha,save,load
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable.endswith('/envs/fusion/bin/python')
start=time.monotonic();cpu=time.process_time();seal=load(D/'seal.json');p=D/'blind-mass.npz';assert sha(p)==seal['sha'] and sha(D/'blind.py')==seal['blind_src']
with np.load(p,allow_pickle=False) as f:
 B=f['frames'].tolist();ds={k:f[k].astype(float) for k in 'TCLDG'};am=[int(f['A_fine_multiple']),int(f['A_large_multiple'])]
ds['G']=np.broadcast_to(ds['G'],ds['D'].shape);ds['S']=ds['T'].copy()
ds['S']=np.roll(ds['T'],shift=(3,4),axis=(1,2))
# Freeze selected locations logically before opening the labels: rank exactly 12 per frame and class-tile entries.
picks={}
for k in 'TCSGL':
 r=(ds[k]-ds['D']).reshape(len(B),-1);ii=np.argsort(-r,axis=1,kind='stable')[:,:12];m=np.zeros_like(r,dtype=bool);m[np.arange(len(B))[:,None],ii]=True;picks[k]=m.reshape(ds['D'].shape)
assert all(np.all(m.reshape(len(B),-1).sum(1)==12) for m in picks.values())
def pin(p,h):assert sha(p)==h;return load(p)
g=pin(R/'runs/research/c3r-20261214a/B.json','3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a')
sift={r['gt']:r for r in pin(V/'dot-exemplar-final-1222/OOF-GT-T.json','7f7f93cf74004b5c917fd0e7e3947eb32f6215bb3b1cfc282a8c0016d1439b91')}
F={n:i for i,n in enumerate(B)};img={q['id']:q for q in g['images']};groups=pin(R/'runs/val/mmd-r4a-scene-reviewed.json','2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2')['scene_groups']
Y=np.zeros((700,6,8,12),int);gt={}
for r in g['annotations']:
 if r['iscrowd']:continue
 im=img[r['image_id']];n=Path(im['file_name']).stem;i=F[n];x,y,w,h=r['bbox'];c=r['category_id'];j=min(5,max(0,int(6*(y+h/2)/im['height'])));l=min(7,max(0,int(8*(x+w/2)/im['width'])));Y[i,j,l,c]+=1;v=sift[r['id']];assert v['c']==c and v['sc']==groups[n];gt[r['id']]=(i,j,l,c,v['anyold'],groups[n])
assert len(gt)==5296 and int(Y.sum())==5296
sg=defaultdict(list)
for n in B:sg[groups[n]].append(n)
import hashlib
h=lambda n:hashlib.sha256(('46:mass:'+n).encode()).hexdigest()
rep={F[min(ns,key=h)] for ns in sg.values()};assert len(rep)==290
out={};cnt={}
for tag,imgs in [('all',set(range(700))),('one_per_B_scene',rep)]:
 inds=sorted(imgs);wgt=np.array([1/len(sg[groups[B[i]]]) if tag=='all' else 1. for i in inds]);v=Y[inds];multiple=v>1
 err={}
 for k,x in ds.items():
  z=x[inds]-v;absz=np.abs(z);w=wgt[:,None,None,None];per={}
  for c in range(12):
   j=v[:,:,:,c];f=absz[:,:,:,c];per[str(c)]=dict(gt=int(j.sum()),mae=float(np.average(f.mean((1,2)),weights=wgt)),mse=float(np.average(np.square(f).mean((1,2)),weights=wgt)))
  err[k]=dict(mae=float(np.average(absz.mean((1,2,3)),weights=wgt)),mse=float(np.average((z*z).mean((1,2,3)),weights=wgt)),crowded_mae=float((absz*multiple*w).sum()/np.maximum(1,(multiple*w).sum())),by_class=per)
 scope={i:r for i,r in gt.items() if r[0] in imgs}
 sets={k:{i for i,r in scope.items() if m[r[:4]]} for k,m in picks.items()}
 def detail(ids):
  c=Counter(scope[i][5] for i in ids)
  return {'n':len(ids),'scenes':len(c),'largest_scene':max(c.values(),default=0),'class':dict(Counter(str(scope[i][3]) for i in ids))}
 row={}
 for k,H in sets.items():
  row[k]={}
  for th in [.5,.75,.85,.9,.95]:
   miss={i for i,r in scope.items() if r[4]<th};t=sets['T']&miss;u=H&miss
   row[k][str(th)]={'eligible_absent':len(miss),'gt_in_selected_absent':detail(u),'gt_in_selected_already_had_geo':len(H-miss),'T_wins_vs_arm':detail(t-u),'T_loses_vs_arm':detail(u-t)}
  row[k]['empty_or_unlabelled_selected_slots']=int((picks[k][inds]&(v==0)).sum())
  row[k]['n_slots']=len(inds)*12
 out[tag]={'images':len(inds),'gt':len(scope),'scene_weighted_count_errors':err,'locations_not_boxes':row,'n_true_multicells':int(multiple.sum()),'objects_in_multicells':int(v[multiple].sum()),'large_true_multicells':int((v.reshape(-1,3,2,4,2,12).sum((2,4))>1).sum())}
save(D/'aggregate.json',{'scope':'authorization CPU-only region-class selection; all GT comparisons after native seal; not true box detections, official mAP, or counts supplied to generator','A_true_multicells_fine_coarse':am,'seal_sha':sha(D/'seal.json'),'evaluator_sha':sha(Path(__file__)),'results':out})
print('sha',sha(D/'aggregate.json'),'cpu',time.process_time()-cpu,'wall',time.monotonic()-start,'rss_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
