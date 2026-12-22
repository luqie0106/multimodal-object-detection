"""Read-only capacity audit: strict class-free native geometry is not a semantic TP."""
from cut_native import *
from collections import defaultdict,Counter
import numpy as np
def main():
 os.chdir(R)
 from score import cc
 import e05_competition_eval as E
 z=load(D/'class-seal.json');assert z['prediction_sha']==sha(D/'blind-native.json.gz');raw=load(D/'blind-native.json.gz');s=load(D/'score.json')
 ix=cc();b=ix.load('B');pred={k:ix.load(k) for k in 'FRD'};pred['F']=pred['F']['rows'];A=defaultdict(list)
 for a in b['annotations']:
  if not a['iscrowd']:A[a['image_id']].append(a)
 rec=defaultdict(list);scenes={x['file']:x['scene'] for x in roster(96)}
 for im in b['images']:
  fn=im['file_name']
  if fn not in raw:continue
  ys=A[im['id']];w,h=im['width'],im['height'];cl=np.array([y['category_id'] for y in ys]);xx=np.asarray([y['bbox'] for y in ys],float).reshape(-1,4);xx[:,2:]+=xx[:,:2];xx/=np.array([w,h,w,h]);old=np.vstack([a[Path(fn).stem] for a in pred.values()]);old=old[(old[:,3]>0)&(old[:,4]>0)];og=ix.iou(xx,ix.xy(old[:,1:5])).max(1)
  for a in 'TFS':
   bb=np.asarray(raw[fn][a]).reshape(-1,6);ov=ix.iou(xx,bb[:,2:]);geom=ov.max(1);same=(ov*(cl[:,None]==bb[:,0])).max(1)
   for j,g in enumerate(ys):rec[a].append((fn,j,int(cl[j]),float(og[j]),float(geom[j]),float(same[j])))
 out={};seq=list(E.IOU_THRESHOLDS)
 for a,rr in rec.items():
  out[a]=[]
  for t in seq:
   strict=[v for v in rr if v[3]<t];op=[v for v in strict if v[4]>=t];cls=[v for v in op if v[5]>=t];out[a].append({'old_geometry_absent':len(strict),'new_native_class_free':len(op),'new_native_scenes':len({scenes[v[0]] for v in op}),'classfree_by_class':dict(Counter(E.CLASSES[v[2]] for v in op)),'same_class_before_1to1':len(cls),'old_absent_actual_semantic_TP':s['results'][a]['thresholds'][str(t)]['old_any_absent']})
 save(D/'geometry-ledger.private.json.gz',dict(rec));save(D/'geometry-summary.json',{'iou':seq,'scope':'training-side B96, 96 scenes; no mature-pool claim','arm':out,'private_sha':sha(D/'geometry-ledger.private.json.gz')})
if __name__=='__main__':main()
