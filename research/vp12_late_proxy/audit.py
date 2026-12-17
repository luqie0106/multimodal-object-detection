"""Frozen one-candidate, uncalibrated B700 proxy audit. No Test1000 prediction rows read."""
import os,sys,hashlib,gzip,json,time,resource
from pathlib import Path
from collections import Counter
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
s0=time.monotonic()
root=Path.cwd()
r20=root/'runs/research/r20-lgf-20261215a'
sys.path[:0]=[str(root),str(r20/'src')]
import clusters as c
from e05_competition_eval import Box, iou, top_predictions, score_competition,valid_box
from collections import defaultdict
dev=root/'runs/research/yoloe-vp12-20261217a'
pins={'V0': 'adecc0a7c3c3b5f3df30898516ce58cc5ed410572772420607540cb4dd5d7a9d', 'V1': 'dd0575dba5e3ddb7d9c80ebad79b010c36f84d0de556edce3f9a38da9858f636'}
stems,gt,_=c.annotation('B')
sealed=json.loads((dev/'result/report.json').read_bytes())
f,r,d=[c.candidates(path,stems) for path in (c.FA['B'],r20/'R/B.json.gz',r20/'D/B.json.gz')]
base={s:c.trace([f[s],r[s],d[s]],[2,4,4],verify=False)[0][:100] for s in stems}
assert len(stems)==700 and sum(map(len,gt.values()))==5296

def late(anchor,native):
 for y in native:assert valid_box(y)
 assert all(b.confidence>=a.confidence for b,a in zip(native,native[1:]))
 # Candidate must beat the weakest final score to occupy an existing seat,
 # and be same-class nonduplicate vs all unchanged anchor rows under fixed .70 native suppression.
 for y in native:
  if len(anchor)==100 and y.confidence<=anchor[-1].confidence:break
  if y.confidence>=.001 and not any(y.category==a.category and iou(y.xyxy,a.xyxy)>=.70 for a in anchor):
   return top_predictions([*anchor,y]),y
 return anchor,None

def metrics(rows):
 a=score_competition(gt,rows)
 return dict(mAP=a['mAP50-95'],by_iou=a['by_iou'],per_class=a['per_class'])

val=metrics(base)
assert val['mAP']==sealed['W0']['mAP50-95']
out={'scope':'B700 three-family WBF-only proxy; not RealCredit, SAM33, Agree20, HS or production.',
 'selection':'Highest pre-existing native score among legal rows; at most one candidate; same-class IoU<.70 vs all anchor rows, confidence > old tail if full. Uncalibrated scores, unchanged original coordinates; deterministic original order ties. Not tuned.',
 'metrics':{'W0':val},'trace':{}}
for arm,h in pins.items():
 p=dev/'result'/f'{arm}.json.gz';assert hashlib.sha256(p.read_bytes()).hexdigest()==h
 with gzip.open(p,'rt') as stream:raw=json.load(stream)
 add={};lateout={};counts=Counter(); strict=defaultdict(Counter)
 for s in stems:
  y=[Box(int(a[0]),tuple(a[1:5]),a[5]) for a in raw[s]]
  pred,clusters,_=c.trace([f[s],r[s],d[s],y],[2,4,4,2],verify=False)
  assert len(pred)==len(clusters)
  has=[any(x[:,3]==3) for x in clusters]
  solely=[all(x[:,3]==3) for x in clusters]
  counts.update(raw=len(y),fused_supported=sum(has),top100_supported=sum(has[:100]),
   fused_independent=sum(solely),top100_independent=sum(solely[:100]))
  add[s]=pred[:100];lateout[s],chosen=late(base[s],y)
  if chosen is not None:
   counts.update(late_insert=1,late_displaced=int(len(base[s])==100))
  sf=[b for b,t in zip(pred,has) if t]; st=[b for b,t in zip(pred[:100],has[:100]) if t]
  for g in gt[s]:
   def high(a):return max((iou(b.xyxy,g.xyxy) for b in a if b.category==g.category),default=0.)
   w0,y0,wbf,top,new,anytop=[high(a) for a in (base[s],y,sf,st,[chosen] if chosen is not None else [],pred[:100])]
   for q in (.50,.75,.90,.95):
    # These are GT box-coverage probabilities, not ranked AP/matches; conservative monotone sequential retention subset.
    if w0<q<=y0:
     z=strict[str(q)];z['native_uncovered_by_base']+=1
     z['with_supported_wbf_geometry']+=int(wbf>=q)
     z['with_supported_wbf_top100']+=int(top>=q)
     z['with_any_add_top100']+=int(anytop>=q)
     z['chosen_late']+=int(new>=q)
 a=metrics(add);assert a['mAP']==sealed[arm+'_add']['mAP50-95']
 out['metrics'][arm+'_add']=a;out['metrics'][arm+'_late']=metrics(lateout)
 out['trace'][arm]=dict(rows=counts,coverage=strict)
r=resource.getrusage(resource.RUSAGE_SELF)
out['resource']=dict(cpu_s=r.ru_utime+r.ru_stime,wall_s=time.monotonic()-s0,gpu=0,peak_rss_kib=r.ru_maxrss)
print(json.dumps(out,indent=2))
