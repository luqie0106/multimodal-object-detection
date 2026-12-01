"""CPU GT diagnostics, fixed actual V10 WBF clusters; never deployment predictions."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import ensemble_boxes.ensemble_boxes_wbf as W
import r22_codex_research as A
from postproc_eval import fuse, submit
from e05_competition_eval import Box
from r9_cpu.util import same_class_iou
R=A.R
OUT=Path('runs/val/mmd-r23-codex')
def box(r):
 x1,y1,x2,y2=r[4:]; return Box(int(r[0]),((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),min(float(r[1]),1.))
def trace(per,weights):
 filtered=W.prefilter_boxes([[list(np.clip(b.xyxy,0,1)) for b in rows] for rows in per],[[b.confidence for b in rows] for rows in per],[[b.category for b in rows] for rows in per],np.array(weights),.001)
 allrows=[]; members=[]
 for rows in filtered.values():
  clusters=[]; weighted=np.empty((0,8))
  for r in rows:
   ix,_=W.find_matching_box_fast(weighted,r,.75)
   if ix<0: clusters.append([r.copy()]); weighted=np.vstack((weighted,r.copy()))
   else: clusters[ix].append(r); weighted[ix]=W.get_weighted_box(clusters[ix],'avg')
  for i,c in enumerate(clusters): weighted[i,1]=weighted[i,1]*min(len(weights),len(c))/np.array(weights).sum()
  allrows.extend(weighted); members.extend([[box(r) for r in c] for c in clusters])
 allrows=np.array(allrows); order=allrows[:,1].argsort()[::-1]
 return [box(allrows[i]) for i in order],[members[i] for i in order]
def quality(gt,rows):
 m=same_class_iou(gt,rows); return m.max(axis=1) if len(gt) else np.zeros(len(rows))
def rank(gt,rows):
 return [Box(b.category,b.xywh,float(.01+.98*q)) for b,q in zip(rows,quality(gt,rows))]
def cover(gt,rows):
 m=same_class_iou(gt,rows); out=[]
 for t in (.5,.75,.9,.95):
  edges=m>=t
  out.append([int(edges.any(axis=0).sum()),int((maximum_bipartite_matching(csr_matrix(edges),perm_type='column')>=0).sum())])
 return np.array(out)
def main():
 OUT.mkdir(exist_ok=False,parents=True); start=time.monotonic(); d=A.load(); names,ws=R.components(d,dict(Y=3.5,R=2,D=2,F=4)); names+=['W']; ws+=[4]
 banks={n:({s:R.nms(d['banks'][n][s],.7) for s in d['stems']} if n in ('F','W') else d['banks'][n]) for n in names}
 saved=R.unpack(R.read('runs/val/mmd-r22-codex/predictions/V10.json.gz'))
 variants={n:{} for n in ('base','coord','rank','joint','full_rank','full_joint')}; counts={k:np.zeros((4,2),int) for k in ('input','full','base','coord')}; sizes=[]; improved=0
 for s in d['stems']:
  gt=d['truth'][s]; full,clusters=trace([banks[n][s] for n in names],ws)
  expected=fuse([banks[n][s] for n in names],.75,ws)
  if full!=expected:
   print(s,len(full),len(expected),[(a,b) for a,b in zip(full,expected) if a!=b][:2],flush=True)
   raise AssertionError('trace parity')
  base=submit(full,0); assert base==saved[s]
  # Anchor each cluster to its original fused box's closest same-class GT.
  m=same_class_iou(gt,full); chosen=[]
  for i,(b,cs) in enumerate(zip(full,clusters)):
   options=[b]+cs
   if len(gt) and m[i].max()>0:
    anchor=gt[int(m[i].argmax())]; vals=quality([anchor],options); j=int(vals.argmax()); improved+=j!=0; best=options[j]
   else: best=b
   chosen.append(Box(b.category,best.xywh,b.confidence))
  # Preserve original top100 membership/order exactly, including score threshold.
  ids=[i for i,b in enumerate(full) if b in base]; assert [full[i] for i in ids]==base
  coord=[chosen[i] for i in ids]
  variants['base'][s]=base; variants['coord'][s]=coord
  variants['rank'][s]=rank(gt,base); variants['joint'][s]=rank(gt,coord)
  variants['full_rank'][s]=submit(rank(gt,full),0); variants['full_joint'][s]=submit(rank(gt,chosen),0)
  for key,rows in [('input',sum([banks[n][s] for n in names],[])),('full',full),('base',base),('coord',coord)]: counts[key]+=cover(gt,rows)
  sizes.append([len(full),len(base)])
 results={}
 for name,rows in variants.items():
  sc=R.metrics(d['truth'],rows); R.cache(OUT/'predictions'/f'{name}.json.gz',rows); results[name]={'metrics':sc,'prediction_sha256':R.sha(OUT/'predictions'/f'{name}.json.gz')}; print(name,sc['mAP50-95']*100,flush=True)
 assert abs(results['base']['metrics']['mAP50-95']-.584621190008)<1e-10
 R.save(OUT/'results.json',{'results':results,'coverage_thresholds':[.5,.75,.9,.95],'coverage_columns':['independent_GT','maximum_one_to_one'],'coverage':counts,'cluster_sizes':sizes,'coordinate_improved_clusters_full':improved,'weights':ws,'names':names,'source_sha256':R.sha(__file__),'reference_sha256':R.sha('runs/val/mmd-r22-codex/predictions/V10.json.gz'),'wall_seconds':time.monotonic()-start,'exit_code':0})
if __name__=='__main__': main()
