"""R22 Mac CPU study on H600; no detector inference or test data."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
from collections import defaultdict
import argparse, time, resource
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
import r14_astra_research as R
import r15_score as P
from r9_cpu.util import arr, iou_matrix, same_class_iou
from postproc_eval import fuse, submit
from e05_competition_eval import Box

OUT=Path('runs/val/mmd-r22-codex')
SRC=Path('runs/val/mmd-r15-jobs/job-20261129-003315/deimv2-large-1400/best')
REF=Path('runs/val/mmd-r20-claude/predictions/addBest_W4.json.gz')
def save(n,o): R.save(OUT/n,o)
def load():
 d=R.load(); rep=R.read(SRC/'report.json'); assert P.eligibility(rep)['fusion_eligible']; assert R.sha(SRC/'candidates.json.gz')==rep['candidate_sha256']; d['banks']['W']=P.read_candidate_rows(SRC/'candidates.json.gz',d['stems']); return d

def main():
 OUT.mkdir(parents=True,exist_ok=False); start=time.monotonic()
 d=load(); names,weights=R.components(d,dict(Y=3.5,R=2,D=2,F=4)); names+=['W']; weights+=[4]
 assert abs(sum(weights)-15.5)<1e-10
 banks={n:({s:R.nms(d['banks'][n][s],.7) for s in d['stems']} if n in ('F','W') else d['banks'][n]) for n in names}
 base={s:submit(fuse([banks[n][s] for n in names],.75,weights),0) for s in d['stems']}
 saved=R.unpack(R.read(REF)); assert base==saved, 'V10 predicted boxes differ from independently saved R20 reference'
 score=R.metrics(d['truth'],base); assert abs(score['mAP50-95']-.58462119)<1e-8
 R.cache(OUT/'predictions/V10.json.gz',base)
 save('baseline.json',{'metrics':score,'box_parity':True,'reference':str(REF),'reference_sha256':R.sha(REF),'prediction_sha256':R.sha(OUT/'predictions/V10.json.gz'),'names':names,'weights':weights,'candidate_sha256':R.sha(SRC/'candidates.json.gz')})
 print('V10 reproduced',score['mAP50-95'],flush=True)
 # Fixed family-level agreement features for score-only, scene-held-out quality learning.
 scene=R.read(d['index']['h600']['scene_groups']['path'])['scene_groups']; X=[]; y=[]; groups=[]; keys=[]; diag=defaultdict(lambda:np.zeros(4,dtype=int)); th=np.array([.5,.75,.9,.95]); fam={'YOLO':d['yolo'],'RT':['R'],'DEIM':['D'],'RF':['F'],'DEIMv2':['W']}
 for s in d['stems']:
  pred=base[s]; gt=d['truth'][s]; cls,xy,sc=arr(pred); mat=same_class_iou(gt,pred); target=mat.max(axis=1) if mat.shape[1] else np.zeros(len(pred)); gcls,gxy,_=arr(gt)
  feats=[sc,np.log(np.maximum([b.xywh[2]*b.xywh[3] for b in pred],1e-9))]; cov={}
  for label,ns in fam.items():
   rows=sum([banks[n][s] for n in ns],[]); c,b,q=arr(rows); m=iou_matrix(xy,b)*(cls[:,None]==c[None,:]); vals=np.where(m>=.5,q[None,:],0); feats.extend([vals.max(axis=1) if len(rows) else np.zeros(len(pred)),m.max(axis=1) if len(rows) else np.zeros(len(pred))]); gm=iou_matrix(gxy,b)*(gcls[:,None]==c[None,:]); cov[label]=gm.max(axis=1) if len(rows) else np.zeros(len(gt))
  gm=iou_matrix(gxy,xy)*(gcls[:,None]==cls[None,:]); cov['V10']=gm.max(axis=1) if len(pred) else np.zeros(len(gt))
  for label,v in cov.items(): diag[label]+=np.array([(v>=t).sum() for t in th]);
  for label in fam:
   others=np.maximum.reduce([cov[k] for k in fam if k!=label]); diag[label+'_unique']+=np.array([((cov[label]>=t)&(others<t)).sum() for t in th])
  X.extend(np.stack(feats,axis=1)); y.extend(np.maximum(0,np.minimum(10,np.floor((target-.5)/.05+1+1e-8)))/10); groups.extend([scene[s]]*len(pred)); keys.extend((s,i) for i in range(len(pred)))
 X=np.array(X); y=np.array(y); groups=np.array(groups); save('coverage.json',{'thresholds':th,'gt_count':sum(map(len,d['truth'].values())),'counts':dict(diag),'meaning':'independent GT same-class maximum IoU, not one-to-one or AP; candidate family counts differ'})
 print('coverage complete, examples',len(y),flush=True)
 # Nonmatching boxes target 0; targets are localization quality proxy, no label features.
 # Out-of-fold scene grouping; retain original geometry and original membership/top100.
 oof=np.empty(len(y)); foldinfo=[]
 for f,(tr,te) in enumerate(GroupKFold(n_splits=5).split(X,y,groups)):
  model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,learning_rate=.05,l2_regularization=10,random_state=22).fit(X[tr],y[tr]); oof[te]=np.clip(model.predict(X[te]),.000001,1); foldinfo.append({'fold':f,'train_scenes':len(set(groups[tr])),'test_scenes':len(set(groups[te])),'test_rows':len(te)})
 variants={'quality_oof':oof,'quality_blend_oof':np.sqrt(np.clip(oof*X[:,0],1e-12,1))}; results={}
 for name,vals in variants.items():
  rows={s:[] for s in d['stems']}
  for (s,i),v in zip(keys,vals):
   b=base[s][i]; rows[s].append(Box(b.category,b.xywh,float(v)))
  R.cache(OUT/f'predictions/{name}.json.gz',rows); metrics=R.metrics(d['truth'],rows); results[name]={'metrics':metrics,'delta_pp':100*(metrics['mAP50-95']-score['mAP50-95']),'prediction_sha256':R.sha(OUT/f'predictions/{name}.json.gz')}; print(name,results[name]['delta_pp'],flush=True)
 save('results.json',{'plan':{'folds':'GroupKFold 5 by scene','features':'baseline score, area, family maximum confidence and IoU at .5','target':'same class best GT IoU quantized to proportion of .50:.05:.95 thresholds; not one-to-one','regressor':'HistGradientBoostingRegressor max_iter=100, leaves=15, lr=.05, L2=10','blend':'geometric mean predicted quality and baseline score','limitations':'H600 influenced prior model and architecture selection; not independent blind validation. Output boxes fixed to baseline top100; no inference deployment model fitted.'},'folds':foldinfo,'variants':results,'source_sha256':R.sha(__file__),'wall_seconds':time.monotonic()-start,'peak_rss':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
if __name__=='__main__': main()
