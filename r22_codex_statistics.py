"""Paired scene bootstrap of R22 frozen, scene-held-out predictions."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'): os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from collections import defaultdict
from pathlib import Path
import numpy as np
import r14_astra_research as R
from r4b_evaluate import rank_diagnostics,scene_resamples
from r9_validate_cpu import weighted_metrics
from r9_cpu.util import same_class_iou
from e05_competition_eval import CLASSES
OUT=Path('runs/val/mmd-r22-codex')
d=R.load(members=False); scene=R.read(d['index']['h600']['scene_groups']['path'])['scene_groups']; blocks=defaultdict(list)
for i,s in enumerate(d['stems']): blocks[scene[s]].append(i)
groups=sorted(blocks); draws=scene_resamples([blocks[g] for g in groups],len(d['stems']),300); weights=[np.ones(len(d['stems']),int),*draws]
tables={}; results={}; banks={}
for name in ['V10','quality_oof','quality_blend_oof']:
 b=R.unpack(R.read(OUT/f'predictions/{name}.json.gz')); banks[name]=b
 rank,counts,sizes=rank_diagnostics(d['truth'],b,d['dims']); tables[name]=weighted_metrics(rank,counts,weights)
 expected=R.metrics(d['truth'],b); assert max(abs(tables[name][0,i]-expected[k]) for i,k in enumerate(R.KEYS))<1e-12
for name in ['quality_oof','quality_blend_oof']:
 delta=100*(tables[name]-tables['V10']); results[name]={k:{'delta_pp':float(delta[0,i]),'ci95_pp':np.quantile(delta[1:,i],[.025,.975]),'positive_fraction':float((delta[1:,i]>0).mean())} for i,k in enumerate(R.KEYS)}
# Localization quality and score ranking for V10. Independent per-prediction max GT IoU,
# not precision or one-to-one matching; stratify by score rank decile pooled within each class.
quality={}
for c,label in enumerate(CLASSES):
 rows=[]
 for s in d['stems']:
  b=banks['V10'][s]; m=same_class_iou(d['truth'][s],b); best=m.max(axis=1) if m.shape[1] else np.zeros(len(b))
  rows.extend((p.confidence,float(v)) for p,v in zip(b,best) if p.category==c)
 rows.sort(reverse=True); parts=np.array_split(np.array(rows),5) if rows else []
 quality[label]=[{'count':len(a),'mean_score':float(a[:,0].mean()),'mean_max_iou':float(a[:,1].mean()),'fraction_iou75':float((a[:,1]>=.75).mean()),'fraction_iou90':float((a[:,1]>=.9).mean())} for a in parts if len(a)]
R.save(OUT/'statistics.json',{'scene_count':len(groups),'bootstrap_draws':300,'seed':20261124,'pairs':results,'score_quintiles':quality,'interpretation':'fixed OOF predictions; conditional bootstrap does not retrain models or account for earlier H600 model-selection bias; localization quintiles are non-exclusive max-over-GT, not precision'})
print('statistics complete')
