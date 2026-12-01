"""Describe saved decisions; no retraining, alternative policy or extra score search."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import numpy as np
from r24_data import read,unpack,sha
from r27_astra_research import jsave,utility

root=Path('runs/research/mmd-r27-astra'); d=dict(np.load(root/'prepared.npz')); meta=read(root/'metadata.json')
base=unpack(read(root/'predictions/Identity.json.gz')); stems=meta['stems']
a=np.asarray([b.xyxy for s in stems for b in base[s]]); wh=np.tile(np.maximum(a[:,2:]-a[:,:2],1e-6),(1,2))
summary={}; matched=d['aq']>=.5
def desc(v):
    return dict(n=len(v),mean=float(np.mean(v)) if len(v) else 0.,quantiles=np.quantile(v,[0,.25,.5,.75,.95,1]) if len(v) else [])
valid=d['valid']; y=d['target']
summary['action_supervision']={name:dict(actions=int(v.sum()),positive=int(((y>0)&v).sum()),negative=int(((y<0)&v).sum()),zero=int(((y==0)&v).sum())) for name,v in [('all',valid),('matched',valid&matched[:,None])]}
for mode in ['G','N','S']:
    dec=dict(np.load(root/f'decisions-{mode}.npz')); choice=dec['chosen']; use=dec['use']
    xy=a.copy(); xy[use]=d['options'][np.flatnonzero(use),choice[use]]
    displacement=np.max(abs((xy-a)/wh),axis=1)
    reward=(utility(d['oq'][np.arange(len(a)),choice])-utility(d['aq']))*use
    gain=dec['predgain'].max(1)
    summary['A-'+mode]=dict(replacements=int(use.sum()),matched_replacements=int((use&matched).sum()),
        displacement_all_selected=desc(displacement[use]),displacement_matched_selected=desc(displacement[use&matched]),
        geometrically_nontrivial_1e6=int((displacement>1e-6).sum()),geometrically_nontrivial_1e3=int((displacement>1e-3).sum()),
        realized_threshold_utility_positive=int((reward>0).sum()),realized_threshold_utility_negative=int((reward<0).sum()),realized_threshold_utility_net=float(reward.sum()),
        predicted_gain_selected=desc(gain[use]))
    pred=unpack(read(root/f'predictions/B-{mode}.json.gz'))
    score=np.asarray([b.confidence for s in stems for b in pred[s]])
    summary['B-'+mode]=dict(fold_score_ratios=[desc((score/d['G'][:,0])[np.repeat(d['imfold']==f,100)&matched]) for f in range(5)])
summary['source_sha256']=sha('r27_astra_decision_audit.py'); summary['exit_code']=0
jsave(root/'decision_audit.json',summary)
print('Saved decision descriptions complete')
