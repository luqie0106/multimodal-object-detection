"""Strict, per-target overlap across two H600 mature pools on already sealed predictions only."""
import sys,json,hashlib
from pathlib import Path
base=Path.home()/'.local/share/mmd-q-ssd-20261221';d=base/'dot-exemplar-final-1222/h600';pool=d/'pool';src=base/'codex-new-boxes-1222/src';sys.path.insert(0,str(src))
import box_score as B, numpy as np,e05_competition_eval as E, audit
receipt,banks=B.read(d);A,ss,gt,w,n,nov=B.ground(np,E);ll=audit.load_ledger(ss,gt);th=np.array(E.IOU_THRESHOLDS)
m={};ns={};cs={};strict={};scores={}
for p in B.S.P:
 t=np.load(pool/(p+'-T.npz'));s=np.load(pool/(p+'-S.npz'));f=np.load(pool/(p+'-F.npz'));assert ss==t['stems'].tolist()==s['stems'].tolist()==f['stems'].tolist()
 nn=np.load(base/'dot-null-slot-20261222/private'/(p+'-null-scores.npz'));a=B.baseline(np,ss,p+'-A');oldgeom=np.array([r[p]['any'] for r in ll])[:,None]
 tw=t['winners']>=0;m[p]={k:(tw&~(x['winners']>=0),(x['winners']>=0)&~tw) for k,x in [('NULL',nn),('S',s),('F',f),('A',a)]}
 ns[p]=np.concatenate([audit.coverage(gt[k],banks['T'][k])[:,:,1] for k in ss if gt[k]]).astype(bool);strict[p]=oldgeom<th
def diag(z):
 from collections import Counter
 return [{'tp':int(z[:,i].sum()),'scene_count':len({r['sc'] for j,r in enumerate(ll) if z[j,i]}),'new_image_TP':sum(int(z[j,i]) for j,r in enumerate(ll) if r['s'] in nov),'classes':dict(Counter(r['c'] for j,r in enumerate(ll) if z[j,i]))} for i in range(10)]
p,q='P2E2','P13E2'
for k in m[p]:
 scores['same_GT_gained_T_vs_'+k]=diag(m[p][k][0]&m[q][k][0]);scores['same_GT_lost_T_vs_'+k]=diag(m[p][k][1]&m[q][k][1])
scores['true_new_strict_native_and_realized_in_both_vs_NULL']=diag(m[p]['NULL'][0]&m[q]['NULL'][0]&ns[p]&strict[p]&strict[q])
B.S.emit(pool/'shared-witness.json',{'iou':th.tolist(),'matched_targets':len(ll),'summary':scores})
