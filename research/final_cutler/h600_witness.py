"""Read already sealed IDs. Across-pool same-GT strict conversion and class attribution."""
from pathlib import Path
import os,sys,json,hashlib
d=Path(__file__).resolve().parent/'h600';o=d/'pool';base=d.parent.parent;src=base/'codex-new-boxes-1222/src'
assert o.joinpath('summary.json').is_file();sys.path.insert(0,str(src))
import box_score as B,e05_competition_eval as E,numpy as np,audit
receipt,natives=B.read(d);P,Q='P2E2','P13E2';_,st,gt,_,_,nv=B.ground(np,E);ll=audit.load_ledger(st,gt);th=np.array(E.IOU_THRESHOLDS);new=np.array([r['s'] in nv for r in ll]);sc=np.array([r['sc'] for r in ll]);cl=np.array([r['c'] for r in ll]);m={};strict={};same={};summary={}
from collections import Counter
def report(x):
 return [{'n':int(u.sum()),'scenes':len(set(sc[u])),'new145':int((u&new).sum()),'classes':dict(Counter(cl[u]))} for u in x.T]
for p in [P,Q]:
 null=np.load(base/'dot-null-slot-20261222/private'/(p+'-null-scores.npz'));assert st==null['stems'].tolist()
 m[p]={'NULL':null['winners']>=0,'A':B.baseline(np,st,p+'-A')['winners']>=0};strict[p]=np.array([r[p]['any'] for r in ll])[:,None]<th
 for k in natives:
  z=np.load(o/(p+'-'+k+'.npz'));assert st==z['stems'].tolist() and z['original_e05_verified'];m[p][k]=z['winners']>=0
for k,b in natives.items():
 cov=np.concatenate([audit.coverage(gt[s],b[s])[:,:,1] for s in st if gt[s]]).astype(bool);out={}
 for ctrl in ['NULL','A']+([j for j in natives if j!=k] if k=='T' else []):
  win=(m[P][k]&~m[P][ctrl])&(m[Q][k]&~m[Q][ctrl]);lost=(~m[P][k]&m[P][ctrl])&(~m[Q][k]&m[Q][ctrl])
  out[k+'-'+ctrl]={'same_GT_gained':report(win),'same_GT_lost':report(lost),'same_GT_strict_native_and_realized':report(win&cov&strict[P]&strict[Q])}
 summary[k]=out
B.S.emit(o/'shared-witness.json',{'n_gt':len(ll),'iou':th.tolist(),'groups':summary})
