"""Independent official H600 recount of every arm, including pair-specific target gains/losses."""
import gzip,json,sys,os
from pathlib import Path
import numpy as np
from collections import defaultdict,Counter
R=Path.home()/'projects/mmd';sys.path.insert(0,str(R));import e05_competition_eval as E
D=Path.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/freeanchor'
ledger=json.loads((R/'runs/research/dot62-blank-search-20261221/mature-ledger.json').read_bytes());gt=defaultdict(list)
for a in ledger:gt[a['s']].append(E.Box(E.CLASSES.index(a['c']),tuple(a['bbox'])))
result={}
for pool in ('P2E2','P13E2'):
 bank={};result[pool]={}
 for arm in ('F12','O','S','T'):
  d=D/('mature-'+arm)
  cand={s:[E.Box(int(v[0]),tuple(v[1:5]),v[5]) for v in rr] for s,rr in json.loads(gzip.decompress((d/(pool+'-noGT.json.gz')).read_bytes())).items()}; sc=E.score_competition(gt,cand)
  with np.load(d/(pool+'-scores.npz'),allow_pickle=False) as z:bank[arm]=(z['ap'],z['winners'],z['per_class']);assert abs(bank[arm][0][0,0]-100*sc['mAP50-95'])<1e-8
 for a,b in [('O','F12'),('T','F12'),('S','F12'),('T','O'),('T','S'),('S','O')]:
  ap,w,cl=bank[a];ap0,w0,cl0=bank[b];g=(w>=0)&(w0<0);l=(w<0)&(w0>=0);result[pool][a+'-'+b]=dict(overall_pp=float(ap[0,0]-ap0[0,0]),new145_pp=float(ap[606,0]-ap0[606,0]),class_pp=dict(zip(E.CLASSES,(cl-cl0).mean(1).tolist())),tp_plus_all10=g.sum(0).tolist(),tp_minus_all10=l.sum(0).tolist(),additional_classes=[[dict(Counter(a['c'] for a,x in zip(ledger,g[:,i]) if x)),dict(Counter(a['c'] for a,x in zip(ledger,l[:,i]) if x))] for i in range(10)])
with (D/'paired-official.json').open('x') as f:json.dump(result,f,indent=1)
