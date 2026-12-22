"""Read already-sealed per-image rows and OOF coefficient states, no refit."""
import hashlib,sys
import numpy as np
from scipy.special import expit
from assess import dset,pairs
from run import D,digest,dump
d,_,n=dset();z=np.load(D/'eval/predict.npz');w=np.load(D/'eval/states.npz');assert np.array_equal(z['aid'],d['aid'])
err={}
for k in ('T','S','R','rgb'):
 dif=[]
 for f in range(4):
  ix=np.flatnonzero(d['idx']%4==f);X=pairs(None,d,k,False,ix)
  p=expit((X/w[f'{f}-{k}-scale'])@w[f'{f}-{k}-coef']);dif.append(float(np.max(abs(p-z[k][ix]))))
 assert max(dif)<1e-12;err[k]=max(dif)
rows=sorted((D/'rows').glob('*.npz'));assert len(rows)==96
ix=sorted((D/'native/shards').glob('*.json'))
q=dict(readable_rows=len(rows),held_fit_actual_outputs_verified=err,soft_bg_entries=len(d['aid']),GT=n,source_shard_digest=hashlib.sha256(''.join(digest(f) for f in rows).encode()).hexdigest(),native_sealed_images=len(ix),fit_sha=digest(D/'eval/states.npz'),prediction_sha=digest(D/'eval/predict.npz'),logs_sha={f.name:digest(f) for f in sorted((D/'logs').glob('*.log'))},first_error='run.py/assess.py imported sklearn missing in fusion before processing. Removed unnecessary imports; SciPy LBFGS minimized identical fixed C=1 L2 conditional objective. Original failure logs retained.')
dump(D/'verify.json',q);print('Verified',q)
