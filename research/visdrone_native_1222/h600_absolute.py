"""Pure independent derivative of final official arrays; no problem inputs or prediction rows."""
from h600_native import *
import numpy as np
S=D/'score';r=read(S/'result.json');ver=read(OUT/'scores-readback.json');assert ver['result_sha256']==sha(S/'result.json')
out={}
for p in ('P2E2','P13E2','single'):
 out[p]={}
 for k in ('V','VR','C'):
  f=S/(p+'-'+k+'.npz');assert sha(f)==r['assets'][f.name]
  with np.load(f,allow_pickle=False) as g:
   a=g['per_class'];assert a.shape==(12,10) and abs(a.mean()-r['results'][p]['mAP_pct'][k])<1e-7
   out[p][k]={'class_AP_pct':dict(zip(r['classes'],map(float,a.mean(1)))),'IoU_AP_pct':dict(zip([f'{t:.2f}' for t in r['iou']],map(float,a.mean(0)))),'145_new_pct':float(g['ap'][606,0])}
print(json.dumps({'classes':r['classes'],'iou':r['iou'],'scores':out,'sealed_result':ver['result_sha256']},indent=2,allow_nan=False))
