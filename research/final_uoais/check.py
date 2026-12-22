"""Read-only test of native raw-code support for the published 250..1500 mm clipping, not calibration."""
from pathlib import Path
import os,sys,json,hashlib,time
from collections import Counter
import cv2,numpy as np
cv2.setNumThreads(1)
root=Path.home()/'projects/mmd';base=Path.home()/'.local/share/mmd-q-ssd-20261221';d=base/'dot-uoais-final-1222'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and sys.executable==str(Path.home()/'miniconda3/envs/fusion/bin/python')
roster=json.loads((base/'dot-pose-final-1222/roster-B.json').read_bytes())[:96]
assert len(set(z['scene'] for z in roster))==96
bank=[];k=Counter();st=time.monotonic()
for v in roster:
 raw=cv2.imread(str(root/'datasets/Train2000/depth'/v['file']),cv2.IMREAD_UNCHANGED)
 if raw is None or raw.ndim!=2 or raw.dtype!=np.uint16:k['non_uint16_or_absent']+=1;continue
 p=raw.ravel();ok=p[p>0];k['total_px']+=len(p);k['zero']+=len(p)-len(ok);k['nonzero']+=len(ok)
 if not len(ok): k['allzero']+=1;continue
 inside=np.count_nonzero((ok>250)&(ok<1500));k['in_250_1500_if_mm']+=int(inside);k['above_or_equal_1500']+=int(np.count_nonzero(ok>=1500));k['below_or_equal_250']+=int(np.count_nonzero(ok<=250));bank.append([np.median(ok),inside/len(ok)])
a=np.array(bank);out={'scope':'first one each B96 independent scenes, no labels or old detections; pixel intensities not asserted millimeters','roster_sha':hashlib.sha256(json.dumps([x['file'] for x in roster],separators=(',',':')).encode()).hexdigest(),'n':len(roster),'n_nonzero_uint16':len(bank),'counts':dict(k),'percentile_10_50_90_scene_median_raw_nonzero':np.quantile(a[:,0],[.1,.5,.9]).tolist(),'percentile_10_50_90_fraction_per_scene_in_range_given_nonzero_if_mm':np.quantile(a[:,1],[.1,.5,.9]).tolist(),'scenes_zero_intermediate':int((a[:,1]==0).sum()),'seconds':time.monotonic()-st};p=d/'depth-result.json';assert not p.exists();p.write_text(json.dumps(out,indent=2));print(json.dumps(out))
