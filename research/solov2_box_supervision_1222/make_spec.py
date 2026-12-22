import json
from pathlib import Path as P
h=P.home(); r=h/'projects/mmd';d=h/'.local/share/mmd-q-ssd-20261221/truncation-1222/solo';src=d/'v4'; job=d/'formal-v4'
def args(x):return ['/bin/bash',str(src/'r5-entry.sh'),x]
s=dict(id='dot-solo-boxinst-native-3x700-20261222',authorized=True,authorization='Sentinel_7b3601b03814819185836f3b22c7600b; Dot coordinator approved real-CPU-validated <=30min screen',directory=str(job/'r5'),cwd=str(r),gpu=True,after=[],requires_artifacts=[],env=dict(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stages=[dict(name=k,argv=args(k),resume_argv=args(k)) for k in ('train','export')],terminal_receipt=str(job/'r5-complete.json'),complete_outcomes=['SOLO_E1_TRIPLET_BLIND_EXPORT_COMPLETE'])
print(json.dumps(s,indent=1))
