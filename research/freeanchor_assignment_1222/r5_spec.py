from pathlib import Path as P
import json
R=P.home()/'projects/mmd';d=P.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/freeanchor';job=d/'formal-e3'
def v(s):return ['/bin/bash',str(d/'code/r5_entry.sh'),s]
print(json.dumps(dict(id='dot-freeanchor-bag-coupling-3e-20261222',authorized=True,authorization='Sentinel_7b3601b03814819185836f3b22c7600b: only after coordinator review of independent CPU contract and <=30min estimate',directory=str(job/'r5'),cwd=str(R),gpu=True,after=[],requires_artifacts=[],env=dict(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),stages=[dict(name=s,argv=v(s),resume_argv=v(s)) for s in ('train','export')],terminal_receipt=str(job/'out/export-complete.json'),complete_outcomes=['COMPLETE']),indent=1))
