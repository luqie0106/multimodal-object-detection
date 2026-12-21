"""Print non-admissible R5 JSON for one future approved D arm; does not write queue."""
import hashlib,json,sys
from pathlib import Path
root=Path('/home/luqie/projects/mmd')
run=Path('/home/luqie/.local/share/mmd-q-ssd-20261221/D-spatial-20261221')
a=sys.argv[1]
assert a in ('D-T','D-S')
argv=['/home/luqie/miniconda3/envs/fusion/bin/python','-Bu',str(run/'source/entry.py')]
def stage(n,*xs):
   t=argv+list(xs)
   return dict(name=n,argv=t,resume_argv=t)
spec=dict(authorization='GPU_NOT_AUTHORIZED',authorized=False,cwd=str(root),id='dot62-h2-d-spatial-20261221a-'+a.lower(),
    directory=str(run/'formal'/a/'fifo'),gpu=True,env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONHOME='',PYTHONPATH=''),
    stages=[stage('first32_verified','stage',a,'7000','7032','cuda'),
    stage('e11_from32','stage',a,'7032','7700','cuda'),stage('e12_verified_resume','stage',a,'7700','8400','cuda'),
    stage('h600_id_hflip','export',a,'cuda')],after=[],requires_artifacts=[],
    complete_outcomes=['D_SPATIAL_NATIVE_H600_COMPLETE'],terminal_receipt=str(run/'formal'/a/'complete.json'))
here=Path(__file__).resolve().parent
spec['D_frozen_contract']='adb5ecc70e1f27de70f0e39a0dff29bdf3efab6a'
spec['D_source_sha256']={n:hashlib.sha256((here/n).read_bytes()).hexdigest() for n in ('entry.py','detail.py','train_step.py','spatial.py','score.py')}
print(json.dumps(spec,indent=1))
