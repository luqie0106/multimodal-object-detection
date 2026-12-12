"""Write an ordinary spec for the existing training queue, no new worker."""
import sys,json
from pathlib import Path
root=Path.cwd()
run=Path(__file__).resolve().parent
name=sys.argv[1]
stages=[]
for a in sys.argv[2:]:
    for gpu in (True,False):
        if not gpu and a.startswith('prod'):continue
        py=root/('.r45-envs/ltdetr/bin/python' if gpu else 'runs/ops/r45-production-20261207/prodenv/bin/python')
        cmd=[str(py),'-Bu',str(run/('gpu.py' if gpu else 'score.py')),a]
        if not gpu:cmd.append('--single')
        stages.append(dict(name=a+('-export' if gpu else '-score'),argv=cmd,resume_argv=cmd))
if name=='packages':
    cmd=[str(root/'runs/ops/r45-production-20261207/prodenv/bin/python'),'-Bu',str(run/'produce.py')]
    stages.append(dict(name='package',argv=cmd,resume_argv=cmd))
spec=dict(id='ema1212-'+name,directory=str(run/name),cwd=str(root),gpu=True,authorized=True,stages=stages,
          env={'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONPATH':str(root)})
(run/(name+'.json')).write_text(json.dumps(spec,indent=1))
