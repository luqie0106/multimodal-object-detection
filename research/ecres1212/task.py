import json
from pathlib import Path
root=Path.cwd()
base=Path(__file__).resolve().parent
stages=[]
for arm in ['ec1152','ec1280','ecRect']:
    for script,env in [('probe','.r45-envs/ltdetr'),('evaluate','runs/ops/r45-production-20261207/prodenv')]:
        cmd=[str(root/env/'bin/python'),'-Bu',str(base/(script+'.py')),arm]
        if script=='probe':cmd=['/usr/bin/timeout','--kill-after=10','560',*cmd]
        stages.append(dict(name=arm+'-'+script,argv=cmd,resume_argv=cmd))
spec=dict(id='ecdet-hires-1212',directory=str(base/'queue'),cwd=str(root),gpu=True,authorized=True,stages=stages,
    env={'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONPATH':str(root)})
(base/'task.json').write_text(json.dumps(spec,indent=1))
