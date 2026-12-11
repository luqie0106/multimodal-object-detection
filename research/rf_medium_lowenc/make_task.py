"""Emit the single authorized RF task for the existing queue (does not enqueue)."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--deployment',type=Path,required=True)
p.add_argument('--commit',required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
root=Path('/home/luqie/projects/mmd')
run=root/'runs/research/rf_medium_lowenc_20261211'
source=a.deployment/'research/rf_medium_lowenc'
python=root/'.r45-envs/rfdetr-lowenc/bin/python'
cpu=root/'runs/ops/r45-production-20261207/prodenv/bin/python'
stages=[]
for name in ('admission','train','export100','export50','pool','record'):
    if name=='pool':
        argv=[str(cpu),'-B',str(source/'pool.py'),'--root',str(root),'--run',str(run)]
    else:
        argv=[str(python),'-B',str(source/'stage.py'),name,'--run',str(run)]
    stages.append(dict(name=name,argv=argv,resume_argv=argv+(['--resume'] if name=='train' else [])))
task=dict(id='rf-medium-lowenc-final100-20261211a',authorized=True,
          authorization='User 2026-12-11: after full ECDet-X Long150 closeout, minimal GPU admission then fresh RF Medium Final100; no further approval required.',
          directory=str(run/'queue'),cwd=str(root),gpu=True,
          checkpoint=str(run/'formal100/last.ckpt'),source_commit=a.commit,deployment=str(a.deployment),
          env=dict(MMD_PROJECT_ROOT=str(root),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
                   PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false'),stages=stages)
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(task,indent=2)+'\n')
