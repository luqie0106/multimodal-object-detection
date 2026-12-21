"""Produce exact R5 JSON. Does not enqueue or alter queue. W admission is a prerequisite for official add."""
import json,sys
from formal import AUTH,BASE,ID,PY,R,SRC,UPC,pins,need
W_T='dot62-h2-w-spatial-20261221a-w-t'
W_S='dot62-h2-w-spatial-20261221a-w-s'
cmd=[str(PY),'-Bu',str(SRC/'formal.py')]
def st(n,c):
    return {'name':n,'argv':cmd+c,'resume_argv':cmd+c}
out=dict(id=ID,authorization=AUTH,authorized=True,cwd=str(R),
    directory=str(BASE/'formal/fifo'),gpu=True,after=[W_T,W_S],requires_artifacts=[],
    env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             PYTHONHOME='',PYTHONPATH='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1'),
    stages=[st('depth_cst_first32',['train','0','32','cuda']),
            st('depth_cst_resume700',['train','32','700','cuda']),
            st('depth_cst_h600_label_blind',['export','cuda'])],
    complete_outcomes=['DEPTH_CST_H600_COMPLETE'],terminal_receipt=str(BASE/'formal/export/complete.json'),
    frozen_protocol=UPC,source_hashes=pins(),dose_contract=dict(each_successful_updates=700,frozen_F='reused',shared_backbone_per_update=1,
      batch=2,seed=46,optimizer='AdamW',lr=.0002,wd=.01,additional_forward_or_training_F=False))
root=R/'runs/ops/training-queue/deploy-queue-restart-20261220a-r5';sys.path.insert(0,str(root));import queue as Q
Q.validate(out)
print(json.dumps(out,indent=2,allow_nan=False))
