"""Real pre-existing eight L E6 CPU captures, production-head decode code; no model forward."""
import sys
from types import SimpleNamespace,MethodType
from gpu import FixedTopK,decode_one,rows
from common import *
import numpy as np
import torch
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
torch.set_num_threads(1)
sys.path[:0]=[str(CODE)]
import fit
cfg=fit.deps().model.test_cfg[0]
from mmcv.ops import batched_nms
head_file=CODE/'mmdetection/projects/CO-DETR/codetr/co_dino_head.py'
names=[n for n,m in sys.modules.items() if getattr(m,'__file__',None)==str(head_file)]
assert len(names)==1,names
H=sys.modules[names[0]]
classes=[x for x in vars(H).values() if isinstance(x,type) and
         getattr(x,'__module__',None)==H.__name__ and 'predict_by_feat' in x.__dict__]
assert len(classes)==1
Cls=classes[0]
q=SimpleNamespace(test_cfg=cfg,num_classes=12,num_query=900,loss_cls=SimpleNamespace(use_sigmoid=True))
for k in ('predict_by_feat','_predict_by_feat_single'):
    setattr(q,k,MethodType(getattr(Cls,k),q))
tap=FixedTopK(q,batched_nms)
folder=ROOT/'runs/research/astra-detector-cpu-20261219a/traceL'
sel=sorted(folder.glob('*.tensor.npz'))
assert len(sel)==8
bad=0
for f in sel:
    with np.load(f,allow_pickle=False) as z:
        h,w=map(int,z['hw']);h0,w0=map(int,z['ori'])
        meta=dict(img_shape=(h,w),ori_shape=(h0,w0),scale_factor=(w/w0,h/h0))
        a=torch.from_numpy(z['logits']).bfloat16()
        box=torch.from_numpy(z['box']).bfloat16()
        delta=torch.from_numpy(z['deltas'][-1,1]).bfloat16()
        r=torch.from_numpy(z['refs'][-2]).float()
        if delta.ndim==2:delta=delta[None]
        if r.ndim==2:r=r[None]
        out,b=decode_one(torch,tap,(a,box,None,None,()),meta,r,delta)
        assert len(set(tap.raw[1].tolist()))==300
        assert all(set(v.tolist())<=set(tap.raw[1].tolist()) for v in tap.retained.values())
        bad+=b
    with np.load(f.with_suffix('').with_suffix('.npz'),allow_pickle=False) as z:
        def outputs(v):
            d=rows(v)
            return np.column_stack([d['labels'],d['boxes'],d['scores']])
        assert np.array_equal(outputs(out['NATIVE']),z['native']),f
        assert np.array_equal(outputs(out['FULL']),z['add']),f
    with np.load(f.with_suffix('').with_suffix('.offset.npz'),allow_pickle=False) as z:
        assert np.array_equal(outputs(out['OFFSET']),z['fp']),f
assert bad==395,bad
print(json.dumps(dict(outcome='REAL_NATIVE_L_E6_CPU_DECODE_REPLAY',past_capture_images=8,all_three_exact=True,
    offset_collapse_rows=bad,gpu=False,model_forward=False,test1000=False)))
