"""Regression at actual RPN postprocess call, MMCV default split path; CPU only."""
import os,sys,time,json,types
import torch
from fit import deps
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
torch.set_num_threads(1)
cfg=deps()
from mmengine.structures import InstanceData
from mmengine.config import ConfigDict
from mmdet.models.dense_heads.rpn_head import RPNHead
from mmcv.ops import batched_nms
from pathlib import Path
assert Path(sys.modules[RPNHead.__module__].__file__).resolve().is_relative_to(Path(__file__).parent/'mmdetection')
records=[]
for size in (96,10500):
    idx=torch.arange(size); xs=(idx%31).float()
    b=torch.stack((xs,torch.zeros(size),xs+6,torch.full((size,),5.)),1)
    # BF16 rounds exactly how mixed-precision RPN might round. Compare the
    # same already-rounded values, not float logits with extra bits.
    sc=((idx*701 % max(10007,size+10)).float()/max(10007,size+10)).bfloat16()
    level=(idx%5).long()
    nms=ConfigDict(type='nms',iou_threshold=.7)
    try:
        batched_nms(b,sc,level,nms)
    except RuntimeError as e:
        old_error=str(e)
    else:
        old_error=None
    assert (old_error is not None and 'dtypes match' in old_error) if size>=10000 else old_error is None
    q=ConfigDict(nms=nms,min_bbox_size=-1,max_per_img=1000)
    inp=InstanceData(bboxes=b,scores=sc,level_ids=level,ordinal=idx)
    with torch.autocast('cpu',dtype=torch.bfloat16):
        actual=RPNHead._bbox_post_process(None,inp,q)
    reference,keep=batched_nms(b.float(),sc.float(),level,nms)
    keep=keep[:q.max_per_img]
    assert torch.equal(actual.ordinal,keep)
    assert torch.equal(actual.scores,reference[:q.max_per_img,-1])
    assert torch.equal(actual.bboxes,b[keep])
    assert actual.scores.dtype==torch.float32 and not hasattr(actual,'level_ids')
    records.append(dict(input=size,kept=len(keep),old_error=old_error,keeps_scores_boxes_exact=True))
assert not torch.cuda.is_initialized()
print(json.dumps(dict(cpu_only=True,records=records)))

