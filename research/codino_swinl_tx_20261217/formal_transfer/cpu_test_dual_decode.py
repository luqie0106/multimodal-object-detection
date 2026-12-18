"""Exercise original CoDINOHead native postprocess in CPU-only tiny fixtures."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import fit
import torch
import export_milestone_dual as x


def main():
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    torch.set_num_threads(1)
    native_config=fit.deps().model
    ns=native_config.test_cfg[0]
    from mmdet.registry import MODELS
    Head=MODELS.get('CoDINOHead')
    assert Head is not None

    class TinyFwd:
        num_query=900
        num_classes=12
        test_cfg=ns
        loss_cls=SimpleNamespace(use_sigmoid=True)
        _predict_by_feat_single=Head._predict_by_feat_single
        predict=Head.predict
        predict_by_feat=Head.predict_by_feat

        def __init__(self,dtype,seed):
            g=torch.Generator().manual_seed(seed)
            s=torch.randn((1,1,900,12),generator=g)*2
            s[...,0:40,:]=(s[...,0:40,:]+4).round()
            b=torch.rand((1,1,900,4),generator=g)
            b[...,0:40,:2] = .45 + b[...,0:40,:2]*.02
            b[...,0:40,2:] = .26 + b[...,0:40,2:]*.02
            b[...,2:]=b[...,2:].clamp(min=.025)
            self.out=(s.to(dtype),b.to(dtype),None,None,None)
            self.calls=0
        def forward(self,*args):
            self.calls+=1
            return self.out

    rows=[]
    for no,(dtype,w,h,W,H) in enumerate(((torch.float32,1365,768,1920,1080),
                                         (torch.bfloat16,1365,768,640,360))):
        head=TinyFwd(dtype,17+no)
        meth=head._predict_by_feat_single.__func__
        sample=SimpleNamespace(metainfo=dict(img_shape=(h,w),ori_shape=(H,W),scale_factor=(w/W,h/H)))
        old,=head.predict([], [sample])
        e=x.Evidence()
        count=head.calls
        with x.observe_native_postprocess(head,e):
            new,=head.predict([], [sample])
        assert head.calls==count+1 and head._predict_by_feat_single.__func__ is meth
        assert torch.equal(old.bboxes,new.bboxes)
        assert torch.equal(old.labels,new.labels) and torch.equal(old.scores,new.scores)
        native,raw=e.records(new,dict(id=no,file_name=f'toy{no}.png',width=W,height=H))
        assert len(native['raw_ranks'])==min(len(old),100) and len(raw['boxes'])==300
        assert native['flat_ids']==[raw['flat_ids'][i] for i in native['raw_ranks']]
        assert len(set(raw['flat_ids']))==300
        if len(native['raw_ranks']):
            assert any(native['raw_ranks'][i]!=i for i in range(len(native['raw_ranks'])))
        rows.append(dict(dtype=str(dtype),score_ties=int((e.raw[1][1:]==e.raw[1][:-1]).sum()),
                         native=len(native['labels']),raw=len(raw['labels']),
                         xyz_logits_one_forward=head.calls-count,
                         native_reference_exact=True,query_class_inverse_exact=True,
                         input_wh=[w,h],original_wh=[W,H]))
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(outcome='PASS_ACTUAL_NATIVE_HEAD_CPU_FIXTURES',rows=rows,
                     native_head_sha256=x.BODY_SHA,cuda_initialized=False,
                     h600_read=False,test1000_read=False),indent=2))


if __name__=='__main__':
    main()
