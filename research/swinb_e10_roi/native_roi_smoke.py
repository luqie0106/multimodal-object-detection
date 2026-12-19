"""Actual upstream RoI config+operator CPU fixture, no model weights, labels or images."""
import argparse
import json
import os
from pathlib import Path
import sys,time
import numpy as np
import torch
from torch import nn
from bridge import Packet,freeze_sources,original_roi_readout
from heads import clone_original,Pair,decoded
from visual import read_both_pools

def main():
    a=argparse.ArgumentParser();a.add_argument('native_code',type=Path);a.add_argument('upstream',type=Path)
    z=a.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU fixture only')
    t=time.monotonic()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(46)
    sys.path[:0]=[str(z.native_code),str(z.upstream)]
    import route_b
    route_b.verify_source(z.upstream)
    route_b.ops.install(None)
    from mmcv import Config
    import projects.models
    from mmdet.models import build_head
    c=Config.fromfile(str(z.upstream/route_b.CONFIG)).model
    n=c.roi_head[0]
    n.bbox_head.num_classes=12
    n.update(train_cfg=c.train_cfg[1].rcnn,test_cfg=c.test_cfg[1].rcnn)
    m=nn.Module()
    m.roi_head=nn.ModuleList([build_head(n)])
    m.roi_head[0].init_weights()
    clone=clone_original(m.roi_head[0])
    m.eval()
    for p in m.parameters():p.requires_grad_(False)
    meta=dict(img_shape=(96,128,3),ori_shape=(48,64,3),
     pad_shape=(96,128,3),batch_input_shape=(96,128),scale_factor=np.asarray([2.,2.,2.,2.],dtype=np.float32),
     flip=False,flip_direction=None)
    x=tuple(torch.randn(1,256,max(1,96//r),max(1,128//r)) for r in (8,16,32,64,128))
    r=torch.tensor([[16.,16.,55.,55.,.8],[70,12,96,39,.5],[61,62,88,92.,.4],[4,3,10,12,.3]])
    q=torch.tensor([[17.,17.,55.,54.,.77],[65,1,97,42,.7]])
    a=torch.tensor([[21.,16.,63.,61.,.9],[22,65,64,93,.65]])
    packet=Packet(x,meta,(),(),r,freeze_sources(r,q,a,meta),())
    gt=torch.tensor([[16.,16.,55.,55.],[70,12,96,39.]])
    label=torch.tensor([1,3])
    pair=Pair(m,clone)
    j=pair.update(0,[(packet,gt,label),(packet,gt,label)])
    with torch.no_grad():
        roi=m.roi_head[0]
        o=original_roi_readout(roi,packet)
        d={k:{a:tuple(v.shape) for a,v in decoded(roi,head,packet,packet.menus[i]).items()}
           for i,(k,head) in enumerate(pair.heads.items())}
        y,g=read_both_pools(roi,packet,{'P2E2':[[1,.3,.35,.2,.30,.7]],
                                       'P13E2':[[1,.3,.35,.2,.30,.5],[2,.55,.7,.15,.15,.6]]})
    print(json.dumps(dict(outcome='ACTUAL_PINNED_UPSTREAM_NATIVE_ROI_CPU_FIXTURE_NO_E10',
        ops=dict(route_b.ops.CALLS),class_train_updates_per_arm=1,native_shapes=[list(a.shape) for a in o],
        cloned_routes=d,visual_rows=len(y['U']),cross_pool_geometry_ids=g,positive_negative=j,
        real_e10_checkpoint_loaded=False,actual_gpu=False,dataset_rows=0,
        wall=time.monotonic()-t),indent=2))
if __name__=='__main__':main()
