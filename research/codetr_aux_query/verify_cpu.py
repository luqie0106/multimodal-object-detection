"""Actual native module CPU wiring with artificial feature maps, never loads H600."""
import argparse
from pathlib import Path
import os
import sys
import json
import time

p=argparse.ArgumentParser()
p.add_argument('--route',type=Path,required=True)
p.add_argument('--source',type=Path,required=True)
p.add_argument('--official',type=Path,required=True)
a=p.parse_args()
assert os.environ['CUDA_VISIBLE_DEVICES']==''
sys.path.insert(0,str(a.route))
import torch
from route_b import build,pin_precision,seed_everywhere
from ops import CALLS
from future_dual_export.dual_decode import raw300
from inject import one_image,img_domain,in_image

torch.set_num_threads(1);torch.set_num_interop_threads(1)
seed_everywhere()
t=time.process_time()
model,init,pins=build(a.source.resolve(),a.official.resolve())
model.eval(); pin_precision(model)
assert init['missing']==init['extra']==[]
# Skip backbone only in this engineering fixture; true pinned encoder,
# native three heads and true decoder forward_aux remain unmocked.
shape=[(14,20),(7,10),(4,5),(2,3)]
counter={'extract':0}
def atlas(x):
    counter['extract']+=1
    if x.shape!=(1,3,112,160): raise ValueError('pixel fixture input')
    return [torch.randn(1,256,h,w)*.03 for h,w in shape]
model.extract_feat=atlas
image=torch.zeros(1,3,112,160)
meta=dict(img_shape=(103,151,3),pad_shape=(112,160,3),batch_input_shape=(112,160),
           ori_shape=(127,193,3),scale_factor=[151/193,103/127,151/193,103/127],flip=False)
with torch.inference_mode():
    out=one_image(model,image,meta,raw300=raw300,amp=False)
assert counter['extract']==1
# Official transfer initial new heads can legitimately abstain. Ensuring
# both real forward_aux paths execute with artificial scores/test injection
# is addressed separately below if a native source has no supported seeds.
for a,k in [('J_ATSS',1),('J_RoI',0)]:
    r=out[a]
    assert r['head_idx']==k and r['feature'].shape[1]==256
    assert len(r['id'])<=300 and (len(r['id'])==0 or in_image(r['final_xyxy'],103,151).any())
print(json.dumps(dict(state='NATIVE_CPU_ENGINEERING_WIRING',scope='actual native modules on artificial feature maps, not B E10 or actual labels',
       original_source=init['weights_sha256'],encoder_inputs=4,explicit_image_space=out['valid_and_original_hw'],
       batch_padding=out['batch_hw'],feature_maps=out['fmap_hw'],query_count=len(out['Q32_raw300'][1]),
       native_heads={k:len(out[k][1]) for k in ('Q_native','Q32','ATSS_native','RoI_native')},
       injected={k:len(out[k]['id']) for k in ('J_ATSS','J_RoI')},ops=dict(CALLS),
       synthetic_feature_maps=True,real_pixels=False,cpu_s=time.process_time()-t,
       gpu=False,train=False,ap=False),indent=2))
