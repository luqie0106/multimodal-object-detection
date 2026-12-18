"""One CPU parameter-tree proof and two small native Swin stage backward proofs."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import resource
import sys
import time

import torch
from route_b import build,seed_everywhere
from transfer_profiles import PROFILES, plan,set_profile,optimizer


def signature(cls):
    return {n:(p._version,hashlib.sha256(p.detach().numpy()).hexdigest())
            for n,p in cls.named_parameters() if not p.requires_grad}


def main():
    a=argparse.ArgumentParser()
    a.add_argument('source',type=Path);a.add_argument('weight',type=Path);a.add_argument('receipt',type=Path)
    v=a.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    torch.set_num_threads(1);torch.set_num_interop_threads(1);seed_everywhere()
    t,c=time.monotonic(),time.process_time()
    m,identity,_=build(v.source.resolve(),v.weight.resolve())
    # Exactly one real native assembled graph for all static memory counts;
    # the old frozen/last-stage real CPU checks are reused, not repeated.
    tstats={k:plan(m,k)[1] for k in PROFILES}
    eligible={}
    # These tiny CPU backward tests exercise additional Swin parameter paths
    # only. No detector fitting, images, CUDA, AP, or long training here.
    for k in ('last_two','full'):
        x,_,_=build(v.source.resolve(),v.weight.resolve())
        counts=set_profile(x,k)
        opt,p=optimizer(x,k,fused=False)
        raw=torch.randn(1,3,48,56)
        expected=tuple(x.backbone.layers[kk].training for kk in range(4))
        assert expected==tuple(kk in PROFILES[k] for kk in range(4))
        old=signature(x.backbone)
        y=x.backbone(raw)
        sum(v.float().square().mean() for v in y).backward()
        assert all(v==2 for v in counts.values()) and len(counts)==sum(len(x.backbone.layers[i].blocks) for i in PROFILES[k])
        watched={}
        for i in PROFILES[k]:
            g=torch.stack([q.grad.float().norm() for q in x.backbone.layers[i].parameters() if q.grad is not None])
            assert g.numel() and g.isfinite().all() and g.norm()>0
            watched[f'L{i}']=float(g.norm())
        assert all(v.grad is None for v in x.backbone.parameters() if not v.requires_grad)
        assert signature(x.backbone)==old
        assert len(opt.state)==0, "Admission proof must not update or fit"
        eligible[k]=dict(active_blocks=len(counts),actual_checkpoint_replay_calls=dict(counts),
                         actual_stage_gradient_norms=watched,
                         frozen_bytes_and_versions_unchanged=True,optimizer_updates=0)
        del x,opt,y,raw
    with v.receipt.open('x') as f:json.dump(dict(outcome="CPU_PROFILE_WIRING_ONLY",model_identity=identity,
         exact_profiles=tstats,synthetic_additional_native_backbone_proofs=eligible,
         old_last_stage_true_model_cpu_reused=True,wall_seconds=time.monotonic()-t,
         cpu_seconds=time.process_time()-c,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024),
         gpu=False,h600=False,test1000=False,ap=False),f,indent=2,allow_nan=False);f.write('\n')

if __name__=='__main__': main()
