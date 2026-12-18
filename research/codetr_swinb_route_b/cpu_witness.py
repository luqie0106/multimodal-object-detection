"""Two profiles are separate CPU engineering witnesses, not result arms."""
import argparse
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import json

import cv2
import torch
from route_b import (CLASSES, UPSTREAM, build, extract_levels, freeze_profile,
                     pin_precision, seed_everywhere, snapshot, update, witness)
from ops import CALLS


def main():
    p=argparse.ArgumentParser()
    for k in ("source","weight","witness","receipt"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--profile",choices=["frozen","last-stage"],required=True)
    p.add_argument("--load-only",action="store_true")
    p.add_argument("--native-feature-witness",action="store_true")
    a=p.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "") != "1"
    if a.receipt.exists():
        raise FileExistsError("immutable CPU witness path")
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    seed_everywhere()
    t,c=time.monotonic(),time.process_time()
    m,init,fingerprints=build(a.source.resolve(),a.weight.resolve())
    print("strict checkpoint",init,flush=True)
    path_dtype,calls=pin_precision(m)
    replay=freeze_profile(m,a.profile)
    frozen=snapshot(m,True)
    out=dict(scope="CPU engineering only",profile=a.profile,source=UPSTREAM,source_file_sha=fingerprints,
             initialization=init,config=dict(classes=CLASSES,queries=300,levels=4,first_stride=8,
             backbone_depths=[2,2,18,2],train_heads=["query","RPN","RoI","ATSS","positive_query_aux"]),
             runner=dict(dtype="BF16 CPU autocast and FP32 weight/loss/ops islands",gpu=False,
             torch=torch.__version__,python=sys.version.split()[0],threads=1),
             trainable=sum(x.numel() for x in m.parameters() if x.requires_grad),
             backbone_trainable=sum(x.numel() for x in m.backbone.parameters() if x.requires_grad),
             fp32_paths=path_dtype)
    if not a.load_only:
        if a.native_feature_witness:
            dat=witness(a.witness,1024)
            out["native_1024_input"]=list(dat[0].shape)
            out["native_1024_levels"]=extract_levels(m,dat)
            print("native four levels",out["native_1024_levels"],flush=True)
        d=witness(a.witness,192)
        assert d[0].device.type=="cpu"
        optim=torch.optim.AdamW([v for v in m.parameters() if v.requires_grad],lr=1e-5,weight_decay=.05)
        out["reduced_training_input"]=list(d[0].shape)
        out["ground_truth_rows"]=len(d[3][0]); out["step"]=update(m,d,a.profile,optim)
        assert out["step"]["loss_keys"] and calls and CALLS["msda_cpu_reference"] and CALLS["roi_align"] and CALLS["nms"]
        if a.profile=="last-stage":
            assert len(replay)==2 and all(k==2 for k in replay.values()), replay
        print("real update and replay",out["step"]["gradients"],replay,flush=True)
    assert frozen==snapshot(m,True),"frozen parameter/buffer identity changed"
    out.update(hungarian_calls=calls,ops=dict(CALLS),checkpoint_executions=replay,
               frozen_parameter_and_buffer_bytes_unchanged=True,
               actual_wall_s=time.monotonic()-t,actual_cpu_s=time.process_time()-c,
               peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024),
               h600_read=False,test1000_read=False,ap=False,full_training=False)
    with a.receipt.open("x") as f: json.dump(out,f,indent=2,allow_nan=False);f.write("\n")

if __name__=="__main__": main()
