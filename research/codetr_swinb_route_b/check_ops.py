"""Tiny executable CPU contracts for native layout and precision adaptation."""
from types import SimpleNamespace
import sys
import time
from pathlib import Path
import json

import torch
import ops


def main():
    start=time.monotonic()
    torch.set_num_threads(1)
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    ops.install()
    from projects.models.transformer import CoDeformableDetrTransformer
    # Only test both pinned construction sites against a CPU-certified layout
    # stand-in. Does not stand in for CUDA arithmetic/parity.
    seen=[]
    def layout(shape, dev):
        seen.append((tuple(shape), str(dev)))
        v=torch.tensor(shape,dtype=torch.long,device=dev)
        return v, torch.cat((v.new_zeros(1),v.prod(1).cumsum(0)[:-1]))
    try:
        ops._GPU=SimpleNamespace(layout=layout,apply=None)
        draft=object.__new__(CoDeformableDetrTransformer)
        ops.bind_gpu_layout(draft)
        assert all("_route_b_layout" in getattr(draft,n).__code__.co_names for n in ("forward","forward_aux"))
    finally:
        ops._GPU=None
    torch.manual_seed(9)
    spatial,start_index=layout(((4,5),(2,3),(1,2),(1,1)), "cpu")
    val=torch.randn(1,29,8,32)
    pts=torch.rand(1,5,8,4,4,2)*1.2-.1
    w=torch.rand(1,5,8,4,4).softmax(-1)
    a=[q.clone().requires_grad_() for q in (val,pts,w)]
    b=[q.clone().requires_grad_() for q in (val,pts,w)]
    out=ops.MSDA.apply(a[0],spatial,start_index,a[1],a[2],64)
    true=ops._REFERENCE(b[0],spatial,b[1],b[2])
    g=torch.randn_like(true)
    ag=torch.autograd.grad(out,a,g)
    bg=torch.autograd.grad(true,b,g)
    assert out.equal(true) and all(x.equal(y) and bool(x.isfinite().all()) and bool(x.abs().max()>0) for x,y in zip(ag,bg))
    bf=ops.msda_reference(a[0].bfloat16(),spatial,a[1],a[2])
    f=ops._REFERENCE(a[0].bfloat16().float(),spatial,a[1],a[2]).bfloat16()
    assert bf.dtype==torch.bfloat16 and bf.equal(f)
    try:
        ops.MSDA.apply(*[a[0],spatial,start_index+1,a[1],a[2],64])
    except ValueError:
        drift_rejected=True
    else:
        raise AssertionError("Accepted incorrect level identity")
    print(json.dumps(dict(cpu_reference_forward_exact=True,cpu_reference_all_three_gradients_exact=True,
        bf16_fp32_island_castback_exact=True,bad_level_metadata_rejected=drift_rejected,
        pinned_layout_sites_compiled=2,fused_cuda_executed=False, wall_s=time.monotonic()-start),indent=2))

if __name__=="__main__": main()
