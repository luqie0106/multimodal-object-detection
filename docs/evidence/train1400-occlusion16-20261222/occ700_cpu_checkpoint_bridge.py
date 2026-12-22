"""CPU-only seed read/serialize bridge, *not* a trainer or native queue entry.

Use only with pinned D1 sources through its frozen sources()/checkpoint
helpers. No model creation or train execution in this module. Caller must
verify independent reader PID, fsync, immutable basename, byte digest,
and step/observed update separately as defined in CONTRACT.md.
"""
from types import FunctionType, SimpleNamespace
import random

CPU_TAG = "CPU_FP32_SCRATCH_NEVER_GPU"
KEY = "occ700_cpu_scratch"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def init_gate(torch):
    import os
    require(os.getenv("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized(),
            "CPU-only checkpoint bridge; CUDA must remain uninitialized")

def read_strict(torch, context, anchor_tools, path, digest, step, parent_cuda=None):
    init_gate(torch)
    require(step in (7000, 7001, 7002), "scratch fixed engineering clock")
    z, _ = context["load_verified"](torch, path, digest, step)
    require(len(z["optimizer"]["state"]) == 543, "wrong original AdamW state shape")
    require((z.get(KEY) is None and parent_cuda is None) if step == 7000
            else (z.get(KEY) == CPU_TAG and parent_cuda is not None
                  and torch.equal(z["rng"]["cuda"], parent_cuda)),
            "CPU-only checkpoint lineage or opaque original CUDA bytes mismatch")
    for name, section in (("model", z["model"]), ("ema.module", z["ema"]["module"])):
        anchor_tools.check_anchor_pair(torch, section)
        for k,t in section.items():
            if k != anchor_tools.ANCHOR_KEY:
                anchor_tools.finite_value(torch, t, f"{name}.{k}")
    anchor_tools.finite_value(torch, z["optimizer"], "optimizer")
    init_gate(torch)
    return z

def restore_local_rng(torch, np, z):
    init_gate(torch)
    st=z["rng"]
    random.setstate(st["python"])
    a,b,c,d,e=st["numpy"]
    np.random.set_state((a,np.array(b,dtype=np.uint32),c,d,e))
    torch.set_rng_state(st["cpu"])

def pack_cpu_scratch(torch, np, context, fit, model, opt, ema, step, parent_cuda):
    init_gate(torch)
    require(step in (7001,7002) and parent_cuda.dtype == torch.uint8
            and parent_cuda.device.type == "cpu" and parent_cuda.numel()>0,
            "not a CPU FP32 scratch checkpoint")
    require(all(x.device.type == "cpu" for x in model.parameters()) and
            all(x.device.type == "cpu" for x in ema), "CPU scratch cannot contain CUDA weights")
    original = context["save_checkpoint"]
    namespace = dict(original.__globals__)
    orig = namespace["A"]
    def rng_get_no_cuda(t, n):
        init_gate(t)
        a,b,c,d,e=n.random.get_state()
        return dict(python=random.getstate(), numpy=[a,b.tolist(),int(c),int(d),float(e)],
                    cpu=t.get_rng_state(),cuda=parent_cuda.clone())
    # Rebind only this isolated helper; never mutate the archived D1 writer's globals.
    namespace["A"]=SimpleNamespace(WARMUP=orig.WARMUP,COSINE_TARGET=orig.COSINE_TARGET,
                                   sampler=orig.sampler,rng_get=rng_get_no_cuda)
    save=FunctionType(original.__code__,namespace,original.__name__)
    z=save(torch,np,fit,model,opt,ema,step)
    z[KEY]=CPU_TAG
    init_gate(torch)
    return z

def deny_scratch_in_gpu_source(z):
    # Formal GPU seed/resume wrapper MUST call this explicitly after strict loading.
    require(KEY not in z, "CPU engineering checkpoint forbidden for GPU seed/resume")
