from pathlib import Path
import os,tempfile,random
import torch
from checkpoint import independent,save,announce,sha
from fit import contract,fraction
cfg=contract()
grp=(56,109,131,229,6,5)
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
def model():
    return {"p%03d"%j:torch.arange(1024 if j==0 else 3,dtype=torch.float32) for j in range(775)}
def payload(j,n):
    m=model(); adam={}; groups=[]; i=0
    for count, lr in zip(grp,cfg["base_learning_rates"]):
        ix=list(range(i,i+count));i+=count
        groups.append({"params":ix,"lr":lr*fraction(min(n,1399))})
        for k in ix:adam[k]={"step":torch.as_tensor(float(n)),
                "exp_avg":torch.ones_like(m["p%03d"%k]),"exp_avg_sq":torch.zeros_like(m["p%03d"%k])}
    seed=torch.get_rng_state()
    return dict(last_epoch=n//700-1,model=m,ema=dict(module=m,updates=n),
        optimizer=dict(state=adam,param_groups=groups),rng=dict(python=random.getstate(),
         numpy=dict(bit_generator="MT19937",keys=torch.ones(624,dtype=torch.int64),position=0,has_gauss=0,cached_gaussian=0.),
         torch_cpu=seed,torch_cuda=[torch.zeros(16,dtype=torch.uint8)],train_loader_generator=seed),
        next_update=n,schedule="fixed: index equals next_update",base_learning_rates=cfg["base_learning_rates"],arm=j,
        contract_sha256=sha(Path("train_contract.json")),parent_sha256=cfg["initialization_file_sha256"])
with tempfile.TemporaryDirectory() as t:
    out=Path(t)
    v=payload("CONTEXT",700)
    e1=save(torch,out,"CONTEXT",1,v)
    assert e1["reader_pid"]!=os.getpid() and e1["epoch"]==1 and e1["adam_states"]==536
    announce(out,"CONTEXT",e1,{"fixture":True})
    old_sha=sha(out/"epoch-1.pth")
    assert old_sha==sha(out/"latest.pth")==e1["checkpoint_sha256"]
    v=payload("CONTEXT",1400)
    v["optimizer"]["state"][100]["exp_avg_sq"]=torch.zeros(11)
    try: save(torch,out,"CONTEXT",2,v); assert False
    except RuntimeError: pass
    assert sha(out/"latest.pth")==old_sha and not (out/"epoch-2.pth").exists()
    e2=save(torch,out,"CONTEXT",2,payload("CONTEXT",1400))
    assert e2["reader_pid"]!=e1["reader_pid"] and sha(out/"epoch-1.pth")==old_sha
    announce(out,"CONTEXT",e2)
    assert e2["checkpoint_sha256"]==sha(out/"epoch-2.pth")==sha(out/"latest.pth")
    assert not os.path.samestat((out/"epoch-1.pth").stat(),(out/"latest.pth").stat())
    assert independent(out/"latest.pth","CONTEXT")["updates"]==1400
    try: independent(out/"latest.pth","ORDINARY");assert False
    except RuntimeError: pass
    print("PIN 203a1db1 checkpoint real CPU torch serialization/reader fixture PASS")
    print("actual subprocess reopen, bad Adam preserves old roll, immutable E1, E2 independent reopen, wrong-arm refusal")
    print("No actual 775 model weights, no real CUDA RNG restore, no TX work or expert training")
