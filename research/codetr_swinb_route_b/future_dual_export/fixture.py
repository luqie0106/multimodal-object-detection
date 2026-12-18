"""Extract real pinned official pure decode function and test CPU-only. No model/data."""
import ast,hashlib,json,random,sys,tempfile,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from dual_decode import from_existing_outputs
import resume_state as R

torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.manual_seed(17)
u=Path(sys.argv[1])
def function(path,name,env):
    raw=(u/path).read_bytes()
    node=next(n for n in ast.walk(ast.parse(raw)) if isinstance(n,ast.FunctionDef) and n.name==name)
    if node.decorator_list:assert name=='get_bboxes';node.decorator_list=[]
    exec(compile(ast.Module(body=[node],type_ignores=[]),path,'exec'),env)
    return env[name],hashlib.sha256(raw).hexdigest()

f,bbox_sha=function('mmdet/core/bbox/transforms.py','bbox_cxcywh_to_xyxy',{'torch':torch})
env={'torch':torch,'bbox_cxcywh_to_xyxy':f}
single,head_sha=function('projects/models/co_deformable_detr_head.py','_get_bboxes_single',env)
public,_=function('projects/models/co_deformable_detr_head.py','get_bboxes',env)
class Stub:
    num_classes=12
    num_query=300
    loss_cls=SimpleNamespace(use_sigmoid=True)
    test_cfg=dict(max_per_img=100)
    _get_bboxes_single=single
    get_bboxes=public

H=[dict(img_shape=(768,1365,3),scale_factor=np.ones(4))]
# Wide separation + repeat queries across categories under flatten topk.
logs=torch.linspace(-6,6,3600).reshape(300,12)
boxes=torch.rand(300,4)*.12+torch.tensor([.35,.4,.08,.10])
def inputs(x,y):return (x[None,None],y[None,None],None,None,None)
def once(x,y):
    z=inputs(x,y)
    expected=Stub().get_bboxes(*z,H,rescale=False,with_nms=False)[0]
    out=from_existing_outputs(Stub(),z,H)
    n=out['native100'];raw,q,c=out['raw300_fp32']
    assert torch.equal(n[0],expected[0]) and torch.equal(n[1],expected[1])
    assert len(raw)==300 and raw.dtype==torch.float32 and (q*12+c).unique().numel()==300 and q.unique().numel()<300
    assert torch.equal(raw[:,4],x.float().sigmoid().reshape(-1).topk(300).values)
    assert torch.equal(c,(x.float().sigmoid().reshape(-1).topk(300).indices%12))
    return out
a=once(logs,boxes);c=once(logs.to(torch.bfloat16),boxes.to(torch.bfloat16))
assert torch.equal(a['raw300_fp32'][2][:100],a['native100'][1])
assert a['native100'][0].dtype==torch.float32 and c['native100'][0].dtype==torch.bfloat16
start=time.perf_counter()
for _ in range(40):once(logs.to(torch.bfloat16),boxes.to(torch.bfloat16))
ms=(time.perf_counter()-start)*1000/40

# One true CPU AdamW continuation, with independent Torch/Python/NumPy random use.
random.seed(4);np.random.seed(5)
def toy():
    m=torch.nn.Sequential(torch.nn.Linear(3,3),torch.nn.Dropout(.3),torch.nn.Linear(3,1))
    m[0].requires_grad_(False);m[0].load_state_dict(parent)
    o=torch.optim.AdamW(m[2].parameters(),lr=.01)
    return m,o
parent={k:v.detach().clone() for k,v in torch.nn.Linear(3,3).state_dict().items()}
x=torch.randn(6,3)
def step(m,o):
    o.zero_grad();y=m(x).sum()*random.random()*float(np.random.random())
    y.backward();o.step()
    return y.detach().item()
m,o=toy();step(m,o)
identity={k:str(i+1)*64 for i,k in enumerate(R.REQUIRED)}
ct=dict(epoch=1,global_updates=1,next_microbatch=2,accumulation=2,microbatches_per_epoch=12,max_updates=60)
sampler=dict(seed=46,epoch_order_sha='a'*64,transform_sha='b'*64)
sched=dict(policy_sha='c'*64,next_global_update=1,last_group_lrs=[.01])
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'resume.pth'
    R.atomic_save(R.pack(m,o,identity,ct,sampler,sched,cuda=False),path)
    plain=step(m,o)
    clone,op=toy()
    state=torch.load(path,map_location='cpu',weights_only=True)
    R.restore_values(clone,op,state,identity,lambda a,b,c: (a,b,c)==(ct,sampler,sched) or sys.exit(1))
    R.restore_rng(state,cuda=False);resumed=step(clone,op)
    assert plain==resumed and all(torch.equal(p,q) for p,q in zip(m.parameters(),clone.parameters()))
    optimizer_match=all(torch.equal(o.state[p][k],op.state[q][k]) for p,q in zip(m[2].parameters(),clone[2].parameters()) for k in ('step','exp_avg','exp_avg_sq'))
    assert optimizer_match
print(json.dumps(dict(outcome='CPU_SYNTHETIC_CONTRACT_PASS',decode_head_source_sha256=head_sha,
 bbox_helper_source_sha256=bbox_sha,untouched_native100=True,raw_top300_pairs=True,raw_distinct_query_count=int(a['raw300_fp32'][1].unique().numel()),
 raw_top300_fp32=True,real_heads_forward_run=0,gpu_touched=False,h600_parsed=False,decode_cpu_fixture_ms=ms,
 resume_next_loss_bitwise=True,resume_adamw_3_state_tensors_exact=True),indent=2))
