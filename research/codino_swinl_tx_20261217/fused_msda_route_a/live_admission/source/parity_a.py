"""Actual CUDA parity only under the later separately approved locked dispatcher."""
import hashlib,json,os,pathlib,time
import torch
import fit
import fused_msda as ms
from ops_bridge import deform

def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def _inputs(b,hw,dtypes,noncontig):
    q,h,c,p=31,8,32,4;K=sum(a*b for a,b in hw);L=len(hw)
    if noncontig:
        v=torch.randn(b,h,K,c*2,device='cuda',dtype=dtypes[0]).transpose(1,2)[...,::2]
        x=torch.empty(b,q,h,L,p,4,device='cuda',dtype=dtypes[1])[...,::2].uniform_(.051,.947)
        a=torch.randn(b,h,q,L,p*2,device='cuda',dtype=dtypes[2]).transpose(1,2)[...,::2]
        assert all(not z.is_contiguous() for z in (v,x,a))
    else:
        v=torch.randn(b,K,h,c,device='cuda',dtype=dtypes[0])
        x=torch.empty(b,q,h,L,p,2,device='cuda',dtype=dtypes[1]).uniform_(.051,.947)
        a=torch.randn(b,q,h,L,p,device='cuda',dtype=dtypes[2])
    x[0,0,0,0,0]=torch.tensor([-.083,.37],device='cuda',dtype=x.dtype)
    x[0,0,0,1,0]=torch.tensor([1.077,.63],device='cuda',dtype=x.dtype)
    x[0,0,0,2,0]=torch.tensor([-2.,3.],device='cuda',dtype=x.dtype)
    return v,x,a

def run(out):
    t0=time.monotonic()
    meta=json.loads((fit.HERE/'native-build.json').read_text())
    assert sha(fit.HERE/'msda-sm120.cubin')==meta['cubin_sha256']=='ddeacd131db7b57e373e2766c27a033b3a1929ed27c84fae2ddb283e6b4508f7'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0)
    torch.manual_seed(814701)
    f32=torch.float32;bf=torch.bfloat16
    forms=[
        ('FP32_four_levels_batch2_im2col1_noncontiguous',2,((5,8),(3,4),(2,3),(1,2)),(f32,f32,f32),True,1,False),
        ('FP32_five_levels_nondefault_stream',1,((7,11),(4,6),(2,3),(1,2),(1,1)),(f32,f32,f32),False,64,True),
        ('BF16_value_and_attention_FP32_locations',1,((7,11),(4,6),(2,3),(1,2),(1,1)),(bf,f32,bf),True,1,False),
        ('BF16_all_external_noncontiguous',1,((5,8),(3,4),(2,3),(1,2)),(bf,bf,bf),True,1,False),
    ]
    torch.cuda.reset_peak_memory_stats()
    records=[]
    inactive={'status':'RUNNING_NOT_A_PASS','kernel_sha256':meta['cubin_sha256']}
    fit.save(out/'parity-incomplete.json',inactive)
    for name,b,hw,dtypes,nc,step,nondefault in forms:
        if time.monotonic()-t0>=45:raise TimeoutError('45-second true CUDA parity bound')
        owned=torch.cuda.Stream() if nondefault else torch.cuda.current_stream()
        with torch.cuda.stream(owned),torch.autocast('cuda',dtype=bf):
            v,g,w=_inputs(b,hw,dtypes,nc)
            s,st=ms.layout(hw,v.device)
            p=[z.detach().requires_grad_() for z in (v,g,w)]
            q=[z.detach().requires_grad_() for z in (v,g,w)]
            a=ms.apply(p[0],s,st,p[1],p[2],step)
            z=torch.randn_like(a)
            grads=torch.autograd.grad(a,p,z)
            with torch.autocast('cuda',enabled=False):
                r=deform(q[0],s,q[1],q[2])
            rr=torch.autograd.grad(r,q,z)
            assert tuple(a.shape)==(b,31,256) and a.dtype==dtypes[0]
            evidence=[]
            for n,y,x,dt in zip(('output','value','sampling_xy','attention'),(a,*grads),(r,*rr),(dtypes[0],*dtypes)):
                assert y.dtype==x.dtype==dt and torch.isfinite(y).all() and torch.isfinite(x).all(),(name,n)
                if dt==torch.bfloat16:
                    eps=(0.016,0.002)
                elif n=='output':eps=(2e-4,3e-5)
                else:eps=(8e-4,1e-4)
                torch.testing.assert_close(y.float(),x.float(),rtol=eps[0],atol=eps[1],msg=lambda e:f'{name}:{n}: {e}')
                yf=y.detach().float();xf=x.detach().float()
                delta=(yf-xf).abs()
                evidence.append(dict(quantity=n,dtype=str(dt),max_abs=float(delta.max()),
                                     rtol=eps[0],atol=eps[1],entries=y.numel()))
            assert all(float(x.abs().sum())>0 for x in grads)
            assert float(grads[1][0,0,0,2,0].abs().sum())==0.
            records.append(dict(case=name,levels=hw,batch=b,im2col_step=step,noncontig=nc,
                                nondefault_stream=nondefault,measurements=evidence))
        owned.synchronize()
        if torch.cuda.max_memory_reserved()>int(7.35*(1<<30)):raise RuntimeError('parity exceeded reserved memory ceiling')
        fit.save(out/'parity-incomplete.json',dict(**inactive,verified_cases=records))
        del v,g,w,p,q,a,z,grads,r,rr
    assert ms.COUNTS['fused_forward']==ms.COUNTS['fused_backward']==len(forms)
    assert not ms.COUNTS['cpu_reference']
    elapsed=time.monotonic()-t0
    assert elapsed<45 and torch.cuda.is_initialized()
    info=dict(outcome='PASS_TRUE_CUDA_PARITY',case_count=len(forms),cases=records,case_gpu_seconds=elapsed,
              torch=str(torch.__version__),device=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability()),
              kernel_sha256=meta['cubin_sha256'],fused_dispatch=dict(ms.COUNTS),
              peak_reserved=torch.cuda.max_memory_reserved(),peak_allocated=torch.cuda.max_memory_allocated(),
              official_v4_comparator='ops_bridge.deform',scope='PARITY_ONLY_B_MAY_QUEUE_BEHIND_THIS_TASK',
              approval=os.environ['MMD_CODINO_DISTINCT_GPU_APPROVAL'],systemd_invocation=os.environ['INVOCATION_ID'])
    final=out/'parity-verified.json';fit.save(final,info)
    with final.open('rb') as f:os.fsync(f.fileno())
    fd=os.open(out,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    print('PASS_TRUE_CUDA_PARITY',sha(final),flush=True)
    torch.cuda.empty_cache()
    return info
