"""Frozen two-arm center-difference probe, A700 training and B700 terminal export."""
import copy
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path.cwd().resolve()
JOB=Path(__file__).resolve().parents[1]
HIST=ROOT/'runs/research/r26-a-cfmrc-20261216'
BASE=ROOT/'runs/research/c3r-20261214a'
SRC=Path(__file__).resolve().parent
sys.path.insert(0,str(HIST))
import cf
from ecdet_adapter import native_to_rows

CAP=4.5*2**30
BASE_SHA='4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
IR_SHA='eb86b37d3658dd851cca74b49766bfc8531434c8d0d08c1933e18e90197ec6de'
ASHA='69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'
BSHA='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
SEED=20261216
ARM=sys.argv[1]
assert ARM in ('D','V')
D=JOB/ARM

def atomic(name,obj):
    tmp=D/(name+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2,allow_nan=False)+'\n')
    tmp.replace(D/name)

def asset_integrity():
    idents={BASE/'A.json':ASHA,BASE/'split.json':'d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3',
            BASE/'fa/final.pth':BASE_SHA,HIST/'realA.pth':IR_SHA,
            HIST/'cf.py':'40b1becce587339d5afe39143e3f5595e017363835ac60a9c8c7bf8b5e6b6939',
            HIST/'prepare.py':'d1af1d190cf0e5f89db110b195818b97297411bd0c416f88c906ab806b945371'}
    for p,h in idents.items(): assert cf.sha(p)==h,p
    meta=cf.read(BASE/'split.json')
    gs_path=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
    assert cf.sha(gs_path)==meta['source'] and meta['ann_hash']['B']==BSHA
    assert meta['ann_hash']['A']==ASHA
    g=cf.read(gs_path)['scene_groups']
    a=cf.read(BASE/'A.json')
    a_ids={t['id'] for t in a['images']}
    a_stems={Path(i['file_name']).stem for i in a['images']}
    assert len({g[x] for x in a_stems})==318 and len(a_ids)==len(a_stems)==700
    fr=cf.read(HIST/'freeze-dp.json')
    assert cf.sha(HIST/'A350dp.json')==fr['A350dp']['ann_sha']
    seed_data=cf.read(HIST/'A350dp.json')
    prior_ids={i['id'] for i in seed_data['images']}
    assert len(prior_ids)==337 and prior_ids<=a_ids
    ref=cf.read(HIST/'realA-done.json')
    assert ref['FA']==BASE_SHA and ref['sha']==IR_SHA and ref['updates']==5040 and ref['split']=='A350dp'
    assert cf.verify_raw_loss_guard(cf.EC,cf.EC.parent/'prepare_source_receipt.json')['criterion_sha256']==cf.read(BASE/'fa/run_receipt.json')['identity']['raw_loss_guard_criterion_sha256']
    atomic('identity.json',dict(checkpoints=[BASE_SHA,IR_SHA],A_sha=ASHA,B_expected_sha=BSHA,
                               A_scenes=318,REAL_A_training_scenes=fr['A350dp']['scenes'],
                               import_paths={str(p):h for p,h in idents.items()}))
    return a_ids,a_stems,g

class Residual(nn.Module):
    def __init__(self,d,arm):
        super().__init__()
        self.arm=arm
        self.down=nn.Conv2d(d,32,1,bias=False)
        self.depth=nn.Conv2d(32,32,3,groups=32,bias=False)
        self.norm=nn.GroupNorm(8,32)
        self.out=nn.Conv2d(32,d,1,bias=False)
        nn.init.zeros_(self.out.weight)
        xc=torch.zeros(1,1,3,3)
        xc[...,1,1]=1.
        self.register_buffer('delta',xc)
        self.track=False
        self.rho=None

    def kernel(self):
        k=self.depth.weight.float()
        return k-k.sum((-2,-1),keepdim=True)*self.delta if self.arm=='D' else k

    def forward(self,z):
        x=F.pad(self.down(z),(1,1,1,1),mode='replicate')
        r=self.out(F.gelu(self.norm(F.conv2d(x,self.kernel(),groups=32))))
        if self.track:
            self.rho=float(r.float().norm()/z.float().norm().clamp_min(1e-12))
        return z+r

def kernel_test(m):
    # CPU only, no alteration to the paired RNG.
    k=m.depth.weight.detach().cpu().float()
    g=torch.Generator().manual_seed(SEED+70)
    for x in (torch.ones(1,32,10,8),torch.randn(1,32,10,8,generator=g)):
        u=F.pad(x,(1,1,1,1),mode='replicate')
        ref=F.conv2d(u,k,groups=32)-F.conv2d(x,k.sum((-2,-1),keepdim=True),groups=32)
        kk=k.clone();kk[...,1,1]-=k.sum((-2,-1))
        got=F.conv2d(u,kk,groups=32)
        torch.testing.assert_close(got,ref,atol=1e-5,rtol=1e-5)
        if (x==1).all(): torch.testing.assert_close(got,torch.zeros_like(got),atol=1e-5,rtol=0.)
    return 'FP32 ordinary kernel exactly represents central difference within 1e-5'

def bit_check(device,net,adapter,cfg):
    loader=cf.cfg('A',False)
    post=cfg.postprocessor.eval().to(device)
    dims={x['id']:(x['width'],x['height']) for x in cf.read(BASE/'A.json')['images']}
    injected=[True]
    h=net.branch.stem.register_forward_hook(lambda _m,_i,y: adapter(y) if injected[0] else y)
    with torch.no_grad():
        for k,(s,t) in enumerate(loader):
            if k==8: break
            assert s.shape==(1,6,1024,1024)
            w,hh=dims[int(t[0]['image_id'].item())]
            s=s.to(device);size=torch.tensor([[w,hh]],device=device,dtype=torch.float32)
            for amp in (False,True):
                pred=[]
                for flag in (False,True):
                    injected[0]=flag
                    with torch.autocast('cuda',enabled=amp,dtype=torch.bfloat16):
                        y=net(s)
                    p={n:y[n].float() for n in ('pred_logits','pred_boxes')}
                    assert all(v.isfinite().all() for v in p.values())
                    pred.append((p,native_to_rows(post(p,size)[0],w,hh)))
                for name in pred[0][0]: assert torch.equal(pred[0][0][name],pred[1][0][name]),(k,amp,name)
                assert pred[0][1]==pred[1][1],(k,amp)
    h.remove()
    atomic('identity8.json',dict(A_images=8,FP32=True,BF16=True,native_rows=True))

def lr(n):
    if n<=100:return 2e-4*n/100
    return 2e-6+0.5*(2e-4-2e-6)*(1+math.cos(math.pi*(n-100)/600))

def prep_run():
    D.mkdir(exist_ok=False)
    start=time.monotonic()
    a_ids,a_stems,scenes=asset_integrity()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    # Reuse CF-MRC's measured host-sync mode before first CUDA context.
    lib=cf.ctypes.CDLL('libcuda.so.1')
    assert lib.cuInit(0)==0
    lib.cuDevicePrimaryCtxSetFlags_v2(0,4)
    assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
    assert torch.cuda.is_bf16_supported()
    torch.cuda.set_per_process_memory_fraction(CAP/torch.cuda.get_device_properties(0).total_memory)
    cfg=cf.YAMLConfig(str(BASE/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml'),device='cuda',resume=None,tuning=None)
    p=cfg.model
    ck=torch.load(BASE/'fa/final.pth',map_location='cpu',weights_only=False,mmap=True)
    assert ck['ema']['updates']==17500 and ck['last_epoch']==49
    p.load_state_dict(ck['ema']['module'],strict=True);del ck
    cf.seed(SEED)
    net=cf.Wrapped(p.to('cuda').requires_grad_(False),False)
    ck=torch.load(HIST/'realA.pth',map_location='cpu',weights_only=False,mmap=True)
    assert ck['FA']==BASE_SHA and ck['arm']=='realA' and ck['ema']['updates']==5040 and ck['epoch']==30
    net.branch.load_state_dict(ck['ema']['module'],strict=True);del ck
    net.eval().requires_grad_(False)
    dev=torch.device('cuda')
    old=dict(base=cf.state(net.base.state_dict().items()),ir=cf.state(net.branch.state_dict().items()))
    d=net.branch.stem.proj.out_channels
    cf.seed(SEED)
    adapter=Residual(d,ARM).to(dev)
    initial=cf.state(adapter.state_dict().items())
    atomic('kernel.json',dict(result=kernel_test(adapter),stem_channels=d,initial_sha=initial))
    if ARM=='V': assert cf.read(JOB/'D/kernel.json')['initial_sha']==initial
    bit_check(dev,net,adapter,cfg)
    if ARM=='D':
        assert not (JOB/'V').exists()
    net.branch.stem.register_forward_hook(lambda _m,_i,z: adapter(z))
    criterion=cfg.criterion.to(dev).train()
    loader=cf.cfg('A',True)
    assert loader.num_workers==0 and len(loader)==350 and loader.batch_size==2 and loader.drop_last
    assert set(loader.dataset.ids)==a_ids
    cf.seed(SEED)
    net.train()
    # Keep native DN/aux criterion path, while frozen BN/dropout stay on their validated CF-MRC modes.
    assert net.base.decoder.training and net.base.decoder.num_denoising>0
    opt=torch.optim.AdamW(adapter.parameters(),lr=lr(1),weight_decay=1e-4)
    ema=cf.ModelEMA(adapter,decay=.999,warmups=200)
    stream=hashlib.sha256(); n=0
    cpu0=cf.cpu(); t0=time.monotonic();times=[]
    adapter.track=True
    for e in range(2):
        loader.set_epoch(e)
        for i,(s,ts) in enumerate(loader):
            tstep=time.monotonic()
            assert s.shape==(2,6,1024,1024) and len(ts)==2
            stream.update(s.reshape(-1)[::2048].contiguous().numpy().tobytes())
            for t in ts:
                for k,v in sorted(t.items()):
                    if isinstance(v,torch.Tensor):
                        stream.update(k.encode());stream.update(str(v.shape).encode())
                        stream.update(v.detach().cpu().contiguous().numpy().tobytes())
            x=s.to(dev); ts=[{k:v.to(dev) for k,v in y.items()} for y in ts]
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=net(x,targets=ts)
            assert out['pred_boxes'].isfinite().all()
            with torch.autocast('cuda',enabled=False):
                losses=criterion(out,ts,epoch=e,step=i,global_step=n,epoch_step=350)
                loss=sum(losses.values())
            assert loss.dtype==torch.float32 and loss.isfinite().item()
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(adapter.parameters(),.1,error_if_nonfinite=True)
            g=None
            if n in (0,1,4,19):
                assert all(p.grad is None for p in net.parameters())
                g={k:float(v.grad.norm()) for k,v in adapter.named_parameters()}
                if n==0:
                    assert g['out.weight']>0 and all(v==0 for k,v in g.items() if k!='out.weight')
                if n==4:
                    assert all(g[k]>0 for k in ('down.weight','depth.weight','out.weight')) and adapter.rho>0
            opt.step();ema.update(adapter)
            n+=1
            used_lr=opt.param_groups[0]['lr']
            opt.param_groups[0]['lr']=lr(min(n+1,700))
            assert ema.updates==n and torch.cuda.max_memory_reserved()<=CAP
            t1=time.monotonic();times.append(t1-tstep)
            with (D/'updates.jsonl').open('a') as h:
                h.write(json.dumps(dict(n=n,epoch=e,loss=float(loss),grad=float(gn),lr=used_lr,
                    reserved=torch.cuda.max_memory_reserved(),layer_grad=g,rho=adapter.rho),allow_nan=False)+'\n')
            if n==20:
                early=(t1-t0)/20
                cost=cf.cpu()-cpu0
                gpu_elapsed=t1-float(os.environ['DCR_GPU_BEGIN'])
                steps_left=(1400 if ARM=='D' else 700)-20
                export_left=(1400 if ARM=='D' else 700)
                gpu_est=gpu_elapsed+1.2*(steps_left*early+export_left*.104+12)
                cpu_est=cf.cpu()+1.2*(steps_left*cost/20+export_left*.06+120)
                atomic('admission20.json',dict(step20=n,step_seconds=early,step_cpu=cost/20,
                    proj_gpu_seconds=gpu_est,proj_cpu_seconds=cpu_est,reserved=torch.cuda.max_memory_reserved(),
                    passed=gpu_est<=1380 and cpu_est<=1500))
                assert gpu_est<=1380 and cpu_est<=1500,'budget extrapolation'
        print(ARM,'EPOCH',e+1,'UPDATES',n,flush=True)
    assert n==700 and ema.updates==n
    parental=dict(base=cf.state(net.base.state_dict().items()),ir=cf.state(net.branch.state_dict().items()))
    assert old==parental
    ah=stream.hexdigest()
    if ARM=='V': assert ah==cf.read(JOB/'D/train.json')['input_label_digest'],'arms received different examples/aug'
    ck=D/'final-ema.pth'
    tmp=ck.with_suffix('.tmp')
    torch.save(dict(source=os.environ['DCR_SOURCE'],protocol='9423ebcf20ff2d55f6b2872e93fca25d6a9c9001',
                    arm=ARM,base=BASE_SHA,ir=IR_SHA,ema=ema.state_dict()),tmp)
    tmp.replace(ck)
    adapter.load_state_dict(ema.module.state_dict(),strict=True)
    atomic('train.json',dict(arm=ARM,updates=n,ema=ema.updates,frozen_hash=parental,sha=cf.sha(ck),
        input_label_digest=ah,wall_sec=time.monotonic()-start,cpu_sec=cf.cpu(),reserved=torch.cuda.max_memory_reserved(),
        seed=SEED,step_average=sum(times)/len(times)))
    assert cf.sha(BASE/'B.json')==BSHA
    b=cf.read(BASE/'B.json')
    idx={k['id']:(Path(k['file_name']).stem,k['width'],k['height']) for k in b['images']}
    bn={x[0] for x in idx.values()}
    assert len(bn)==700 and not a_stems&bn and not {scenes[x] for x in bn}&{scenes[x] for x in a_stems}
    post=cfg.postprocessor.eval().to(dev)
    net.eval();adapter.eval()
    stream={};es=time.monotonic();ec=cf.cpu()
    adapter.track=False
    with torch.no_grad():
        for j,(s,y) in enumerate(cf.cfg('B',False)):
            k,w,h=idx[int(y[0]['image_id'].item())]
            assert k not in stream and s.shape==(1,6,1024,1024)
            sz=torch.tensor([[w,h]],device=dev,dtype=torch.float32);s=s.to(dev)
            with torch.autocast('cuda',dtype=torch.bfloat16): ret=net(s)
            out={a:ret[a].float() for a in ('pred_logits','pred_boxes')}
            stream[k]=[v for v in native_to_rows(post(out,sz)[0],w,h) if v[5]>=.001]
            if j==31:
                sec=(time.monotonic()-es)/32;co=(cf.cpu()-ec)/32
                nleft=(1400 if ARM=='D' else 700)-32
                gpu_est=time.monotonic()-float(os.environ['DCR_GPU_BEGIN'])+1.2*(nleft*sec+(700*float(cf.read(D/'train.json')['step_average']) if ARM=='D' else 0)+6)
                cpu_est=cf.cpu()+1.2*(nleft*co+(700*cost/20 if ARM=='D' else 0)+120)
                atomic('export32.json',dict(images=32,sec_per_image=sec,cpu_per_image=co,gpu_est=gpu_est,
                                             cpu_est=cpu_est,passed=gpu_est<=1380 and cpu_est<=1500))
                assert gpu_est<=1380 and cpu_est<=1500,'export projection'
            assert torch.cuda.max_memory_reserved()<=CAP
    assert set(stream)==bn
    with gzip.open(D/'native.tmp','wt',compresslevel=1) as f:json.dump(stream,f,allow_nan=False,separators=(',',':'))
    (D/'native.tmp').replace(D/'native.json.gz')
    atomic('complete.json',dict(sha=cf.sha(D/'native.json.gz'),images=len(stream),rows=sum(map(len,stream.values())),
                                checkpoint_sha=cf.sha(ck),reserved=torch.cuda.max_memory_reserved(),exit_code=0))
    print(ARM,'EXPORT COMPLETE',len(stream),flush=True)

if __name__=='__main__': prep_run()
