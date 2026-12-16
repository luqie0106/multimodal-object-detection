"""CF-MRC native ECDet update path. No full-detector gradient or EMA."""
from prepare import *
import time,math,copy,ctypes
import torch
import torch.nn as nn
import torch.nn.functional as F
from engine.core import YAMLConfig
from engine.optim import ModelEMA
from engine.solver.ec_engine import train_one_epoch
from train_admission import verify_raw_loss_guard
from formal_loop import AdmissionComplete, TrainingGuard
from irx_data import IMAGENET_MEAN,IMAGENET_STD

def cpu():
    return int((Path(os.environ['CG'])/'cpu.stat').read_text().split()[1])/1e6
def start():
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    # Blocking host waits, to avoid burning a core spinning on the GPU.
    lib=ctypes.CDLL('libcuda.so.1')
    assert not lib.cuInit(0)
    code=lib.cuDevicePrimaryCtxSetFlags_v2(0,4)
    print('blocking flag return',code)
    torch.cuda.set_per_process_memory_fraction(int(6.6*2**30)//2**20*2**20/torch.cuda.get_device_properties(0).total_memory)
    torch.set_autocast_dtype('cuda',torch.bfloat16)
    assert torch.cuda.is_bf16_supported()
    assert '5050' in torch.cuda.get_device_name()
    assert verify_raw_loss_guard(EC,EC.parent/'prepare_source_receipt.json')['criterion_sha256']==read(C/'fa/run_receipt.json')['identity']['raw_loss_guard_criterion_sha256']
    fr=read(D/'freeze-dp.json')
    for key in ('H0','H1','A350dp'):assert sha(D/(key+'.json'))==fr[key]['ann_sha']
    assert sha(FA)==fr['parent_sha']==FASHA
    c=YAMLConfig(str(C/'cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml'),device='cuda',resume=None,tuning=None)
    p=c.model
    ck=torch.load(FA,map_location='cpu',weights_only=False,mmap=True)
    assert ck['ema']['updates']==17500 and ck['last_epoch']==49
    p.load_state_dict(ck['ema']['module'],strict=True)
    del ck
    return p.requires_grad_(False).cuda().eval(),c,fr

def state(p):
    h=hashlib.sha256()
    for key,val in p:
        h.update(key.encode());h.update(val.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class Branch(nn.Module):
    def __init__(self,stem):
        super().__init__()
        self.stem=copy.deepcopy(stem).requires_grad_(True)
        d=stem.proj.out_channels
        self.mix=nn.Conv2d(2*d,d,1)
        self.blocks=nn.ModuleList([nn.Sequential(nn.Conv2d(d,d,3,padding=1),nn.GroupNorm(32,d),nn.GELU()) for _ in range(2)])
        self.out=nn.Conv2d(d,d,1)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,x,f):
        y=self.mix(torch.cat([self.stem(x),f.detach()],1))
        for h in self.blocks:y=y+h(y)
        return self.out(y)

def quiet(t):return isinstance(t,(nn.modules.batchnorm._BatchNorm,nn.modules.dropout._DropoutNd,nn.MultiheadAttention)) or type(t).__name__=='DropPath'

class Wrapped(nn.Module):
    def __init__(self,p,rgb):
        super().__init__()
        self.base=p;self.rgb=rgb
        self.branch=Branch(p.backbone.backbone.patch_embed).cuda()
        self.black=(-torch.tensor(IMAGENET_MEAN)/torch.tensor(IMAGENET_STD)).cuda().reshape(1,3,1,1)
        self.probe=False;self.zero=False
        assert list(p.backbone.backbone.return_layers)==[10,11] and p.backbone.patch_size==16 and len(p.backbone.projector)==3
    def train(self,mode=True):
        super().train(mode);self.base.backbone.eval()
        for m in self.modules():
            if quiet(m):m.eval()
        return self
    def inputs(self,x):
        v=x[:,:3].contiguous()
        return v,v if self.rgb else x[:,3:].contiguous()
    def forward(self,x,targets=None):
        p=self.base;ad=p.backbone
        v,m=self.inputs(x)
        with torch.no_grad():
            if self.training:
                m=torch.where(torch.rand(len(v),1,1,1,device=v.device)<.25,self.black,m)
            elif self.zero:m=self.black.expand_as(m)
            z=torch.stack(ad.backbone(v)).mean(0)
            f=z.transpose(1,2).contiguous().view(len(v),-1,v.shape[2]//16,v.shape[3]//16)
        if self.training and getattr(self,'observe',None) is not None:
            self.observe(f,targets)
        b=self.branch(m,f)
        if not self.training:self.rho=b.float().norm()/f.float().norm()
        z=f+b
        if self.probe and self.training:z.register_hook(self.grad)
        projected=[layer(F.interpolate(z,scale_factor=2**(1-i),mode='bilinear',align_corners=False)) for i,layer in enumerate(ad.projector)]
        return p.decoder(p.encoder(projected),targets)
    def grad(self,v):self.injection_grad=float(v.float().norm())

class BranchEMA(ModelEMA):
    def update(self,model):super().update(model.branch)

def seed(s):
    torch.manual_seed(s);random.seed(s);np.random.seed(s)
def lr(n,total):
    if n<=300:return 2e-4*n/300
    return 2e-6+.5*(2e-4-2e-6)*(1+math.cos(math.pi*(n-300)/(total-300)))
def check_time():
    if cpu()+5>=float(os.environ['REMCPU']):raise TimeoutError('CPU budget')
    if torch.cuda.max_memory_reserved()>6.6*2**30:raise MemoryError('VRAM')
def run_native(net,criterion,loader,steps,probe=None,record=None):
    ema=BranchEMA(net.branch,decay=.999,warmups=200)
    opt=torch.optim.AdamW(net.branch.parameters(),lr=lr(1,steps),weight_decay=1e-4)
    assert {id(p) for p in net.branch.parameters()}=={id(p) for g in opt.param_groups for p in g['params']}
    guard=TrainingGuard(torch,net,criterion,opt,max_norm=.1,expect_loss_dtype=torch.float32).install()
    def opt_hook(*args):
        idx=ema.updates
        assert guard.counts['optimizer_calls']==idx+1
        if probe is not None and idx<2:
            assert all(p.grad is None for p in net.base.parameters())
            gs={n:float(t.grad.norm()) for n,t in net.branch.named_parameters()}
            probe[f'grad_{idx+1}']=dict(tensors=gs,injected=net.injection_grad)
            assert net.injection_grad>0 and gs['out.weight']>0
            if idx==1:
                assert min(gs.values())>0
                net.probe=False
        check_time()
    opt.register_step_pre_hook(opt_hook)
    class Clock:
        def step(self,k,optimizer):
            n=k+1
            assert guard.counts['optimizer_calls']==ema.updates==n
            if probe is not None:
                if n==1:
                    probe['first_weight_norm']=float(net.branch.out.weight.norm().detach())
                    probe['first_EMA_norm']=float(ema.module.out.weight.norm())
                    assert min(probe['first_weight_norm'],probe['first_EMA_norm'])>0
                if n==5:
                    torch.cuda.synchronize();self.t=time.monotonic();self.c=cpu()
                if n==20:
                    torch.cuda.synchronize()
                    probe.update(update_wall=(time.monotonic()-self.t)/15,update_cpu=(cpu()-self.c)/15,
                        updates=n,ema=ema.updates,optimizer=guard.counts,lr20=optimizer.param_groups[0]['lr'])
                    raise AdmissionComplete
            if n<steps:optimizer.param_groups[0]['lr']=lr(n+1,steps)
            return optimizer
    sched=Clock()
    scaler=torch.amp.GradScaler('cuda',enabled=False)
    try:
        for e in range(30):
            loader.set_epoch(e);guard.reset_epoch()
            if record:record.begin(e)
            ts=train_one_epoch(True,sched,net,criterion,loader,opt,torch.device('cuda'),e,max_norm=.1,
                   print_freq=200,ema=ema,scaler=scaler)
            if record:record.end(ts['loss'],ema,opt)
            print('epoch-end',e,ts['loss'],ema.updates,cpu(),flush=True)
    except AdmissionComplete:assert probe is not None and ema.updates==20
    finally:guard.remove()
    return ema

def evaluate_equivalence(net,valid,post,out):
    from ecdet_adapter import native_to_rows
    net.eval();diff={'pred_logits':0.,'pred_boxes':0.};i=0
    start_cpu=cpu();start_wall=time.monotonic()
    tw=tc=0.
    with torch.no_grad():
        for x,y in valid:
            x=x.cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net.base(x[:,:3].contiguous())
            torch.cuda.synchronize();a=time.monotonic();b=cpu()
            with torch.autocast('cuda',dtype=torch.bfloat16):out1=net(x)
            w,h=map(int,y[0]['orig_size'])
            z=post({k:out1[k].float() for k in diff},torch.tensor([[w,h]],device='cuda',dtype=torch.float32))[0]
            rows=native_to_rows(z,w,h);assert len(rows)
            torch.cuda.synchronize();i+=1
            if i>1:
                tw+=time.monotonic()-a;tc+=cpu()-b
            for key in diff:
                assert torch.equal(pred[key],out1[key]),(key,float((pred[key]-out1[key]).abs().max()))
            if i==8:break
    assert i==8
    out.update(matched_eval_images=i,max_abs=diff,eval_per_im=tw/7,eval_cpu_per_im=tc/7,
            paired_ref_and_model_wall=time.monotonic()-start_wall,paired_ref_and_model_cpu=cpu()-start_cpu)
def g0():
    receipts={'code':os.environ['SRC'],'stage':'G0-start'}
    try:
        p,c,fr=start()
        receipts['stage']='loaded'
        seed(20261216)
        net=Wrapped(p,False)
        assert not any(t.requires_grad for t in p.parameters())
        pd,m0=state(p.named_parameters()),state(p.named_buffers())
        receipts.update(param_sha=pd,buffer_sha=m0,branch_parameters=sum(t.numel() for t in net.branch.parameters()))
        eval_loader=cfg('H1',False)
        evaluate_equivalence(net,eval_loader,c.postprocessor.eval().cuda(),receipts)
        data=cfg('H0',True);data.set_epoch(0)
        x,y=next(iter(data));x=x.cuda();y=[{k:v.cuda() for k,v in target.items()} for target in y]
        net.rgb=True
        rgb,copyrgb=net.inputs(x)
        assert torch.equal(rgb,copyrgb)
        net.rgb=False;net.train()
        assert p.encoder.training and p.decoder.training and not any(m.training for m in p.backbone.modules())
        modes={name:[type(t).__name__,t.training,getattr(t,'drop_prob',getattr(t,'p',getattr(t,'dropout',None))) if quiet(t) else None] for name,t in net.named_modules()}
        assert not any(m.training for m in net.modules() if quiet(m))
        write('module-modes.json',modes)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            native=set(p(rgb,y))
        assert {'pred_logits','pred_boxes','aux_outputs','enc_aux_outputs','dn_outputs','dn_meta'}<=native
        def verify(_,args,out):
            assert set(out)==native
            receipts.update(train_keys=sorted(native),pred_dtype=str(out['pred_logits'].dtype),autocast=str(torch.get_autocast_dtype('cuda')))
            assert torch.get_autocast_dtype('cuda')==torch.bfloat16
            h.remove()
        h=net.register_forward_hook(verify)
        crit=c.criterion.cuda()
        def loss_hook(_,args,out):
            receipts['losses']={k:float(v.detach()) for k,v in out.items()}
            hh.remove()
        hh=crit.register_forward_hook(loss_hook)
        receipts.update(stage='probe20',rgb_identical=True,verified_modes=sha(D/'module-modes.json'))
        seed(20261216);data=cfg('H0',True);net.probe=True
        run_native(net,crit,data,fr['H0']['steps'],receipts)
        assert pd==state(p.named_parameters()) and m0==state(p.named_buffers())
        assert all(t.grad is None for t in p.parameters())
        receipts['parent_unchanged']=True
        steps=fr['step_total']
        exports=6*fr['H1']['images']+1400
        gpu_before=13200-float(os.environ['REMGPU'])+time.monotonic()-started
        cpu_before=3150-float(os.environ['REMCPU'])+cpu()
        gpu_s=gpu_before+steps*receipts['update_wall']+exports*receipts['eval_per_im']
        core_s=cpu_before+steps*receipts['update_cpu']+exports*receipts['eval_cpu_per_im']
        receipts.update(stage='cost',updates_est=steps,exports_min=exports,
            projected_locked_min=gpu_s/60,projected_core_min=core_s/60,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
            consumed_cg=cpu(),g0_gpu_cost_pass=gpu_s<=12000,CPU_fit_estimate=core_s<=3150)
        receipts['stage']='ready' if gpu_s<=12000 and core_s<=3150 else 'stop-cost'
        print('admission',receipts['stage'],gpu_s/60,core_s/60)
    finally:
        if torch.cuda.is_initialized():receipts['peak_reserved_GiB']=torch.cuda.max_memory_reserved()/2**30
        write('g0-'+str(os.getpid())+'.json',receipts)
if __name__=='__main__':
    started=time.monotonic()
    assert sys.argv[1]=='g0'
    g0()
