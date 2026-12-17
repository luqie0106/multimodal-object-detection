"""Select a productive 1024px full-model run from brief, real admission."""
import json,math,random,statistics,os,sys,time,gc
from pathlib import Path
import fit

HEAD=fit.HERE/'upstream'
RESERVED=int(6.9*(1<<30))
WINDOW=8
# Sacrifice no more than three minutes to all variant feasibility checks.
ADMISSION=180
SENTINEL='Sentinel_5fa7eece7e6c81918e95e0325ec9c3f8'
def to_cpu(x,torch):
    if torch.is_tensor(x):return x.detach().cpu()
    if isinstance(x,dict):return {k:to_cpu(v,torch) for k,v in x.items()}
    if isinstance(x,list):return [to_cpu(v,torch) for v in x]
    if isinstance(x,tuple):return tuple(to_cpu(v,torch) for v in x)
    return x
def use_checkpoint(m):
    from torch.utils.checkpoint import checkpoint
    from engine.h2detr.backbone import Block
    nc=0
    for mod in m.modules():
        if isinstance(mod,Block):
            original=mod.forward
            def saved(*a,f=original,**kw):
                return checkpoint(f,*a,use_reentrant=False,**kw)
            mod.forward=saved
            nc+=1
    assert nc
    return nc
def atomic_torch(torch,pick,dst):
    p=Path(dst);temp=p.with_suffix('.tmp')
    with temp.open('wb') as f:
        torch.save(pick,f);f.flush();os.fsync(f.fileno())
    temp.replace(p)
def sample(d,s):
    n=len(d); epoch=2*s//n; ofs=2*s%n
    order=list(range(n));random.Random(fit.SEED+epoch).shuffle(order)
    a=[d[j] for j in order[ofs:ofs+2]]
    flips=[random.Random((fit.SEED<<28)+epoch*1400+im['id']).random()<.5 for im,t in a]
    return a,flips
def ema_tick(torch,averaged,current,blend):
    """H2 upstream averages floating types only; copy immutable/discrete state."""
    assert len(averaged)==len(current)
    a=[];b=[]
    with torch.no_grad():
        for e,v in zip(averaged,current):
            if e.is_floating_point():
                a.append(e);b.append(v)
            else:
                e.copy_(v)
        if a:torch._foreach_lerp_(a,b,blend)

def cleanup(torch):
    gc.collect()
    torch.cuda.empty_cache()
class Try:
    def __init__(self,torch,v,d,micro,chk,expected):
        torch.manual_seed(fit.SEED)
        self.t,self.v,self.d,self.micro,self.chk=torch,v,d,micro,chk
        self.cfg,self.m,self.transfer=fit.make(torch,v,'cuda',expected)
        if chk:use_checkpoint(self.m)
        self.m.cuda()
        fit.set_modes(self.m)
        self.opt=torch.optim.AdamW(fit.groups(self.m,v))
        self.crit=self.cfg.criterion.cuda().train()
        self.model_list=[p for p in self.m.parameters()]
        self.ema=[p.detach().clone() for p in self.model_list]
        self.step=0
    def take(self,nsteps,planned=None,deadline=None):
        torch=self.t
        t=[]
        for j in range(nsteps):
            if deadline and time.monotonic()>=deadline:break
            lrs=min(1.,(self.step+1)/200)
            if planned:
                phase=max(0,min(1,(self.step-200)/max(1,planned-200)))
                lrs*=.2+.8*(1+math.cos(phase*math.pi))/2
            for g in self.opt.param_groups:g['lr']=g['base_lr']*lrs
            a,flips=sample(self.d,self.step)
            bt=time.monotonic()
            z,g=fit.exact_step(torch,self.m,self.crit,self.opt,a,'cuda',self.micro,flips,validate=self.step==0)
            ema_tick(torch,self.ema,self.model_list,1-min(.999,(1+self.step)/(10+self.step)))
            torch.cuda.synchronize()
            if torch.cuda.max_memory_reserved()>RESERVED:raise torch.OutOfMemoryError('peak reserved > 6.9 GiB')
            self.step+=1
            dt=time.monotonic()-bt
            t.append(dt)
            self.last=dict(step=self.step,loss=z,grad_norm=g,seconds=dt,
                     reserved_bytes=torch.cuda.max_memory_reserved(),allocated_bytes=torch.cuda.max_memory_allocated())
        return t
    def park(self):
        res=dict(model=to_cpu(self.m.state_dict(),self.t),ema=to_cpu(self.ema,self.t),
                 opt=to_cpu(self.opt.state_dict(),self.t),rng=self.t.cuda.get_rng_state(),step=self.step)
        return res
    def restore(self,st):
        self.m.load_state_dict(st['model'],strict=True)
        self.opt.load_state_dict(st['opt'])
        self.ema=[p.to('cuda') for p in st['ema']]
        self.t.cuda.set_rng_state(st['rng'])
        self.step=st['step']
    def save(self,p,choice):
        named=[n for n,_ in self.m.named_parameters()]
        m=to_cpu(self.m.state_dict(),self.t)
        for k,e in zip(named,self.ema):m[k]=e.detach().cpu()
        atomic_torch(self.t,dict(ema=dict(module=m,updates=self.step),
          variant=self.v,parent_sha256=self.transfer['source_parent_sha256'],source_commit=fit.SOURCE_COMMIT,
          image_size=1024,num_classes=12,optimizer_steps=self.step,
          train_manifest_sha256=fit.TRAIN_SHA,choice=choice),p)

def main(out,lockfd):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    card=torch.cuda.get_device_properties(0)
    assert '5050' in card.name and card.total_memory>7*(1<<30)
    fit.save_json(out/'hardware.json',dict(device=card.name,total_memory=card.total_memory,torch=str(torch.__version__)))
    absolute=float(os.environ['MMD_H2_LOCK_START'])
    decision_deadline=absolute+ADMISSION
    remaining=float(os.environ["MMD_H2_GPU_CAP_SECONDS"])
    assert 0<remaining<fit.CAP
    finish=absolute+remaining-60
    d=fit.data()
    frozen=json.loads((fit.HERE/'cpu-admission.json').read_text())
    records={}
    admitted={}
    for v in ('M','X','L'):
        weight=fit.WEIGHTS/fit.MODELS[v][1]
        if time.monotonic()>=decision_deadline:
            records[v]=dict(status='NOT_RUN_PROBE_BUDGET')
            continue
        if not weight.is_file() or weight.stat().st_size!=fit.OFFICIAL[v][0]:
            records[v]=dict(status='WEIGHT_UNAVAILABLE_OR_INCOMPLETE')
            continue
        if v=='L' and admitted.get('X',({},None))[0].get('epochs_projected',0)>=8:
            records[v]=dict(status='OPTIONAL_L_UNNEEDED')
            continue
        attempts=[]
        for micro,chk in [(2,False),(1,False),(1,True)]:
            if time.monotonic()>=decision_deadline and admitted:break
            a=None
            try:
                torch.cuda.reset_peak_memory_stats()
                a=Try(torch,v,d,micro,chk, frozen['parent_sha256'] if v=='M' else None)
                ts=a.take(WINDOW,deadline=decision_deadline)
                if len(ts)<WINDOW:
                    attempts.append(dict(micro=micro,checkpoint=chk,status='ADMISSION_CLOCK',updates=len(ts)))
                    break
                sec=max(statistics.median(ts[1:]),.01)
                row=dict(status='PASS',micro=micro,grad_accum=2//micro,checkpoint=chk,
                   seconds_per_update=sec,images_per_second=2/sec,
                   epochs_projected=max(0,finish-time.monotonic())/sec/700/1.12,
                   transfer=a.transfer,probe_count=a.step,**a.last)
                admitted[v]=(row,a.park())
                attempts.append(row)
                break
            except (torch.OutOfMemoryError,MemoryError) as exc:
                attempts.append(dict(status='OOM',micro=micro,checkpoint=chk,error=str(exc)[:900]))
            except (FloatingPointError,ValueError,RuntimeError,AssertionError) as exc:
                attempts.append(dict(status='ENGINEERING_STOP',micro=micro,checkpoint=chk,error=str(exc)[:900]))
                break
            finally:
                del a;cleanup(torch)
        records[v]=attempts
        fit.save_json(out/'admission.json',records)
    fit.save_json(out/'admission.json',records)
    if not admitted:raise RuntimeError('No full model admitted at 1024, no resolution downgrade')
    # Require meaningful exposure and no more than 30% loss of throughput
    # before exchanging the VisDrone initialization for a larger COCO model.
    reference=admitted.get('M',({},None))[0].get('images_per_second',0.)
    q=next((v for v in ('X','L') if v in admitted and admitted[v][0]['epochs_projected']>=8
          and admitted[v][0]['images_per_second']>=.7*reference),None)
    v=q or ('M' if 'M' in admitted else max(admitted,key=lambda k:admitted[k][0]['images_per_second']))
    r,st=admitted.pop(v);del admitted
    cleanup(torch);torch.cuda.reset_peak_memory_stats()
    a=Try(torch,v,d,r['micro'],r['checkpoint'],r['transfer']['source_parent_sha256'])
    a.restore(st);del st
    sp=r['seconds_per_update']
    planned=max(a.step+1,int((finish-time.monotonic())/sp)+a.step)
    choice=dict(r,variant=v,planned_updates=planned,examples_per_update=2,absolute_gpu_cap_s=fit.CAP,remaining_gpu_cap_s=remaining)
    fit.save_json(out/'selected.json',choice)
    # Planned dose drives the LR schedule only; actual GPU elapsed time
    # drives the end, even when a partial last epoch remains.
    with (out/'updates.jsonl').open('x',buffering=1) as log:
        while time.monotonic()<finish-max(5,3*sp):
            n=25
            ts=a.take(n,planned,deadline=finish-max(5,3*sp))
            if not ts:break
            log.write(json.dumps(dict(**a.last,group_updates=len(ts),median_step_s=statistics.median(ts)))+'\n')
            if a.step//700 != (a.step-len(ts))//700:
                a.save(out/'last_ema.pth',choice)
    assert a.step>WINDOW and a.step>=min(700,planned),('insufficient real full-model training',a.step)
    a.save(out/'final_ema.pth',choice)
    fit.save_json(out/'train_complete.json',dict(outcome='TRAIN_ASSET_READY',variant=v,batch=r['micro'],
        updates=a.step,exposures=a.step*2,actual_train_epochs=a.step/700,
        allocated_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved(),
        final_ema_sha256=fit.sha(out/'final_ema.pth'),train_only=True,h600_read=False,test1000_read=False))
if __name__=='__main__':
    import fcntl
    assert os.environ.get('MMD_H2_AUTH')==SENTINEL and len(sys.argv)==3
    fd=int(sys.argv[2]); p=fit.ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
    assert os.path.samefile('/proc/self/fd/'+str(fd),p)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(fit.ROOT/'runs/research/astra-dense1400-20261217a'))
    from train_admission import gpu_snapshot
    gpu_snapshot()
    main(Path(sys.argv[1]),fd)
