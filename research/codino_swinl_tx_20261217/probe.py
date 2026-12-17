"""One bounded real CUDA admission; never a long or production run."""
import contextlib,gc,json,os,sys,time,statistics
from pathlib import Path
import fit
def snap(torch):
    return dict(peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                current_allocated=torch.cuda.memory_allocated(),
                current_reserved=torch.cuda.memory_reserved())
def sync_ema(torch,ema,model):
    with torch.no_grad():
        for e,p in zip(ema,model.parameters()):
            e.lerp_(p.detach(),.10)
def attempt(torch,out,profile,deadline,expected,d):
    cpu_optim=profile!='gpu_fused'
    cpu_acts=profile=='cpu_adam_cpu_saved'
    torch.manual_seed(fit.S)
    cfg=fit.deps()
    model,ident=fit.init(torch,cfg,expected)
    assert all(p.requires_grad for n,p in model.named_parameters() if n.startswith('backbone.'))
    model.train().cuda()
    fp=fit.safe_loss(model,torch,'cuda')
    pg=fit.groups(model)
    opt=fit.CPUStateAdamW(pg,torch,.10) if cpu_optim else torch.optim.AdamW(
        [dict(params=p,lr=lr*.10,weight_decay=1e-4) for p,lr in pg],betas=(.9,.999),fused=True)
    sample_w=next(p for n,p in model.named_parameters() if n.startswith('backbone.') and p.ndim==4)
    old=sample_w.detach().clone()
    histories=[]
    ctx=(lambda:torch.autograd.graph.save_on_cpu(pin_memory=False)) if cpu_acts else contextlib.nullcontext
    epochs=[x for x in d if x[0]['width']==1920 and x[0]['height']==1080]
    assert len(epochs)>=4
    prep=time.monotonic()
    for unit in range(2):
        if time.monotonic()>=deadline:raise TimeoutError('window ended before complete 2-update proof')
        model.zero_grad(set_to_none=True)
        ws=time.monotonic()
        steps=[]
        for micro in range(2):
            if time.monotonic()>=deadline:raise TimeoutError('protected warmup stop')
            row=epochs[unit*2+micro]
            pack=fit.batch(model,row,'cuda',bool(micro))
            with ctx():
                nloss,parts=fit.loss_parts(model,pack,torch,'cuda')
                (nloss/2).backward()
            torch.cuda.synchronize()
            steps.append(dict(image=row[0]['id'],shape=list(pack['inputs'].shape),loss=float(nloss.detach()),
              elts=len(parts),**snap(torch)))
            del pack,parts,nloss
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.1,error_if_nonfinite=True)
        assert torch.isfinite(norm) and norm>0
        opt.step()
        torch.cuda.synchronize()
        if unit==0:assert not torch.equal(sample_w.detach(),old),'full model step did not update backbone'
        histories.append(dict(update=unit+1,seconds=time.monotonic()-ws,grad=float(norm),samples=steps,**snap(torch)))
        fit.save(out/(profile+'-steps.json'),histories)
        if torch.cuda.max_memory_reserved()>int(7.35*(1<<30)):
            raise torch.OutOfMemoryError('peak reserved > 7.35GiB safe')
    from ops_bridge import CALLS
    mem=snap(torch)
    assert all(CALLS[k]>0 for k in ('msda','roi_align','nms'))
    # Both real optimizer updates completed; archive a bounded proof snapshot only.
    p=out/'admission-model.pth';tmp=p.with_suffix('.tmp')
    torch.save(dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},updates=2,
               weights_sha256=expected,proof_only=True,image_area=1024**2,variant='swinl_codino64'),tmp)
    tmp.replace(p)
    sec=statistics.median([h['seconds'] for h in histories])
    return dict(outcome='ADMITTED_NOT_LONG_TRAIN',profile=profile,updates=2,microbatch=1,accumulation=2,
               seconds_per_update=sec,images_per_second=2/sec,exposure_epoch_seconds=700*sec,
               static_recommended_gpu_seconds_per_epoch=700*sec,probe_only_sha256=fit.sha(p),
               cpu_optimizer_state_bytes=opt.state_bytes if cpu_optim else 0,source=ident,
               fp32_loss_paths=fp,operators=dict(CALLS),**mem)
def run(out,gpu_fd):
    import cv2,torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    assert torch.cuda.get_device_capability()==(12,0)
    d=fit.annotation()
    expected=json.loads((fit.HERE/'cpu-admission.json').read_text())['weights_sha256']
    t0=float(os.environ['MMD_CODINO_GPU_T0'])
    # Reserve time for synchronization and receipt/assets, separate from
    # supervisor's absolute 600-s kill guard.
    due=t0+550
    tries=[]
    for p in ('gpu_fused','cpu_adam','cpu_adam_cpu_saved'):
        if time.monotonic()>=due-45:break
        torch.cuda.reset_peak_memory_stats()
        try:
            r=attempt(torch,out,p,due,expected,d)
        except torch.OutOfMemoryError as e:
            tries.append(dict(profile=p,status='OOM',error=str(e)[:900],**snap(torch)))
            fit.save(out/'attempts.json',tries)
            gc.collect();torch.cuda.empty_cache()
            continue
        except Exception as e:
            tries.append(dict(profile=p,status='ENGINEERING_STOP',error=repr(e)[:1200],**snap(torch)))
            fit.save(out/'attempts.json',tries)
            raise
        fit.save(out/'probe.json',r)
        return
    raise RuntimeError('full-model admission exhausted; no automatic freezing or resolution downgrade')
if __name__=='__main__':
    import fcntl
    assert os.getenv('MMD_CODINO_AUTH')==fit.REF and len(sys.argv)==3
    fd=int(sys.argv[2]); k=fit.ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
    assert os.path.samefile('/proc/self/fd/'+str(fd),k)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(fit.ROOT/'runs/research/astra-dense1400-20261217a'))
    from train_admission import gpu_snapshot
    gpu_snapshot()
    run(Path(sys.argv[1]),fd)
