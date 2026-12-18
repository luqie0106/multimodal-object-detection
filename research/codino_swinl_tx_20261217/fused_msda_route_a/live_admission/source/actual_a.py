"""Prepared real frozen-transfer CUDA qualification, never a training campaign."""
import json,os,sys,time,statistics
from pathlib import Path
import fit,freeze
from feed import loader
from release_a import gpu_authorization

def snap(torch):
    return dict(peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
                current_allocated=torch.cuda.memory_allocated(),current_reserved=torch.cuda.memory_reserved())

def run(out):
    raise RuntimeError('GPU route intentionally locked pending separate owner approval')

def prepared_gpu_probe(out):
    import cv2,torch
    from ops_bridge import CALLS
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()==(12,0)
    torch.set_num_threads(1);cv2.setNumThreads(1)
    torch.manual_seed(fit.S)
    rows=[x for x in fit.annotation() if x[0]['width']==1920 and x[0]['height']==1080][:12]
    assert len(rows)==12
    cpu=json.loads((fit.HERE.parent/'v4-frozen/frozen-cpu.json').read_text())
    model,ident=freeze.build(cpu['official']['weights_sha256'])
    model.cuda()
    model.train()
    model.data_preprocessor._non_blocking=True
    frozen=freeze.signature(model)
    pp=freeze.opt_groups(model)
    opt=torch.optim.AdamW(pp,lr=1e-5,betas=(.9,.999),weight_decay=.0001,fused=True)
    assert not opt.state
    fixes=fit.safe_loss(model,torch,'cuda')
    hung=freeze.install_precision_checks('cuda')
    due=float(os.environ['MMD_CODINO_GPU_T0'])+329
    from fused_msda import COUNTS
    from ops_bridge import CALLS
    history=[]
    back_modes=[]
    encoder_calls=[]
    actual_recomputed_regions=[]
    stems=[]
    handles=[]
    def bk_hook(_m,_a,o):
        t=list(freeze.tensor_leaves(o))
        assert t and all(not v.requires_grad and v.grad_fn is None and v.device.type=='cuda' for v in t)
        back_modes.append([dict(dtype=str(v.dtype),shape=list(v.shape),bytes=v.numel()*v.element_size()) for v in t])
    handles.append(model.backbone.register_forward_hook(bk_hook))
    def encoder_probe(_m,_a):
        a=(torch.is_autocast_enabled('cuda'),str(torch.get_autocast_dtype('cuda')))
        assert a==(True,'torch.bfloat16'),a
        encoder_calls.append(a)
    for l in model.query_head.transformer.encoder.layers:
        l._mmd_cpu_region_trace=actual_recomputed_regions
        handles.append(l.register_forward_pre_hook(encoder_probe))
    stem=next(x for x in model.backbone.modules() if isinstance(x,torch.nn.Conv2d))
    def stem_probe(_m,_a,z):
        assert z.dtype==torch.bfloat16 and not z.requires_grad
        stems.append(str(z.dtype))
    handles.append(stem.register_forward_hook(stem_probe))
    it=iter(loader(rows))
    params=dict(model.named_parameters())
    torch.cuda.reset_peak_memory_stats()
    baseline_on_device=snap(torch)
    for unit in range(6):
        if unit>=2 and due-time.monotonic()<max(5.,1.15*max(h['elapsed'] for h in history[-2:])):
            break
        steps=[]
        opt.zero_grad(set_to_none=True)
        start=time.monotonic()
        for micro in range(2):
            if time.monotonic()>=due:raise TimeoutError('no complete 2-update GPU proof within the bound')
            f0=COUNTS['fused_forward'];b0=COUNTS['fused_backward'];c0=CALLS['msda']
            enc0=len(encoder_calls)
            rec0=len(actual_recomputed_regions)
            raw=next(it)
            assert raw[3]['img_id']==rows[unit*2+micro][0]['id'] and raw[3]['flip']==bool(micro)
            pack=fit.native_pack(model,raw,pin=True)
            del raw
            if unit==5 and micro==1:del it  # reap both workers once the last microbatch is consumed
            loss,parts=fit.loss_parts(model,pack,torch,'cuda')
            assert len(encoder_calls)-enc0==6
            before_backward=snap(torch)
            (loss/2).backward()
            assert actual_recomputed_regions[rec0:]==[(True,'torch.bfloat16')]*12
            # The patched layer.forward is used by original MMCV module call;
            # native torch checkpoint invokes the region internally in backward.
            torch.cuda.synchronize()
            nf=COUNTS['fused_forward']-f0; nb=COUNTS['fused_backward']-b0
            assert nf==CALLS['msda']-c0>=24 and 0<nb<=nf and not COUNTS['cpu_reference'],(nf,nb,COUNTS)
            freeze.check_immutable(model,frozen)
            steps.append(dict(image=pack['data_samples'][0].img_id,loss=float(loss.detach()),loss_parts=len(parts),
                              shape=list(pack['inputs'].shape),before_backward=before_backward,native_fused_forward=nf,
                              native_fused_backward=nb,**snap(torch)))
            del loss,parts,pack
        gradients=freeze.group_grad(model)
        before={}
        for label,d in gradients.items():
            p=params[d['witness_param']]
            a=p.grad.detach().abs().reshape(-1).argmax()
            before[label]=(p,a.reshape(1),p.detach().reshape(-1).gather(0,a.reshape(1)))
        gn=torch.nn.utils.clip_grad_norm_(pp,.1,error_if_nonfinite=True)
        assert torch.isfinite(gn) and gn>0.
        opt.step()
        torch.cuda.synchronize()
        freeze.check_immutable(model,frozen)
        assert bool(torch.stack([p.detach().reshape(-1).gather(0,i).ne(old).all() for p,i,old in before.values()]).all())
        state=sum(t.numel()*t.element_size() for s in opt.state.values() for t in s.values() if torch.is_tensor(t))
        history.append(dict(update=unit+1,phase='warmup' if unit<2 else 'measured',elapsed=time.monotonic()-start,grad_norm=float(gn),
                            updated_components=gradients,steps=steps,gpu_optimizer_state_bytes=state,**snap(torch)))
        fit.save(out/'steps.json',history)
        if torch.cuda.max_memory_reserved()>int(7.35*(1<<30)):
            raise torch.OutOfMemoryError('peak reserved > inherited 7.35GiB ceiling')
    opt.zero_grad(set_to_none=True)
    assert all(x.grad is None for x in pp)
    assert len(history)>=2
    n=len(history)
    assert hung and len(back_modes)==len(stems)==2*n and len(encoder_calls)==12*n and len(actual_recomputed_regions)==24*n
    assert all(CALLS[k]>0 for k in ('msda','roi_align','nms','sigmoid_focal_loss_forward','sigmoid_focal_loss_backward'))
    for h in handles:h.remove()
    warm=[h['elapsed'] for h in history if h['phase']=='warmup']
    measured=[h['elapsed'] for h in history if h['phase']=='measured']
    sec=statistics.median(measured) if measured else None
    proof=dict(outcome='ADMITTED_NOT_LONG_TRAIN' if len(measured)==4 else 'A_BENCHMARK_INCOMPLETE',profile='frozen_swin_fp32_storage_bf16_amp_native_fused_msda',
        source=ident,updates=n,warmup_update_seconds=warm,measured_update_seconds=measured,
        microbatch=1,accumulation=2,seconds_per_update=sec,images_per_second=2/sec if sec else None,
        static_recommended_gpu_seconds_per_epoch=700*sec if sec else None,
        fp32_loss_paths=fixes,hungarian_calls=len(hung),amp='BF16 CUDA; no GradScaler',
        immutable_backbone=True,frozen_output_evidence=back_modes,encoder_regions_autocast='torch.bfloat16',
        memory_plan=freeze.sizes(model),loaded_baseline=baseline_on_device,optimizer_state_bytes=state,operators=dict(CALLS),**snap(torch))
    from fused_msda import COUNTS
    assert COUNTS['fused_forward']==CALLS['msda']>=48*n and 0<COUNTS['fused_backward']<=COUNTS['fused_forward'],(COUNTS,n)
    assert not COUNTS['cpu_reference']
    proof['msda_native_dispatch']=dict(COUNTS)
    fit.save(out/'probe.json',proof)

if __name__=='__main__':
    from isolate_a import lease,gpu_snapshot
    assert os.getenv('MMD_CODINO_DISTINCT_GPU_APPROVAL')==gpu_authorization() and len(sys.argv)==2
    lease()
    assert not gpu_snapshot()['compute_apps'],'CUDA context still active before probe'
    from parity_a import run as true_parity
    from fused_msda import COUNTS
    from ops_bridge import CALLS
    out=Path(sys.argv[1])
    true_parity(out)
    # Seal and clear counters, then insist actual model runs the exact CUDA
    # binary, not the reference path used by the isolated parity comparator.
    COUNTS.clear();CALLS.clear()
    prepared_gpu_probe(out)
