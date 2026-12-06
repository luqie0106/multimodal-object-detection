"""Bounded Linux CPU-only R46 autopsy. No optimizer steps or Test reads.

Run under launch.sh. Only bounded source extraction stays in /dev/shm.
The watchdog terminates only this process if R45 slows or memory is low.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import sys
import tempfile
import threading
import time


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def updates(path):
    # Read only the bounded tail; training file is append-only.
    with path.open('rb') as f:
        f.seek(max(0, path.stat().st_size - 200000))
        lines = f.read().splitlines()[1:]
    result = []
    for line in lines:
        try:
            result.append(json.loads(line))
        except (ValueError, UnicodeError):
            pass
    return result[-24:]


def memory():
    return {k: int(v.split()[0]) for k, v in
            (s.split(':', 1) for s in Path('/proc/meminfo').read_text().splitlines())}


def main(a):
    assert sys.platform.startswith('linux') and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert set(os.sched_getaffinity(0)) == {6, 7}
    root = a.root.resolve()
    sys.path.insert(0, str(root))
    os.chdir(root)
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    logfile = Path('/mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl')
    before = updates(logfile)
    base = statistics.median([v['seconds_since_previous_update'] for v in before[-16:]])
    baseline_step = before[-1]['step']
    save(out/'baseline.json', dict(updates=before, median_seconds=base, memory_kib=memory(),
                                 load=os.getloadavg(), affinity=sorted(os.sched_getaffinity(0)),
                                 cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES']))
    if memory()['MemAvailable'] < 4*1024**2:
        raise RuntimeError('Insufficient initial memory')
    stop = threading.Event()
    def watch():
        while not stop.wait(5):
            recent = updates(logfile)
            during = [r for r in recent if r['step'] > baseline_step]
            mem = memory()
            rss = int(Path('/proc/self/status').read_text().split('VmRSS:')[1].split()[0])
            row = dict(elapsed=time.monotonic()-start, memory_available_kib=mem['MemAvailable'],
                       rss_kib=rss, load=os.getloadavg(), r45=[dict(step=r['step'], seconds=r['seconds_since_previous_update']) for r in during])
            with (out/'resources.jsonl').open('a') as f:
                f.write(json.dumps(row)+'\n')
            reason = None
            if mem['MemAvailable'] < 3*1024**2 or rss > 4*1024**2:
                reason = 'memory_guard'
            if len(during)>=5 and all(r['seconds_since_previous_update'] > base*1.25 for r in during[-5:]):
                reason = 'r45_five_updates_over_125pct'
            if time.monotonic()-start > 1800:
                reason = '30_minute_budget'
            if reason:
                save(out/'stopped.json', dict(reason=reason, **row))
                os._exit(75)
    threading.Thread(target=watch, daemon=True).start()
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
    save(out/'isolation.json',dict(pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),
        nice=os.getpriority(os.PRIO_PROCESS,0),torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
        cuda_available=torch.cuda.is_available(),cuda_initialized=torch.cuda.is_initialized(),
        threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS')}))
    import r32_route2_export as E
    import r15_score as P
    from PIL import Image
    from copy import deepcopy
    incoming = root/'runs/ops/r38-round8-production/incoming'
    archive = root/'runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035.zip'
    for n in ('dfine_rgbir.py', 'deimv2_rgbir_model.py', 'train_deimv2_rgbir.py'):
        E.checked(E.FROZEN/n, E.FILES[n])
    names = E.h600_names()
    # Fixed evenly spaced manifest ordinals, chosen before inspecting output.
    selected = names[::75][a.start_index:a.start_index+a.images]
    assert 1 <= a.images <= 8 and len(selected)==a.images
    save(out/'inputs.json', dict(selected=selected, manifest_sha256=E.HOLDOUT,
        script_sha256=E.sha(__file__), archive_sha256=E.R7_ZIP, threads=2,
        modes=['actual','prev','off8','off16','off32'], zero_control='reuse historical Round8',
        samples=[dict(name=n, rgb_sha256=E.sha(root/'datasets/Train2000/visible'/n),
                      ir_sha256=E.sha(root/'datasets/Train2000/infrared'/n)) for n in selected]))
    def stat(t):
        t=t.detach().float().flatten()
        q=torch.quantile(t,torch.tensor([0.,.05,.5,.95,1.]))
        return dict(mean=t.mean().item(), std=t.std(unbiased=False).item(),
                    quantiles=q.tolist(), zero_fraction=(t==0).float().mean().item(),
                    rms=t.square().mean().sqrt().item())
    with tempfile.TemporaryDirectory(prefix='r46-source-', dir='/dev/shm') as td:
        src=Path(td)
        E.extract_source('R7',archive,E.R7_ZIP,src)
        E.server_patch('R7',src,incoming/'block.py','engine/backbone/dinov3/layers/block.py',
                       'd8b1419414ead3f652dd35763005befb121e9cc374925876e81ded34d9f3f0fe')
        sys.path[:0]=[str(E.FROZEN),str(src)]
        # Eager upstream dataset/evaluator imports require faster_coco_eval.
        # The diagnostic never instantiates either. Alias its unused symbols to
        # the existing pycocotools, without installing or changing the environment.
        import importlib.util
        if importlib.util.find_spec('faster_coco_eval') is None:
            import types
            import pycocotools.mask
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
            compat=types.ModuleType('faster_coco_eval');compat.__path__=[]
            compat.COCO=COCO;compat.COCOeval_faster=COCOeval
            compat.init_as_pycocotools=lambda: None
            core=types.ModuleType('faster_coco_eval.core');core.__path__=[]
            core.mask=pycocotools.mask
            sys.modules.update({'faster_coco_eval':compat,'faster_coco_eval.core':core,
                                'faster_coco_eval.core.mask':pycocotools.mask})
            save(out/'import_compat.json', dict(faster_coco_eval='existing pycocotools alias for unused dataset/evaluator imports only',
                evaluator_instantiated=False, dependency_installs=0))
        import deimv2_rgbir_model
        from engine.core import YAMLConfig
        from engine.data.transforms import Compose
        import torchvision
        if torchvision.__version__.split('+')[0]=='0.22.1':
            from r12_deim_transforms import install
            install()
        cfgpath=E.checked(root/'research/round8/sources/effective_config.yml',
                          'c5d86d5b1180c5e402c3174f955860bd9a10f32a27aaf9b8fee40810cb6023fa')
        cfg=YAMLConfig(str(cfgpath));cfg.tuning=cfg.resume=None
        model=cfg.model.cpu().eval()
        assert model.ir_mode=='fuse' and cfg.yaml_cfg['DEIMRGBIR']['max_shift_px']==80
        initial={k:v.clone() for k,v in model.state_dict().items() if k.startswith('fusion.')}
        grouped=YAMLConfig.get_optim_params(cfg.yaml_cfg['optimizer'], model)
        param_names={id(p):n for n,p in model.named_parameters()}
        save(out/'optimizer_reconstruction.json',dict(
            limitation='Reconstructed by hash-bound original grouping code and ordered model; historical checkpoint has no parameter names',
            groups=[dict(names=[param_names[id(p)] for p in g['params']],
                settings={k:v for k,v in g.items() if k!='params'}) for g in grouped]))
        transform=Compose(deepcopy(cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops']))
        def tensor(name):
            with Image.open(root/'datasets/Train2000/visible'/name) as im: rgb=im.convert('RGB')
            with Image.open(root/'datasets/Train2000/infrared'/name) as im: ir=im.convert('RGB')
            x,_,_=transform(rgb,{'ir':ir},None)
            return x.as_subclass(torch.Tensor).unsqueeze(0),rgb.size
        results={}
        for role,filename,digest in (
            ('Best79','best.pth','0f271d57ebcec623ee73eb173cfd2bece4e149db4068676477512fe12d58d5f7'),
            ('Final100','epoch100.pth','e888d72ed1cb1cf7751d115a7648e0059b95c6fca63f933c7f52c10a8b0d45ed')):
            cp=E.checked(incoming/filename,digest)
            ck=torch.load(cp,map_location='cpu',weights_only=False)
            model.load_state_dict(ck['ema']['module'],strict=True)
            parameters={}
            for k,v in model.state_dict().items():
                if not k.startswith('fusion.'): continue
                parameters[k]=dict(shape=list(v.shape), **stat(v),
                    l2=v.float().norm().item(),
                    delta_from_constructor_l2=(v-initial[k]).float().norm().item(),
                    init_reference='exact constant' if any(s in k for s in ('.offset.', '.weight.', '.gate.', '.proj.')) and '.rgb_red.' not in k else 'new random constructor; NOT historical init')
            param_report=dict(checkpoint_sha256=digest, checkpoint_keys=list(ck),
                clocks={k:ck.get(k) for k in ('epoch','last_epoch')}, parameters=parameters,
                optimizer_groups=[{k:v for k,v in g.items() if k!='params'}|{'parameter_count':len(g['params'])} for g in ck.get('optimizer',{}).get('param_groups',[])],
                ema_updates=ck.get('ema',{}).get('updates'),
                live_ema_delta={k:(v-ck['model'][k]).float().norm().item() for k,v in model.state_dict().items() if k.startswith('fusion.') and 'model' in ck})
            if 'optimizer' in ck:
                optim=ck['optimizer'];assert len(optim['param_groups'])==len(grouped)
                audit={}
                for group,saved in zip(grouped,optim['param_groups']):
                    assert len(group['params'])==len(saved['params'])
                    for param,key in zip(group['params'],saved['params']):
                        name_=param_names[id(param)]
                        state=optim['state'].get(key,{})
                        if state:
                            assert state['exp_avg'].shape==param.shape
                        if name_.startswith('fusion.'):
                            audit[name_]=dict(lr=saved['lr'],weight_decay=saved['weight_decay'],
                                optimizer_step=float(state['step']) if state else None,
                                exp_avg_l2=state['exp_avg'].norm().item() if state else None,
                                exp_avg_sq_l2=state['exp_avg_sq'].norm().item() if state else None)
                param_report['ordered_optimizer_audit']=audit
            save(out/(role+'-parameters.json'),param_report)
            del ck;gc.collect()
            rows={}; diagnostics=[]; timings=[]
            with torch.inference_mode():
                for index,name in enumerate(selected):
                    x,size=tensor(name)
                    t=time.monotonic()
                    feats=model.backbone((x[:,:3]-model.mean)/model.std)
                    backbone_seconds=time.monotonic()-t
                    for mode in ('actual','prev','off8','off16','off32'):
                        ir=x[:,3:] if mode!='prev' else tensor(names[(names.index(name)-1)%600])[0][:,3:]
                        # Historical prev uses the preceding FULL H600 manifest image.
                        captures=[]; hooks=[]
                        for scale,m in enumerate(model.fusion.fuse):
                            def hook(mod,inp,res,scale=scale):
                                rgb,fir,valid=inp;b,_,h,w=rgb.shape
                                joint=torch.cat([mod.rgb_red(rgb),fir],1)
                                normalized=torch.tanh(mod.offset(joint)).view(b,mod.points,2,h,w)
                                off=normalized*mod.limit
                                weights=mod.weight(joint).softmax(1)
                                yy,xx=torch.meshgrid(torch.arange(h),torch.arange(w),indexing='ij')
                                base=torch.stack([xx,yy],-1).float();points=[]
                                for k in range(mod.points):
                                    pos=base[None]+off[:,k].permute(0,2,3,1)
                                    grid=torch.stack([2*pos[...,0]/max(w-1,1)-1,2*pos[...,1]/max(h-1,1)-1],-1)
                                    validity=F.grid_sample(valid,grid,align_corners=True)
                                    points.append(dict(point=k,dx_input_px=stat(off[:,k,0]*(8*2**scale)),
                                        dy_input_px=stat(off[:,k,1]*(8*2**scale)),
                                        bound_fraction_ge_095=(normalized[:,k].abs()>=.95).float().mean().item(),
                                        bound_fraction_ge_099=(normalized[:,k].abs()>=.99).float().mean().item(),
                                        in_bounds=((grid.abs()<=1).all(-1)).float().mean().item(),
                                        sampled_validity=stat(validity),weight=stat(weights[:,k])))
                                residual=res-rgb
                                captures.append(dict(stride=8*2**scale,points=points,
                                    injection_disabled=mode=='off'+str(8*2**scale),
                                    residual_measurement='module output before diagnostic bypass',
                                    gate=stat(mod.gate(joint).sigmoid()),rgb=stat(rgb),residual=stat(residual),
                                    residual_rgb_l2_ratio=(residual.norm()/rgb.norm().clamp_min(1e-12)).item(),
                                    gated_bias_residual_l2_ratio=(
                                        (mod.proj.bias[None,:,None,None]*mod.gate(joint).sigmoid()).norm()/residual.norm().clamp_min(1e-12)).item(),
                                    point_pair_mean_distance_input_px=[
                                        ((off[:,j]-off[:,k]).square().sum(1).sqrt().mean()*(8*2**scale)).item()
                                        for j in range(mod.points) for k in range(j)],
                                    projection_bias=stat(mod.proj.bias)))
                                if mode=='off'+str(8*2**scale): return rgb
                            hooks.append(m.register_forward_hook(hook))
                        t=time.monotonic()
                        try:
                            fused=model.fusion(feats,ir)
                            raw=model.decoder(model.encoder(fused))
                            post=cfg.postprocessor(raw,torch.tensor([[float(size[0]),float(size[1])]]))[0]
                            native=E.native_rows(post['labels'].tolist(),post['boxes'].tolist(),post['scores'].tolist(),*size)
                        finally:
                            for h in hooks:h.remove()
                        elapsed=time.monotonic()-t
                        E.rows_ok(native)
                        rows.setdefault(mode,{})[Path(name).stem]=native
                        diagnostics.append(dict(image=name,mode=mode,scales=captures))
                        timings.append(dict(image=name,mode=mode,seconds=elapsed,backbone_seconds=backbone_seconds))
                        save(out/(role+'-timings.json'),timings)
                        save(out/(role+'-diagnostics.json'),diagnostics)
                        save(out/(role+'-candidates.json'),rows)
                        print(role,name,mode,round(elapsed,3),flush=True)
                    del x,feats,raw,fused;gc.collect()
            results[role]=dict(timings=timings,checkpoint_sha256=digest)
    stop.set()
    after=updates(logfile)
    save(out/'complete.json',dict(exit_code=0,seconds=time.monotonic()-start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cuda_initialized=torch.cuda.is_initialized(),results=results,r45_before_step=baseline_step,
        r45_after=after,baseline_median_seconds=base,
        r45_during_median_seconds=statistics.median([r['seconds_since_previous_update'] for r in after if r['step']>baseline_step]) if after[-1]['step']>baseline_step else None,
        memory_kib=memory()))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--images',type=int,default=2)
    ap.add_argument('--start-index',type=int,default=0)
    main(ap.parse_args())
