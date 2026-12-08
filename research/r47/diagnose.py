"""R47 frozen-weight intervention export. CPU is default; no optimizer or Test1000 reads."""
from __future__ import annotations
import argparse, gc, hashlib, json, os, resource, shutil, statistics, sys, tempfile, threading, time
from pathlib import Path

MODES = ("actual", "off8", "off16", "off32", "biasfix")
CHECKPOINTS = {
    "Best79": ("best.pth", "0f271d57ebcec623ee73eb173cfd2bece4e149db4068676477512fe12d58d5f7"),
    "Final100": ("epoch100.pth", "e888d72ed1cb1cf7751d115a7648e0059b95c6fca63f933c7f52c10a8b0d45ed"),
}


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)); os.replace(tmp, path)


def updates(path):
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 200000)); lines = f.read().splitlines()[1:]
    result=[]
    for line in lines:
        try: result.append(json.loads(line))
        except (ValueError, UnicodeError): pass
    return result[-24:]


def memory():
    return {k:int(v.split()[0]) for k,v in
            (s.split(":",1) for s in Path("/proc/meminfo").read_text().splitlines())}


def digest_state(module):
    h=hashlib.sha256()
    for name,t in module.state_dict().items():
        t=t.detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def tree_max_abs(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b): raise AssertionError("Forward result dictionary keys differ")
        return max((tree_max_abs(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) != len(b): raise AssertionError("Forward result sequence lengths differ")
        return max((tree_max_abs(x, y) for x, y in zip(a, b)), default=0.0)
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.shape != b.shape: raise AssertionError("Forward tensor shapes differ")
        return float((a.detach().float()-b.detach().float()).abs().max().item()) if a.numel() else 0.0
    if a != b: raise AssertionError(f"Forward result leaf differs: {type(a)}")
    return 0.0


def biasfix_operator(mod, sampled, valid_sum):
    linear=torch.nn.functional.conv2d(sampled,mod.proj.weight,bias=None)
    return linear+mod.proj.bias.reshape(1,-1,1,1)*valid_sum


def biasfix_admission(mod):
    """Check effective-mask endpoints and exactly one mask on sampled values."""
    w=mod.proj.weight; sample=torch.ones((1,w.shape[1],1,1),device=w.device,dtype=w.dtype)
    zero=torch.zeros((1,1,1,1),device=w.device,dtype=w.dtype); one=torch.ones_like(zero)
    z=biasfix_operator(mod,torch.zeros_like(sample),zero); o=biasfix_operator(mod,sample,one)
    quarter=biasfix_operator(mod,sample*.4,one*.4)
    if not torch.equal(z,torch.zeros_like(z)): raise AssertionError("biasfix leaks bias at zero effective validity")
    if not torch.allclose(o,mod.proj(sample),rtol=1e-6,atol=1e-7): raise AssertionError("unit validity differs from native projection")
    if not torch.allclose(quarter,mod.proj(sample)*.4,rtol=1e-6,atol=1e-7): raise AssertionError("fractional validity was multiplied into the linear sample twice")
    return dict(zero_effective_mask_max_abs=float(z.abs().max().item()),unit_mask_native_max_abs=float((o-mod.proj(sample)).abs().max().item()),
                fractional_mask_single_application_max_abs=float((quarter-mod.proj(sample)*.4).abs().max().item()),
                equation="W*sum(w*v*f)+b*sum(w*v)")


def stat(t):
    t=t.detach().float().flatten(); q=torch.quantile(t,torch.tensor([0.,.05,.5,.95,1.],device=t.device))
    return dict(mean=t.mean().item(),std=t.std(unbiased=False).item(),quantiles=q.tolist(),
                zero_fraction=(t==0).float().mean().item(),rms=t.square().mean().sqrt().item())


def sampled_terms(mod, f_rgb, f_ir, valid):
    """Return exactly the native weighted samples and their weighted validity sum."""
    b,_,h,w=f_rgb.shape
    joint=torch.cat([mod.rgb_red(f_rgb),f_ir],1)
    off=torch.tanh(mod.offset(joint)).view(b,mod.points,2,h,w)*mod.limit
    weights=mod.weight(joint).softmax(1)
    yy,xx=torch.meshgrid(torch.arange(h,device=f_rgb.device),torch.arange(w,device=f_rgb.device),indexing="ij")
    base=torch.stack([xx,yy],-1).float()
    sampled=torch.zeros_like(f_ir); valid_sum=torch.zeros((b,1,h,w),device=f_rgb.device,dtype=f_ir.dtype)
    grids=[]; validity=[]
    for k in range(mod.points):
        pos=base[None]+off[:,k].permute(0,2,3,1)
        grid=torch.stack([2*pos[...,0]/max(w-1,1)-1,2*pos[...,1]/max(h-1,1)-1],-1)
        v=F.grid_sample(valid.to(f_ir.dtype),grid,mode="bilinear",padding_mode="zeros",align_corners=True)
        feature=F.grid_sample(f_ir,grid,mode="bilinear",padding_mode="zeros",align_corners=True)
        sampled=sampled+weights[:,k:k+1]*v*feature
        valid_sum=valid_sum+weights[:,k:k+1]*v
        grids.append(grid); validity.append(v)
    return joint,off,weights,sampled,valid_sum,grids,validity


def main(a):
    if not sys.platform.startswith("linux"): raise RuntimeError("Detector inference must run on Tianxuan Linux")
    if a.device=="cpu" and os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU mode requires CUDA_VISIBLE_DEVICES empty")
    cpu_threads=int(os.environ.get("R47_CPU_THREADS","2"))
    affinity=sorted(os.sched_getaffinity(0))
    if a.device=="cpu" and not 1<=cpu_threads<=4:
        raise RuntimeError("R47_CPU_THREADS must be in 1..4")
    if a.device=="cpu":
        for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS"):
            os.environ[key]=str(cpu_threads)
    root=a.root.resolve(strict=True); sys.path.insert(0,str(root)); os.chdir(root)
    out=a.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    started=time.monotonic(); logfile=Path("/mnt/mmdtraining/r45-large-1616-01/formal/updates.jsonl")
    before=updates(logfile); base=statistics.median([v["seconds_since_previous_update"] for v in before[-16:]])
    baseline_step=before[-1]["step"]
    save(out/"baseline.json",dict(median_seconds=base,memory_kib=memory(),load=os.getloadavg(),
        affinity=sorted(os.sched_getaffinity(0)),r45_step=baseline_step,device=a.device))
    if memory()["MemAvailable"]<4*1024**2: raise RuntimeError("Insufficient initial memory")
    stop=threading.Event()
    budget=a.budget_minutes*60 if a.budget_minutes else (1800 if a.selection=="fixed8" else 21600)
    def watch():
        while not stop.wait(5):
            recent=updates(logfile); during=[r for r in recent if r["step"]>baseline_step]; mem=memory()
            rss=int(Path("/proc/self/status").read_text().split("VmRSS:")[1].split()[0])
            row=dict(elapsed=time.monotonic()-started,memory_available_kib=mem["MemAvailable"],rss_kib=rss,load=os.getloadavg(),
                     r45=[dict(step=r["step"],seconds=r["seconds_since_previous_update"]) for r in during])
            with (out/"resources.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
            reason=None
            if mem["MemAvailable"]<3*1024**2 or rss>4*1024**2:reason="memory_guard"
            if len(during)>=5 and all(r["seconds_since_previous_update"]>base*1.25 for r in during[-5:]):reason="r45_five_updates_over_125pct"
            if time.monotonic()-started>budget:reason="stage_wall_budget"
            if reason:save(out/"stopped.json",dict(reason=reason,**row));os._exit(75)
    threading.Thread(target=watch,daemon=True).start()
    global torch,F
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(cpu_threads); torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    device=torch.device(a.device)
    if a.device=="cpu": assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
    else: assert torch.cuda.is_available()
    save(out/"isolation.json",dict(pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),
        configured_cpu_threads=cpu_threads,torch_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),device=str(device),
        torch_version=torch.__version__,numeric_family_threads=cpu_threads,
        configured_parameter_dtype="float32; verified after YAML model construction",
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32,cudnn_benchmark=torch.backends.cudnn.benchmark,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),cuda_initialized=torch.cuda.is_initialized(),
        numeric_threads={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","NUMBA_NUM_THREADS")}))
    import r32_route2_export as E
    from PIL import Image
    from copy import deepcopy
    incoming=root/"runs/ops/r38-round8-production/incoming"
    archive=root/"runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035.zip"
    for n in ("dfine_rgbir.py","deimv2_rgbir_model.py","train_deimv2_rgbir.py"):E.checked(E.FROZEN/n,E.FILES[n])
    names=E.h600_names()
    if a.selection=="fixed8": selected=names[::75]
    else: selected=names
    assert len(selected)==(8 if a.selection=="fixed8" else 600)
    input_identities={name:{"rgb_path":str(Path("datasets/Train2000/visible")/name),
        "rgb_sha256":E.sha(root/"datasets/Train2000/visible"/name),
        "ir_path":str(Path("datasets/Train2000/infrared")/name),
        "ir_sha256":E.sha(root/"datasets/Train2000/infrared"/name)} for name in selected}
    roles=[a.role] if a.role!="both" else ["Final100","Best79"]
    modes=[x.strip() for x in a.modes.split(",") if x.strip()]
    if not modes or len(set(modes))!=len(modes) or not set(modes)<=set(MODES):raise ValueError("Unknown/duplicate mode")
    if "biasfix" in modes: pass
    cache_root=a.cache_dir.resolve() if a.cache_dir else None
    cfgpath=E.checked(root/"research/round8/sources/effective_config.yml","c5d86d5b1180c5e402c3174f955860bd9a10f32a27aaf9b8fee40810cb6023fa")
    with tempfile.TemporaryDirectory(prefix="r47-source-",dir="/dev/shm") as td:
        src=Path(td);E.extract_source("R7",archive,E.R7_ZIP,src)
        E.server_patch("R7",src,incoming/"block.py","engine/backbone/dinov3/layers/block.py","d8b1419414ead3f652dd35763005befb121e9cc374925876e81ded34d9f3f0fe")
        sys.path[:0]=[str(E.FROZEN),str(src)]
        import importlib.util
        if importlib.util.find_spec("faster_coco_eval") is None:
            import types,pycocotools.mask
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
            compat=types.ModuleType("faster_coco_eval");compat.__path__=[];compat.COCO=COCO;compat.COCOeval_faster=COCOeval;compat.init_as_pycocotools=lambda:None
            core=types.ModuleType("faster_coco_eval.core");core.__path__=[];core.mask=pycocotools.mask
            sys.modules.update({"faster_coco_eval":compat,"faster_coco_eval.core":core,"faster_coco_eval.core.mask":pycocotools.mask})
            save(out/"import_compat.json",dict(compat="existing pycocotools symbols for unused eager imports",evaluator_instantiated=False,installs=0))
        import deimv2_rgbir_model
        from engine.core import YAMLConfig
        from engine.data.transforms import Compose
        import torchvision
        if torchvision.__version__.split("+")[0]=="0.22.1":
            from r12_deim_transforms import install
            install()
        cfg=YAMLConfig(str(cfgpath));cfg.tuning=cfg.resume=None;model=cfg.model.to(device).eval()
        parameter_dtype=next(model.parameters()).dtype
        if parameter_dtype!=torch.float32:raise AssertionError(f"R47 requires FP32 checkpoint/model parameters, got {parameter_dtype}")
        assert model.ir_mode=="fuse" and cfg.yaml_cfg["DEIMRGBIR"]["max_shift_px"]==80
        transform=Compose(deepcopy(cfg.yaml_cfg["val_dataloader"]["dataset"]["transforms"]["ops"]))
        def tensor(name):
            with Image.open(root/"datasets/Train2000/visible"/name) as im:rgb=im.convert("RGB")
            with Image.open(root/"datasets/Train2000/infrared"/name) as im:ir=im.convert("RGB")
            x,_,_=transform(rgb,{"ir":ir},None)
            return x.as_subclass(torch.Tensor).unsqueeze(0).to(device),rgb.size
        def cache_key(role,backbone_sha,name):
            return hashlib.sha256(json.dumps(dict(role=role,backbone_sha=backbone_sha,name=name,
                rgb_sha=input_identities[name]["rgb_sha256"],ir_sha=input_identities[name]["ir_sha256"],
                transform_sha=E.sha(cfgpath),archive_sha=E.R7_ZIP,device=a.device,torch_version=torch.__version__,
                numeric_threads=cpu_threads,dtype=str(next(model.backbone.parameters()).dtype)),sort_keys=True).encode()).hexdigest()
        for role in roles:
            filename,ckhash=CHECKPOINTS[role];cp=E.checked(incoming/filename,ckhash)
            ck=torch.load(cp,map_location=device,weights_only=False);model.load_state_dict(ck["ema"]["module"],strict=True);del ck;gc.collect()
            backbone_sha=digest_state(model.backbone)
            rolecache=cache_root/role/(a.device+"-threads"+str(cpu_threads))/backbone_sha if cache_root else None
            if rolecache:rolecache.mkdir(parents=True,exist_ok=True)
            rows={m:{} for m in modes};diagnostics={m:[] for m in modes};timings={m:[] for m in modes}
            candidate_path=out/(role+"-candidates.json");diagnostic_path=out/(role+"-diagnostics.json");timing_path=out/(role+"-timings.json")
            journals={m:(out/(role+"-"+m+"-rows.jsonl"),out/(role+"-"+m+"-diagnostics.jsonl"),out/(role+"-"+m+"-timings.jsonl")) for m in modes}
            for trio in journals.values():
                for journal in trio: journal.write_text("")
            input_record=dict(selection=a.selection,selected=selected,manifest_sha256=E.HOLDOUT,
                script_sha256=E.sha(__file__),archive_sha256=E.R7_ZIP,checkpoint=role,checkpoint_sha256=ckhash,
                backbone_sha256=backbone_sha,device=a.device,modes=modes,cache_dir=str(rolecache) if rolecache else None,
                cache_reused=bool(rolecache),parameter_dtype=str(parameter_dtype),scores_use_fixed_pool=True,
                samples=[dict(name=name,**input_identities[name]) for name in selected],
                source_hashes={"r32_route2_export.py":E.sha(root/"r32_route2_export.py"),
                    **{f"tools/route2_frozen/{n}":E.sha(E.FROZEN/n) for n in
                       ("dfine_rgbir.py","deimv2_rgbir_model.py","train_deimv2_rgbir.py")},
                    "effective_config.yml":E.sha(cfgpath),"diagnose.py":E.sha(__file__)})
            save(out/(role+"-inputs.json"),input_record);save(out/"inputs.json",input_record)
            if "biasfix" in modes:
                with torch.inference_mode():
                    bias_receipts=[biasfix_admission(mod) for mod in model.fusion.fuse]
                save(out/(role+"-biasfix-admission.json"),dict(checkpoint=role,checkpoint_sha256=ckhash,scales=bias_receipts))
            for index,name in enumerate(selected):
                x,size=tensor(name); key=cache_key(role,backbone_sha,name)
                cpfeat=rolecache/(hashlib.sha256(name.encode()).hexdigest()+".pt") if rolecache else None
                cache_state="disabled"; feats=None;backbone_seconds=0.0
                if cpfeat and cpfeat.exists():
                    data=torch.load(cpfeat,map_location="cpu",weights_only=False)
                    if data.get("key")!=key:raise ValueError("RGB feature cache key mismatch")
                    feats=[f.to(device) for f in data["features"]];cache_state="hit"
                else:
                    tb=time.monotonic()
                    with torch.inference_mode():feats=model.backbone((x[:,:3]-model.mean)/model.std)
                    backbone_seconds=time.monotonic()-tb
                    if cpfeat:
                        needed=sum(t.numel()*t.element_size() for t in feats)
                        free=shutil.disk_usage(rolecache).free
                        remaining=len(selected)-index
                        if free < needed*remaining*1.12:
                            raise RuntimeError(f"RGB cache disk guard: need about {needed*remaining} bytes, free {free}; rerun with --no-cache to recompute backbone per arm")
                        tmp=cpfeat.with_suffix(".pt.tmp");torch.save({"key":key,"features":[f.detach().cpu().contiguous() for f in feats]},tmp);os.replace(tmp,cpfeat);cache_state="written"
                        with (out/"feature-cache-manifest.jsonl").open("a") as mf:
                            mf.write(json.dumps(dict(path=str(cpfeat),key=key,bytes=cpfeat.stat().st_size,role=role,image=name,
                                checkpoint_sha256=ckhash,backbone_sha256=backbone_sha,device=a.device,torch_threads=cpu_threads))+'\n')
                native_raw=None;native_fused=None
                if index==0:
                    with torch.inference_mode():
                        native_raw=model(x)
                        native_fused=model.fusion(feats,x[:,3:])
                        native_head=model.decoder(model.encoder(native_fused))
                feature_nbytes=sum(f.numel()*f.element_size() for f in feats)
                for mode in modes:
                    captures=[];handles=[];correctness={"mode":mode,"checked":False}
                    original_scales={};
                    collect_stats=(a.selection=="fixed8" or index==0)
                    def make_hook(scale,mod):
                        stride=8*(2**scale)
                        def hook(module,inp,out_tensor):
                            f_rgb,f_ir,valid=inp
                            original_scales[scale]=out_tensor
                            need_terms=(mode=="biasfix" or collect_stats)
                            if not need_terms:
                                if mode==f"off{stride}":return f_rgb
                                return out_tensor
                            joint,off,wgt,sampled,vsum,grids,validity=sampled_terms(module,f_rgb,f_ir,valid)
                            if collect_stats:
                                points=[];h,w=f_rgb.shape[-2:]
                                for k in range(module.points):
                                    points.append(dict(point=k,dx_input_px=stat(off[:,k,0]*stride),dy_input_px=stat(off[:,k,1]*stride),
                                        boundary_fraction=(off[:,k].abs()/max(module.limit,1e-12)>=.95).float().mean().item(),
                                        in_bounds=((grids[k].abs()<=1).all(-1)).float().mean().item(),sampled_validity=stat(validity[k]),weight=stat(wgt[:,k])))
                                row=dict(stride=stride,points=points,gate=stat(module.gate(joint).sigmoid()),rgb=stat(f_rgb),
                                    residual=stat(out_tensor-f_rgb),residual_rgb_l2_ratio=((out_tensor-f_rgb).norm()/f_rgb.norm().clamp_min(1e-12)).item(),
                                    projection_bias=stat(module.proj.bias),effective_validity=stat(vsum),
                                    gated_bias_residual_l2_ratio=((module.proj.bias[None,:,None,None]*module.gate(joint).sigmoid()).norm()/(out_tensor-f_rgb).norm().clamp_min(1e-12)).item())
                                captures.append(row)
                            if mode==f"off{stride}":
                                correctness.update(intervention="return_rgb")
                                return f_rgb
                            if mode=="biasfix":
                                corrected=biasfix_operator(module,sampled,vsum)
                                reference=module.proj(sampled)-module.proj.bias.reshape(1,-1,1,1)+module.proj.bias.reshape(1,-1,1,1)*vsum
                                if not torch.allclose(corrected,reference,rtol=2e-5,atol=2e-6):raise AssertionError("biasfix algebra check failed")
                                gate=module.gate(joint).sigmoid()
                                result=f_rgb+corrected*gate
                                native_adjusted=out_tensor-module.proj.bias.reshape(1,-1,1,1)*(1-vsum)*gate
                                algebra_diff=float((result-native_adjusted).abs().max().item())
                                if not torch.allclose(result,native_adjusted,rtol=2e-5,atol=2e-6):raise AssertionError("biasfix does not equal native projection minus invalid-area bias")
                                correctness.update(intervention="W*sum(w*v*f)+b*sum(w*v)",algebra_max_abs=max(float((corrected-reference).abs().max().item()),algebra_diff))
                                return result
                            return out_tensor
                        return hook
                    for scale,mod in enumerate(model.fusion.fuse):
                        stride=8*(2**scale)
                        if (index==0 or mode=="biasfix" or (mode.startswith("off") and stride==int(mode[3:]))):
                            handles.append(mod.register_forward_hook(make_hook(scale,mod)))
                    t0=time.monotonic()
                    try:
                        with torch.inference_mode():
                            fused=model.fusion(feats,x[:,3:]);raw=model.decoder(model.encoder(fused))
                            post=cfg.postprocessor(raw,torch.tensor([[float(size[0]),float(size[1])]],device=device))[0]
                            native=E.native_rows(post["labels"].tolist(),post["boxes"].tolist(),post["scores"].tolist(),*size)
                    finally:
                        for hnd in handles:hnd.remove()
                    elapsed=time.monotonic()-t0;E.rows_ok(native)
                    if index==0:
                        tolerance=1e-6 if a.device=="cpu" else 5e-4
                        if mode=="actual":
                            native_to_fused=tree_max_abs(native_raw,native_head)
                            instrumented_diff=tree_max_abs(native_head,raw)
                            if max(native_to_fused,instrumented_diff)>tolerance:
                                raise AssertionError(f"native/diagnostic forward mismatch: {native_to_fused}, {instrumented_diff}")
                            correctness.update(native_to_instrumented_max_abs=instrumented_diff,full_native_to_cached_feature_max_abs=native_to_fused,
                                tolerance=tolerance,checked=True)
                        if mode.startswith("off"):
                            target=int(mode[3:])
                            target_index={8:0,16:1,32:2}[target]
                            diffs=[]
                            for scale,output_tensor in enumerate(fused):
                                expected=feats[scale] if scale==target_index else original_scales[scale]
                                diffs.append(float((output_tensor-expected).abs().max().item()))
                            correctness.update(intervention_scale_output_diffs=diffs,checked=max(diffs,default=0.0)<=tolerance,tolerance=tolerance)
                            if not correctness["checked"]:raise AssertionError("off-scale bypass changed an unaffected scale")
                        if mode=="biasfix":
                            correctness.update(biasfix_admission=bias_receipts,checked=True)
                        correctness["captured_scales"]=sorted(8*(2**s) for s in original_scales)
                    candidate_record={Path(name).stem:native};diag_record=dict(image=name,mode=mode,scales=captures,correctness=correctness)
                    time_record=dict(image=name,mode=mode,seconds=elapsed,backbone_seconds=backbone_seconds,
                        rgb_feature_cache=cache_state,feature_cache_bytes=feature_nbytes)
                    rows[mode].update(candidate_record);diagnostics[mode].append(diag_record);timings[mode].append(time_record)
                    for journal,record in zip(journals[mode],(candidate_record,diag_record,time_record)):
                        with journal.open("a") as jf:jf.write(json.dumps(record,allow_nan=False)+"\n")
                    print(role,name,mode,round(elapsed,3),cache_state,flush=True)
                del x,feats;gc.collect()
            save(candidate_path,rows);save(diagnostic_path,diagnostics);save(timing_path,timings)
            if model.training or any(p.grad is not None for p in model.parameters()):
                raise AssertionError("Model left eval/inference-only state")
            save(out/(role+"-complete.json"),dict(role=role,checkpoint_sha256=ckhash,backbone_sha256=backbone_sha,
                selected=len(selected),modes=modes,mode_rows={m:len(rows[m]) for m in modes},
                model_eval=True,optimizer_steps=0,parameter_gradients_present=False,exit_code=0))
    stop.set();after=updates(logfile)
    save(out/"complete.json",dict(exit_code=0,seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cuda_initialized=torch.cuda.is_initialized(),roles=roles,selection=a.selection,modes=modes,r45_before_step=baseline_step,r45_after=after,
        baseline_median_seconds=base,r45_during_median_seconds=statistics.median([r["seconds_since_previous_update"] for r in after if r["step"]>baseline_step]) if any(r["step"]>baseline_step for r in after) else None,memory_kib=memory()))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--selection",choices=("fixed8","h600"),default="fixed8")
    ap.add_argument("--role",choices=("Final100","Best79","both"),default="Final100")
    ap.add_argument("--modes",default=",".join(MODES));ap.add_argument("--cache-dir",type=Path)
    ap.add_argument("--device",choices=("cpu","cuda"),default="cpu");ap.add_argument("--budget-minutes",type=int,default=0)
    main(ap.parse_args())
