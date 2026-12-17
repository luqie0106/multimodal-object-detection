"""HPR-DC real C3 admission, paired 700-step update and sealed H600 export."""
import argparse, copy, gzip, hashlib, json, math, os, resource, time
from pathlib import Path, PureWindowsPath
import sys
import torch
from research import rpsb_detect_admission as p
from research.rpsb.preflight import install_unused_evaluator_alias, verify_and_copy_source
from . import hpr_dc as h
from .contract import in_authorized_service

MOTHER="cb8e887c7579c86ac440701591efd98abe182de867f286fae692eb06d43841be"
CFG="68892c5af15958de287252dfae6845eb48c1eb3f60e7e6d2e96edc3f92d1ed99"
TRAIN="c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694"
PIN="cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e"
SEED, STEPS, RESERVED=20261217,700,int(6.6*2**30)
ROOT=Path.cwd().resolve()

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def cpu():
    s=[resource.getrusage(k) for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return sum(x.ru_utime+x.ru_stime for x in s)

def save(path, x):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def read(f):return json.loads(f.read_text())

def enter(out,dev):
    for file,sha in [(p.CHECKPOINT_REL,MOTHER),(p.CONFIG_REL,CFG),(Path("runs/data/mmd-r11-coco/train.json"),TRAIN),
                     (p.SOURCE_ARCHIVE_REL,PIN)]:
        need(p.sha256(ROOT/file)==sha,f"sealed C3 input differs: {file.name}")
    staged=verify_and_copy_source(ROOT,ROOT/p.SOURCE_REL,ROOT/p.SOURCE_ARCHIVE_REL,out)
    sys.path.insert(0,str(staged))
    install_unused_evaluator_alias(out)
    from engine.core import YAMLConfig
    import r12_deim_transforms
    r12_deim_transforms.install()
    path=ROOT/p.CONFIG_REL
    config=read(path)
    need(config["num_classes"]==12 and config["eval_spatial_size"]==[1024,1024],"original C3 receipt differs")
    for field in ("train_dataloader","val_dataloader"):
        v=config[field]["dataset"]
        for k in ("img_folder","ann_file"):
            v[k]=str(p.project_path(v[k],ROOT))
    config["DINOv3STAs"]["weights_path"]=None  # strict complete EMA load immediately below
    cfg=YAMLConfig(str(path))
    cfg.yaml_cfg=copy.deepcopy(config)
    for key in cfg.__dict__:
        if not key.startswith("_") and key in config:setattr(cfg,key,copy.deepcopy(config[key]))
    cfg.tuning=cfg.resume=None
    native=cfg.model
    ck=torch.load(ROOT/p.CHECKPOINT_REL,map_location="cpu",weights_only=False)
    native.load_state_dict(ck["ema"]["module"],strict=True)
    del ck
    need(native.decoder.num_queries==300 and native.decoder.eval_idx==5 and len(native.decoder.decoder.layers)==6,
         "wrong real C3 decoder contract")
    return native.to(dev).eval(),cfg

def loader(cfg, workers):
    from r38_data import wrap_loader
    ds=cfg.yaml_cfg["train_dataloader"]
    ds["num_workers"]=workers
    old=wrap_loader(cfg.train_dataloader,seed=0)
    need(len(old.dataset)==1400 and len(old)==700,"not original C3 1400 RGB")
    torch.manual_seed(SEED)
    old.set_epoch(92)
    return old

def tensors(samples,targets,device):
    need(tuple(samples.shape)==(2,3,1024,1024),"not native b2 RGB1024")
    return samples.to(device),[{k:v.to(device) if torch.is_tensor(v) else v for k,v in t.items()} for t in targets]

def compare(native,block,rgb, targets=None):
    layers=native.decoder.decoder.layers
    with torch.no_grad():
        def once(enable):
            layers[-1]=block if enable else block.base
            torch.manual_seed(SEED+7)
            return native(rgb,targets)
        try:a=once(False);b=once(True)
        finally:layers[-1]=block
    def equal(x,y):
        if torch.is_tensor(x):return torch.equal(x,y)
        if isinstance(x,dict):return x.keys()==y.keys() and all(equal(x[k],y[k]) for k in x)
        if isinstance(x,(list,tuple)):return len(x)==len(y) and all(equal(i,j) for i,j in zip(x,y))
        return x==y
    need(equal(a,b),"zero residual failed exact native/DN identity")
    need(all(torch.isfinite(a[k]).all() for k in ("pred_logits","pred_boxes")),"nonfinite mother")
    return a

def grad(para):
    need(para.grad is not None and torch.isfinite(para.grad).all(),"missing/nonfinite branch gradient")
    n=float(para.grad.norm())
    need(n>0,"zero branch gradient")
    return n

def loss(net,block,crit,x,t,bf16):
    with torch.autocast(x.device.type,enabled=bf16,dtype=torch.bfloat16):
        y=net(x,t)
        aux,block.aux=block.aux,None
    with torch.autocast(x.device.type,enabled=False):
        y=float_out(y)
        main=sum(crit(y,t,epoch=92).values())
        aux=float_out(aux)
        ids=crit.matcher(aux,t,epoch=92)["indices"]
        count=max(1,sum(len(i["labels"]) for i in t))
        vals={}
        for key in ("mal","boxes"):
            meta=crit.get_loss_meta_info(key,aux,t,ids)
            vals.update(crit.get_loss(key,aux,t,ids,count,**meta))
        extra=sum(.5*crit.weight_dict[k]*v for k,v in vals.items())
    return main,extra

def float_out(v):
    if torch.is_tensor(v):return v.float() if v.is_floating_point() else v
    if isinstance(v,dict):return {k:float_out(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return type(v)(float_out(x) for x in v)
    return v

def init_branch(net, arm):
    torch.manual_seed(SEED)
    b=h.install(net,spatial=arm=="T").to(next(net.parameters()).device)
    return b

def preflight(job):
    started=time.monotonic()
    need(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and not torch.cuda.is_initialized(),"CPU probe not CUDA-hidden")
    need("mmd-hpr-dc-20261217a-preflight.service" in Path("/proc/self/cgroup").read_text(),"not admitted sidecar")
    out=job/"cpu-admission";out.mkdir(exist_ok=False)
    native,cfg=enter(out,"cpu")
    # Reuse first natural C3 batch only. No H600 material or labels in this phase.
    rgb,targets=tensors(*next(iter(loader(cfg,0))),"cpu")
    rgb,targets=rgb[:1],targets[:1]  # one real 1024 sample after validating natural b2 loader
    b=init_branch(native,"T")
    count=sum(v.numel() for v in h.patch_state(b).values())
    need(count==11703696,"adapter capacity contract changed")
    compare(native,b,rgb[:1])
    h.train_mode(native,b)
    old=compare(native,b,rgb,targets)
    need("dn_outputs" in old and len(old["dn_outputs"])==6,"real C3 DN path not exercised")
    del old
    criterion=cfg.criterion.train()
    main,aux=loss(native,b,criterion,rgb,targets,False)
    (main+aux).backward()
    g={"main_injection":grad(b.inject.weight),"roi_dynamic_kernel":grad(b.gen.weight)}
    need(all(v.grad is None for v in native.parameters() if not v.requires_grad),"mother gradients leaked")
    native.eval()
    with torch.no_grad():
        rows=cfg.postprocessor(native(rgb[:1]),torch.tensor([[1024,1024]]))[0]
        need(rows["boxes"].shape==(300,4),"native exporter shape differs")
    save(job/"cpu-admission.json",dict(ok=True,mother_sha256=MOTHER,config_sha256=CFG,train_sha256=TRAIN,
        params_per_arm=count,DN=True,native_exact=True,grad=g,train_samples=1,optimizer_steps=0,gpu=False,
        wall_seconds=time.monotonic()-started,cpu_core_seconds=cpu(),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))

def lr(n):
    if n<=100:return 2.5e-4*n/100
    return 2.5e-6+.5*(2.5e-4-2.5e-6)*(1+math.cos(math.pi*(n-100)/600))

def emit(net,post,rgb,w,h):
    from r7_rtdetr import candidate_box
    rows=[]
    raw=net(rgb)
    need(raw["pred_logits"].shape==(1,300,12) and raw["pred_boxes"].shape==(1,300,4),"raw export shape differs")
    pred=post(raw,torch.tensor([[w,h]],device=rgb.device))[0]
    for (x1,y1,x2,y2),cat,s in zip(pred["boxes"].tolist(),pred["labels"].tolist(),pred["scores"].tolist()):
        b=candidate_box(cat,(x1/w,y1/h,x2/w,y2/h),s)
        if b is not None:rows.append([b.category,*b.xywh,b.confidence])
    return rows

def train(args,out,net,cfg,b,begin):
    need(sum(p.numel() for p in net.parameters() if p.requires_grad)==11703696,"trainable capacity differs")
    if args.arm=="V": prev=read(args.run_dir/"T/trained.json")
    keys={k:v.detach().cpu() for k,v in h.patch_state(b).items()}
    init=hashlib.sha256(b"".join(v.contiguous().numpy().tobytes() for _,v in sorted(keys.items()))).hexdigest()
    del keys
    if args.arm=="V":need(init==prev["seed_digest"],"T/V initialization differs")
    params=[v for v in b.parameters() if v.requires_grad]
    criterion=cfg.criterion.to("cuda").train()
    opt=torch.optim.AdamW(params,lr=lr(1),weight_decay=.000125,fused=True)
    ls=loader(cfg,2)
    digest=hashlib.sha256()
    start=time.monotonic(); c0=cpu(); n=0
    for i,(sample,tgt) in enumerate(ls):
        for t in tgt:
            for k in ("image_id","boxes","labels","r38_corner"): digest.update(t[k].contiguous().numpy().tobytes())
        x,y=tensors(sample,tgt,"cuda")
        if i==0:
            net.eval()
            compare(net,b,x[:1])
            with torch.autocast("cuda",dtype=torch.bfloat16):compare(net,b,x[:1])
            h.train_mode(net,b)
            torch.manual_seed(SEED)
            start=time.monotonic(); c0=cpu()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=lr(i+1)
        main,aux=loss(net,b,criterion,x,y,True); total=main+aux
        need(torch.isfinite(total),"nonfinite det loss")
        total.backward()
        norm=float(torch.nn.utils.clip_grad_norm_(params,.1,error_if_nonfinite=True))
        if i in (0,19):
            stats=dict(inject=grad(b.inject.weight),kernel=grad(b.gen.weight))
            need(not any(p.grad is not None for p in net.parameters() if not p.requires_grad),"mother gradient leak")
        opt.step(); n+=1
        elapsed=time.monotonic()-begin
        if n==20:
            train_s=(time.monotonic()-start)/n; cpu_s=(cpu()-c0)/n
            net.eval()
            torch.cuda.synchronize(); t=time.monotonic()
            with torch.no_grad():
                for _ in range(8):emit(net,cfg.postprocessor,x[:1],1024,1024)
            torch.cuda.synchronize()
            per=max(.35,(time.monotonic()-t)/8+.05)
            remaining=STEPS-n+(STEPS if args.arm=="T" else 0)
            ghat=1.12*(remaining*train_s+1200*per+25)+time.monotonic()-begin
            chat=1.12*(remaining*cpu_s+780)+cpu()
            admit=ghat<=args.gpu_remaining_seconds and chat<=args.cpu_remaining_seconds
            save(out/"admission20.json",dict(passed=admit, projected_gpu_seconds=ghat,projected_cpu_seconds=chat,
                 update=n,per_update_wall_s=train_s,per_update_cpu_s=cpu_s,export_estimate_per_image_s=per,grads=stats,
                 reserved=torch.cuda.max_memory_reserved()))
            need(admit,"first20 resource extrapolation outside envelope")
            h.train_mode(net,b)
        if n%20==0:
            with (out/"updates.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=n,loss=float(total),grad=norm,sec=elapsed,cpu_s=cpu(),reserved=torch.cuda.max_memory_reserved()))+"\n")
            need(torch.cuda.max_memory_reserved()<=RESERVED,"GPU reserved cap")
    need(n==STEPS,"wrong successful update count")
    d=digest.hexdigest()
    if args.arm=="V":need(d==prev["data_digest"],"unpaired sample/label/slot stream")
    cp=out/"adapter.pth"
    torch.save(dict(arm=args.arm,updates=n,mother=MOTHER,module=h.patch_state(b)),cp)
    save(out/"trained.json",dict(arm=args.arm,updates=n,seed_digest=init,data_digest=d,checkpoint_sha256=p.sha256(cp)))
    save(out/"receipt.json",dict(peak_reserved_bytes=torch.cuda.max_memory_reserved(),cpu_s=cpu(),wall=time.monotonic()-begin))

def export(args,out,net,cfg,b,begin):
    for arm in ("T","V"):
        d=args.run_dir/arm
        report=read(d/"trained.json")
        need((report["arm"],report["updates"],report["checkpoint_sha256"])==(arm,700,p.sha256(d/"adapter.pth")),"unsealed weight")
    m=torch.load(args.run_dir/args.arm/"adapter.pth",map_location="cpu",weights_only=True)
    need(m["mother"]==MOTHER,"wrong adapter parent")
    miss,unexpected=b.load_state_dict(m["module"],strict=False)
    need(not unexpected and set(miss)=={"base."+k for k in b.base.state_dict()},"unexpected adapter key mismatch")
    net.eval()
    from engine.data import CocoDetection
    from engine.data.transforms import Compose
    a=cfg.yaml_cfg["val_dataloader"]["dataset"]
    ds=CocoDetection(a["img_folder"],a["ann_file"],Compose(ops=a["transforms"]["ops"],policy=None),return_masks=False)
    stems=[Path(ds.coco.loadImgs(k)[0]["file_name"]).stem for k in ds.ids]
    signed={PureWindowsPath(s.strip()).stem for s in (ROOT/".e02-split/multimodal_val_30.txt").read_text(encoding="utf-8-sig").splitlines() if s.strip()}
    need(len(ds)==len(signed)==600 and set(stems)==signed,"not frozen H600")
    post=cfg.postprocessor
    rows={}
    with torch.no_grad():
        for i,stem in enumerate(stems):
            x,t=ds[i];c=ds.coco.loadImgs(ds.ids[i])[0];w,hh=int(c["width"]),int(c["height"])
            need(tuple(map(int,t["orig_size"]))==(w,hh),"original H600 dimensions differ")
            rows[stem]=emit(net,post,x.unsqueeze(0).cuda(),w,hh)
    g=out/"candidates.json.gz"
    with gzip.open(g,"wt",encoding="utf-8") as f:json.dump(rows,f,allow_nan=False)
    save(out/"exported.json",dict(ok=True,arm=args.arm,split="H600",images=len(rows),candidate_sha256=p.sha256(g)))
    save(out/"receipt.json",dict(peak_reserved_bytes=torch.cuda.max_memory_reserved(),cpu_s=cpu(),wall=time.monotonic()-begin))

def main():
    import argparse
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--run-dir",type=Path,required=True)
    ap.add_argument("--arm",choices=("T","V"))
    ap.add_argument("--phase",choices=("preflight","train","export-h600"),required=True)
    ap.add_argument("--authorized-execution",action="store_true")
    ap.add_argument("--gpu-remaining-seconds",type=float,default=0)
    ap.add_argument("--cpu-remaining-seconds",type=float,default=0)
    a=ap.parse_args()
    if a.phase=="preflight":return preflight(a.run_dir)
    need(a.authorized_execution and in_authorized_service() and 0<a.gpu_remaining_seconds<=2100 and 0<a.cpu_remaining_seconds<=3600,"not authorized GPU phase")
    begin=time.monotonic()
    need(torch.cuda.device_count()==1 and "5050" in torch.cuda.get_device_name(0) and torch.cuda.is_bf16_supported(),"wrong GPU/BF16")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(RESERVED/torch.cuda.get_device_properties(0).total_memory)
    out=a.run_dir/(a.arm if a.phase=="train" else a.arm+"-h600")
    out.mkdir(exist_ok=False)
    net,cfg=enter(out,"cuda");b=init_branch(net,a.arm)
    (train if a.phase=="train" else export)(a,out,net,cfg,b,begin)
if __name__=="__main__":main()

