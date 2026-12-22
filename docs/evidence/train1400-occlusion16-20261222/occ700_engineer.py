"""Two native Train1400 CPU FP32 engineering updates with process-separated readback.
No enrollment, evaluation, production seed, GPU, or third update. Do not run
without a current host resource clearance and separate code review.
"""
import hashlib,json,os,resource,shutil,sys,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import overlay
import cpu_checkpoint_bridge as bridge

PROJECT=Path.home()/"projects/mmd"
ARCH=PROJECT/"runs/research/astra-independent625-dir1-native-detail-20261220a-r5-anchor-full-r1/source"
PY=Path.home()/"miniconda3/envs/fusion/bin/python"
SSD=Path.home()/".local/share/mmd-q-ssd-20261221"
SOURCE_PINS={"native_lineage.py":"458e0d1f21fb3c75f4377b23a796078890530cfe4cb6d49bc98bf2342af69330",
             "r3_checkpoint.py":"b8feec45523b3849a312e4f139efa81a22bbfd82d73ce0d223b727536ef0737a",
             "overlay.py":"14090d472af40555ef21d80658a587a7f128118d4b4d9feb5165a2c535461021",
             "cpu_checkpoint_bridge.py":"933719da3d0ff14b62884e79f7f17786a2d6a27299af2627f18c437a61dc9ba9"}
TRAIN=PROJECT/"runs/data/mmd-r11-coco/train.json"
TRAIN_SHA="c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694"
def need(c,m):
    if not c:raise RuntimeError(m)
def sh(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()
def ts(t):
    return hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
def target_digest(rows):
    return hashlib.sha256(json.dumps([{k:ts(v) for k,v in sorted(r.items())} for r in rows],sort_keys=True).encode()).hexdigest()
def readonly_pin(p,h):
    need(p.is_file() and not p.is_symlink() and sh(p)==h,"exact source/checkpoint changed")
    return p
def root_gate():
    bridge.init_gate(torch)
    need(Path(sys.executable).absolute()==PY and Path(sys.prefix)==PY.parent.parent and os.getuid()>0,
         "wrong actual Fusion interpreter")
    available=os.sched_getaffinity(0)
    need(len(available)==1 and not available.intersection({6,14}),"one non-scoring logical CPU")
    cpu=next(iter(available))
    sib=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
    need(not ({6,14}&{int(s) for s in sib.split(',')}),"selected CPU shares scorer's physical core")
    me=Path(__file__).absolute().parent
    for f,h in SOURCE_PINS.items():
        readonly_pin((ARCH if f in ("native_lineage.py","r3_checkpoint.py") else me)/f,h)
    sys.path.insert(0,str(ARCH))
    import native_lineage as native
    import r3_checkpoint as anchor
    native.torch_init(torch)
    return native,anchor
def annotation_rows():
    d=json.loads(readonly_pin(TRAIN,TRAIN_SHA).read_bytes())
    ims={r["id"]:r for r in d["images"]}
    need(len(ims)==1400,"wrong official train roster")
    groups=defaultdict(list)
    for a in d["annotations"]:
        need(a["image_id"] in ims and "id" in a,"unknown official annotation identity")
        groups[a["image_id"]].append(a)
    return ims,groups
def paired_adapter(meta, image, raw, criterion_targets, flip, step, position, g):
    w,h=meta["width"],meta["height"]
    source_guards=[]; select=[]
    for a in g:
        x,y,bw,bh=a["bbox"]; l,r=max(0.,x),min(w,x+bw); t,b=max(0.,y),min(h,y+bh)
        if not (0<=l<r<=w and 0<=t<b<=h):
            # No ignored/degenerate boxes are rewritten or omitted from safety logic.
            return image,image,dict(active=False,reason="invalid_official_guard")
        native=(a["category_id"],(l+r)/2/w,(t+b)/2/h,(r-l)/w,(b-t)/h)
        arr=torch.tensor(native[1:],dtype=torch.float32)
        if flip:arr[0]=1-arr[0]
        # Use the same unrounded normalized float operation for all roles.
        x1,y1=arr[:2]-arr[2:]/2; x2,y2=arr[:2]+arr[2:]/2
        source_guards.append(tuple(float(x) for x in (x1,y1,x2,y2)))
        if not a.get("iscrowd",0):
            select.append((native,a["id"],len(source_guards)-1))
    need([s[0] for s in select]==raw,"official noncrowd rows differ from native exact row order")
    need(len(select)==len(criterion_targets["boxes"]) and len({s[1] for s in select})==len(select),
         "native target count/official ID uniqueness")
    count=defaultdict(int)
    for row,_,_ in select:count[row]+=1
    t=[]
    for i,(row,_,j) in enumerate(select):
        z=torch.tensor(row[1:],dtype=torch.float32)
        if flip:z[0]=1-z[0]
        need(torch.equal(z,criterion_targets["boxes"][i]) and row[0]==int(criterion_targets["labels"][i]),
             "original criterion targets changed before input adapter")
        if count[row]==1:t.append((source_guards[j],j))
    if not t:return image,image,dict(active=False,reason="no_unique_native_annotation")
    return overlay.paired(image,step=step,position=position,image_id=meta["id"],targets=t,guards=source_guards)
def update(d,start,parent_sha,native,anchor):
    clock=time.monotonic()
    end=start+1
    r,a,c,fit,_=native.sources()
    if start==7000:
        need(parent_sha==native.E10_SHA,"not archival 7000")
        native.rgb_gate(native.rd(native.OLD/"gpu-terminal.json"))
        z=bridge.read_strict(torch,c,anchor,native.E10,parent_sha,7000)
        orig_cuda=z["rng"]["cuda"].clone()
    else:
        first=read(d/"independent-7001.json")
        need(first["pid"]!=os.getpid() and first["checkpoint_sha256"]==parent_sha and first["step"]==start,"no independent step7001 validation")
        orig_cuda=archived_cuda(native,c,anchor)
        z=bridge.read_strict(torch,c,anchor,d/"step-7001.cpu-only.ckpt",parent_sha,start,orig_cuda)
    cfg=fit.cfg_variant("X","cpu")
    m=cfg.model; m.load_state_dict(z["model"],strict=True);fit.set_modes(m)
    opt=torch.optim.AdamW(fit.groups(m,"X"));opt.load_state_dict(z["optimizer"])
    crit=cfg.criterion.train()
    ema=[z["ema"]["module"][k].to("cpu",copy=True) for k,_ in m.named_parameters()]
    bridge.restore_local_rng(torch,np,z)
    need(torch.equal(torch.get_rng_state(),z["rng"]["cpu"]) and len(opt.state)==543,"local CPU RNG/Adam failed to restore")
    del z
    ds=fit.data()
    seq,flip=a.sampler(ds,start); x,t=fit.batch(torch,seq,"cpu",flip)
    before=target_digest(t); ims,g=annotation_rows()
    active=[]
    for i,(im,raw) in enumerate(seq):
        need(ims[im["id"]]==im,"official train row mismatch")
        u,v,trace=paired_adapter(im,x[i].numpy(),raw,t[i],flip[i],start,i,g[im["id"]])
        need((not trace["active"]) == (np.array_equal(u,x[i].numpy()) and np.array_equal(v,x[i].numpy())),
             "real input trace differs from actual edits")
        if trace["active"]:x[i].copy_(torch.from_numpy(u))
        active.append(trace["active"])
    need(before==target_digest(t),"targets changed during augmentation")
    for j in opt.param_groups:j["lr"]=j["base_lr"]*a.lr_scale(start)
    lname="decoder.dec_score_head.0.weight"; parameter=dict(m.named_parameters())[lname]
    old=ts(parameter)
    opt.zero_grad(set_to_none=True)
    print(f"CPU_ENGINEER_BEFORE_REAL_FORWARD step={end} active={sum(active)} rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}",flush=True)
    y=m(x,t)
    need(y["pred_logits"].shape==(2,300,12) and y["dn_meta"]["dn_num_group"]>0,"wrong canonical DN/decoder training")
    need(all(torch.isfinite(y[k]).all().item() for k in ("pred_logits","pred_boxes","pred_corners")),"nonfinite CPU native predictions")
    loss=sum(crit(fit.fp32(y,torch),t).values())
    need(loss.dtype==torch.float32 and torch.isfinite(loss).item(),"invalid CPU FP32 loss")
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(m.parameters(),.1,error_if_nonfinite=True)
    need(float(grad)>0,"optimizer never advances with zero grad")
    opt.step();a.typed_ema(torch,ema,list(m.parameters()),1-min(.999,(1+start)/(10+start)))
    new=ts(parameter)
    need(old!=new and before==target_digest(t),"native weight did not update or criterion targets mutated")
    loss_number=float(loss.detach())
    del y,loss,x,t
    opt.zero_grad(set_to_none=True)
    scratch=bridge.pack_cpu_scratch(torch,np,c,fit,m,opt,ema,end,orig_cuda)
    p=d/f"step-{end}.cpu-only.ckpt"; tmp=d/f".pending-step-{end}.cpu-only.ckpt"
    need(not p.exists(),"no overwrite of scratch generation")
    with tmp.open("xb") as f:torch.save(scratch,f);f.flush();os.fsync(f.fileno())
    os.chmod(tmp,0o400); os.link(tmp,p);tmp.unlink();native.fsync(d)
    j=dict(tag=bridge.CPU_TAG,pid=os.getpid(),start=start,step=end,actual_updates=1,ema=end,
           checkpoint_sha256=sh(p),bytes=p.stat().st_size,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
           seconds=time.monotonic()-clock,raw_changed=True,loss=loss_number,grad=float(grad),
           target_digest_preserved=True,active_frames=sum(active),cuda_initialized=torch.cuda.is_initialized(),
           parent_digest=parent_sha,source_sha256=sh(Path(__file__)))
    native.record(d/f"writer-{end}.json",j)
    print(json.dumps(j,allow_nan=False),flush=True)
def read(p):return json.loads(p.read_bytes())
def archived_cuda(native,c,anchor):
    z=bridge.read_strict(torch,c,anchor,native.E10,native.E10_SHA,7000)
    return z["rng"]["cuda"].clone()
def independently_read(d,step,digest,native,anchor):
    writer=read(d/f"writer-{step}.json")
    need(writer["pid"]!=os.getpid() and writer["checkpoint_sha256"]==digest and writer["step"]==step,"independent reader writer binding")
    _,a,c,fit,_=native.sources()
    orig_cuda=archived_cuda(native,c,anchor)
    p=d/f"step-{step}.cpu-only.ckpt"
    need(p.stat().st_nlink==1 and not (p.stat().st_mode&0o222),"immutable scratch checkpoint required")
    z=bridge.read_strict(torch,c,anchor,p,digest,step,orig_cuda)
    need(z["sampler"]==a.sampler(None,step) and z["ema"]["updates"]==step and writer["bytes"]==p.stat().st_size,"wrong readback native progress")
    actual_gpu_rejection=False
    try:bridge.deny_scratch_in_gpu_source(z)
    except RuntimeError:actual_gpu_rejection=True
    need(actual_gpu_rejection,"CPU-only scratch was not rejected by guard")
    proof=dict(tag=bridge.CPU_TAG,pid=os.getpid(),writer_pid=writer["pid"],step=step,checkpoint_sha256=digest,
               independent_full_tensor_check=True,native_ema=step,optimizer_slots=len(z["optimizer"]["state"]),
               scheduler_step=z["scheduler"]["global_step"],native_sampler_next_verified=True,
               cuda_initialized=torch.cuda.is_initialized(),gpu_source_rejected=actual_gpu_rejection)
    native.record(d/f"independent-{step}.json",proof)
    print(json.dumps(proof,allow_nan=False),flush=True)
def main(args):
    need(len(args)==4 and args[0] in ("update","read"),"exact CPU-only modes")
    which,d,n,expected=args;d=Path(d);n=int(n)
    native,anchor=root_gate()
    need(d==SSD/"astra-occ700-engineering-20261222a" and d.resolve()==d and d.is_dir() and shutil.disk_usage(d).free>4*2**30,
         "only the new private SSD engineering directory")
    if which=="update":
        need(n in (7000,7001) and not (d/f"writer-{n+1}.json").exists(),"strictly one new update in this process")
        update(d,n,expected,native,anchor)
    else:
        need(n in (7001,7002),"independent read scope")
        independently_read(d,n,expected,native,anchor)
if __name__=="__main__":main(sys.argv[1:])
