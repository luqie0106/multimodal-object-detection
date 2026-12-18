"""Controlled two-arm Train1400 runner using sealed native feature archives.

No default plan or launch: a separately approved deployment supplies verified
input identities, limits, and an existing persistent GPU lock.
"""
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from e05_competition_eval import Box, score_competition, valid_box
from postproc_eval import fuse
from r9_cpu.d2_rt_duplicates_lib import nms
from open_set_v2 import Bank, OpenSet, Source, export, pack, training_loss

ARMS = ("A_to_B","B_only")
COUNTS = {"A":700,"B":700,"H":600}
WEIGHTS = {
    "D":"00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6",
    "E":"4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748",
    "R":"debae63b7ca21c4446818547ad22c0ec1416c63d9d4bdc43e0",
}
PRECISIONS = {"D":"FP32","E":"FP32","R":"FP16"}
ANN = {"A":"69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665",
       "B":"3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a",
       "H":"0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291133ade304d"}
TRAIN = dict(warm_passes=4,fine_passes=8,microbatch=4,warm_lr=3e-4,fine_lr=3e-4,wd=1e-4,clip=1.)
CLASSES_COMP = 12


def _json(path):
    return json.loads(Path(path).read_bytes())


def _boxes(rows):
    return [Box(int(r[0]),tuple(map(float,r[1:5])),float(r[5])) for r in rows]


def _gt_row(a, image):
    x,y,w,h = a["bbox"]
    return Box(a["category_id"],((x+w/2)/image["width"],(y+h/2)/image["height"],
                                 w/image["width"],h/image["height"]),1.)


def _official(conf,split):
    raw = Path(conf["coco"]).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=ANN[split]:
        raise ValueError(f"{split}: changed annotation identity")
    coco=json.loads(raw)
    meta={m["id"]:m for m in coco["images"]}
    stems=sorted(Path(m["file_name"]).stem for m in meta.values())
    if len(stems)!=COUNTS[split] or len(set(stems))!=COUNTS[split]:
        raise ValueError(f"{split}: unexpected official cohort")
    return coco,meta,stems


def _targets(coco,meta,stems):
    gt={stem:[] for stem in stems}
    for a in coco["annotations"]:
        m=meta[a["image_id"]]
        gt[Path(m["file_name"]).stem].append(_gt_row(a,m))
    return gt


class Split:
    """Consume same-forward E NPZ and D/R NRF PT; no rank joins or duplicate files."""
    def __init__(self, conf, split, admitted, *, supervised=True):
        self.raw={}
        self.refs={}
        coco,meta,self.stems=_official(conf,split)
        self.gt=_targets(coco,meta,self.stems) if supervised else None
        official=set(self.stems)
        for kind in "DER":
            partitions = conf["banks"][kind]
            if not partitions:
                raise ValueError(f"{split}/{kind}: missing archive")
            frames = {}
            for entry in partitions:
                p = Path(entry["path"])
                stamp = admitted[str(p)]
                if stamp["kind"]!=kind or stamp["split"]!=split or stamp["weights"]!=WEIGHTS[kind] \
                   or stamp["native_forward_prec"]!=PRECISIONS[kind] or stamp["sha256"]!=entry["sha256"] \
                   or stamp["size"]!=p.stat().st_size:
                    raise ValueError(f"{split}/{kind}: archive seal or endpoint mismatch")
                if kind=="E":
                    with np.load(p,allow_pickle=False) as eb:
                        stem_list = [s.decode() if isinstance(s,bytes) else str(s) for s in eb["stems"]]
                        native, hidden, flat = (eb[k] for k in ("native","hidden","top_flat"))
                    n = len(stem_list)
                    if len(set(stem_list))!=n or set(stem_list)&frames.keys() or native.shape!=(n,300,6) \
                       or hidden.shape!=(n,300,256) or flat.shape!=(n,300):
                        raise ValueError(f"{split}/E: malformed or repeated FP32 bank")
                    for i,stem in enumerate(stem_list):
                        frames[stem]=(native[i],hidden[i],flat[i])
                else:
                    db = torch.load(p,map_location="cpu",weights_only=True,mmap=True)
                    if db.keys()&frames.keys():
                        raise ValueError(f"{split}/{kind}: repeating a native partition")
                    frames.update(db)
            if frames.keys()!=official:
                raise ValueError(f"{split}/{kind}: insufficient official coverage")
            self.raw[kind]=frames

    def frame(self, stem, device):
        banks = []
        for kind in "DER":
            info = self.raw[kind][stem]
            if kind=="E":
                rows,feat,flat = info
                keep = (rows[:,3]>0)&(rows[:,4]>0)
                rows = torch.from_numpy(rows[keep]).double()
                ids = torch.from_numpy(flat[keep].astype(np.int64))
                qi = ids//CLASSES_COMP
                if not torch.equal(rows[:,0].long(),ids%CLASSES_COMP) or (qi<0).any() or (qi>=len(feat)).any():
                    raise ValueError("E: broken same-forward query identity")
                f = torch.from_numpy(feat)[qi]
            else:
                rows,qi,f = (info[k] for k in ("rows","query_id","native_feature"))
                ids = qi*CLASSES_COMP+rows[:,0].long()
            banks.append(Bank(Source[kind],rows,ids,qi,f))
        if stem not in self.refs:
            local = [nms(_boxes(b.rows.tolist()),.70) for b in banks]
            # The repository NMS returns class-ordered rows, not global rank.
            self.refs[stem] = sorted(
                (b for b in nms(fuse(local,.75,[1,1,1]),.70)
                 if valid_box(b) and b.confidence>=.001),key=lambda b:-b.confidence)[:100]
        ref = self.refs[stem]
        r = torch.tensor([[b.category,*b.xywh,b.confidence] for b in ref],dtype=torch.float64).reshape(-1,6)
        rid = torch.arange(len(r))
        banks.append(Bank(Source.REF,r,rid,torch.full_like(rid,-1)))
        x = {k:v.to(device) for k,v in pack(banks).items()}
        if self.gt is None:
            return x
        gt = self.gt[stem]
        boxes = torch.tensor([b.xywh for b in gt],dtype=torch.float32,device=device).reshape(-1,4)
        target = torch.tensor([b.category for b in gt],dtype=torch.long,device=device)
        return x,boxes,target


def _write_json(dest, data):
    dest = Path(dest)
    p = dest.with_name(dest.name+".tmp")
    with p.open("x") as f:
        json.dump(data,f,allow_nan=False)
        f.write("\n")
    p.replace(dest)


def _device(payload):
    """One real systemd invocation must inherit the established shared lock."""
    if not (payload.get("authorization") and payload.get("sealed") is True):
        raise ValueError("sealed separately authorized run plan required")
    fd = int(os.environ["MMD_GPU_LOCK_FD"])
    if not os.path.samestat(os.fstat(fd),os.stat(payload["gpu_lock"])):
        raise ValueError("not the shared GPU lock handle")
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="0" or torch.cuda.device_count()!=1:
        raise ValueError("expected exclusive single CUDA device")
    if "5050" not in torch.cuda.get_device_name():
        raise ValueError("expected frozen RTX5050 host")
    return torch.device("cuda:0")


def _guard(payload,start,reserve=0.0):
    if torch.cuda.max_memory_reserved()>payload["reserved_bytes"]:
        raise RuntimeError("reserved VRAM exceeds frozen cap")
    if time.monotonic()-start+reserve>payload["gpu_s"]:
        raise RuntimeError("GPU lock budget exhausted or projected beyond limit")


def run_train(p, ident, out, admitted, device, start):
    a,b=Split(p["splits"]["A"],"A",admitted),Split(p["splits"]["B"],"B",admitted)
    if set(a.stems)&set(b.stems):
        raise ValueError("A/B image leakage")
    counts = {}
    t = p["training"]
    if any(t[k]!=v for k,v in TRAIN.items()):
        raise ValueError("the fixed equal-dose Train1400 plan does not match")
    accum = int(t["microbatch"])
    total_steps = len(ARMS)*sum((len(b.stems)+accum-1)//accum*t[k] for k in ("warm_passes","fine_passes"))
    steps_9_to_40 = None
    measured_first = None
    step8 = None
    done = 0
    for arm in ARMS:
        torch.manual_seed(t["seed"])
        model=OpenSet().to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=t["warm_lr"],weight_decay=t["wd"])
        steps, log = 0, []
        for phase, data, passes, lr in (
            ("warm",a if arm=="A_to_B" else b,t["warm_passes"],t["warm_lr"]),
            ("fine",b,t["fine_passes"],t["fine_lr"]),
        ):
            for group in opt.param_groups:
                group["lr"] = lr
            for ep in range(passes):
                ids=data.stems.copy()
                random.Random(t["seed"]+ep+1000*(phase=="fine")).shuffle(ids)
                losses = []
                for k in range(0,len(ids),accum):
                    opt.zero_grad(set_to_none=True)
                    chunk=ids[k:k+accum]
                    for stem in chunk:
                        x,gt,cls=data.frame(stem,device)
                        with torch.autocast("cuda",dtype=torch.bfloat16):
                            pred=model(x)
                        stats=training_loss(pred,gt,cls)
                        v=stats["loss"]
                        if not torch.isfinite(v):
                            raise RuntimeError("nonfinite loss")
                        (v/len(chunk)).backward()
                        losses.append(float(v.detach()))
                    torch.nn.utils.clip_grad_norm_(model.parameters(),t["clip"],error_if_nonfinite=True)
                    opt.step()
                    steps += 1
                    done += 1
                    if done==8:
                        torch.cuda.synchronize()
                        step8=time.monotonic()
                    if done==40:
                        torch.cuda.synchronize()
                        measured_first=time.monotonic()-start
                        steps_9_to_40=time.monotonic()-step8
                        # Startup and archive costs are already charged once.
                        # H extraction and CPU scoring have separate envelopes.
                        _guard(p,start,reserve=1.2*steps_9_to_40/32*(total_steps-40))
                    _guard(p,start)
                log.append(dict(phase=phase,split="A" if data is a else "B",pass_index=ep,lr=lr,
                                samples=len(ids),updates=steps,mean_loss=sum(losses)/len(losses)))
        model_path=out/f"{arm}.pth"
        tmp=model_path.with_suffix(".tmp")
        with tmp.open("xb") as f:
            torch.save(dict(model=model.state_dict(),plan_sha256=ident,arm=arm,steps=steps),f)
        tmp.replace(model_path)
        _write_json(out/f"{arm}.json",dict(arm=arm,updates=steps,log=log,plan_sha256=ident))
        counts[arm]=steps
        del model,opt
    _write_json(out/"train_complete.json",dict(plan_sha256=ident,updates=counts,first40_wall_s=measured_first,
                  steps_9_to_40_wall_s=steps_9_to_40,reserved_bytes=torch.cuda.max_memory_reserved(),wall_s=time.monotonic()-start))


@torch.no_grad()
def run_eval(p, ident, out, admitted, device, start):
    terminal=_json(out/"train_complete.json")
    if terminal["plan_sha256"]!=ident or set(terminal["updates"])!=set(ARMS):
        raise ValueError("both frozen arms are required before opening H")
    models = {}
    for arm in ARMS:
        ck=torch.load(out/f"{arm}.pth",map_location="cpu",weights_only=True)
        if ck["plan_sha256"]!=ident or ck["arm"]!=arm or ck["steps"]!=terminal["updates"][arm]:
            raise ValueError("trained arm differs from frozen receipt")
        model=OpenSet().to(device)
        model.load_state_dict(ck["model"],strict=True)
        models[arm]=model.eval()
    h=Split(p["splits"]["H"],"H",admitted,supervised=False)
    for split in ("A","B"):
        _,_,tr=_official(p["splits"][split],split)
        if set(h.stems)&set(tr):
            raise ValueError(f"{split}/H image leakage")
    outputs={arm:{} for arm in ("REF_endpoint",*ARMS)}
    selection={arm:{"native":0,"ref":0,"new":0,"learned_duplicates":0} for arm in ARMS}
    for stem in h.stems:
        x=h.frame(stem,device)
        outputs["REF_endpoint"][stem]=h.refs[stem]
        ref=x["rows"][x["source"]==int(Source.REF)]
        for arm,model in models.items():
            with torch.autocast("cuda",dtype=torch.bfloat16):
                proposal=model(x)
            boxes,audit=export(proposal,ref)
            outputs[arm][stem]=_boxes(boxes.cpu().tolist())
            select=selection[arm]
            select["native"]+=int(((audit["kind"]==0)&(audit["source"]!=int(Source.REF))).sum())
            select["ref"]+=int((audit["source"]==int(Source.REF)).sum())
            select["new"]+=int((audit["kind"]==1).sum())
            select["learned_duplicates"]+=audit["learned_duplicate"]
            _guard(p,start)
    torch.cuda.synchronize()
    _guard(p,start)
    tmp=out/"H_predictions.json.gz.tmp"
    with gzip.open(tmp,"xt") as f:
        json.dump({arm:{s:[[x.category,*x.xywh,x.confidence] for x in rows]
                         for s,rows in preds.items()} for arm,preds in outputs.items()},f,allow_nan=False)
    tmp.replace(out/"H_predictions.json.gz")
    _write_json(out/"H_eval.json",dict(plan_sha256=ident,selection=selection,
                 reserved_bytes=torch.cuda.max_memory_reserved(),wall_s=time.monotonic()-start))


def run_score(p,ident,out):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise ValueError("CPU-only scoring must hide all CUDA devices")
    terminal=_json(out/"H_eval.json")
    if terminal["plan_sha256"]!=ident:
        raise ValueError("H predictions did not come from the frozen endpoint")
    with gzip.open(out/"H_predictions.json.gz","rt") as f:
        pred=json.load(f)
    h,meta,hs=_official(p["splits"]["H"],"H")
    gt=_targets(h,meta,hs)
    gs=_json(p["scene_manifest"])["scene_groups"]
    scene=set()
    for split in ("A","B"):
        _,_,tr=_official(p["splits"][split],split)
        scene.update(gs[s] for s in tr)
    clean = [s for s in hs if gs[s] not in scene]
    if len(clean)!=145:
        raise ValueError("changed H145 scene-disjoint definition")
    groups={"H600":hs,"H145_scene_disjoint":clean}
    if set(pred)!={"REF_endpoint",*ARMS} or any(set(x)!=set(hs) for x in pred.values()):
        raise ValueError("incomplete precommitted H scoring arms")
    scores={group:{arm:score_competition({s:gt[s] for s in rows},
                   {s:_boxes(pred[arm][s]) for s in rows}) for arm in pred}
            for group,rows in groups.items()}
    _write_json(out/"H_results.json",dict(plan_sha256=ident,stats=scores,
                 selection=terminal["selection"],cohort_counts={k:len(v) for k,v in groups.items()}))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("phase",choices=("train","eval","score"))
    parser.add_argument("plan",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    # No train path imports H predictions, features or ground truth.
    raw=args.plan.read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    p=json.loads(raw)
    if args.phase=="score":
        if (args.out/"H_results.json").exists():
            raise FileExistsError("locked H evaluation already scored")
        run_score(p,digest,args.out)
        return
    admitted=_json(p["archive_admission"])["archives"]
    p["gpu_s"]=p["limits"][args.phase]["gpu_s"]
    p["reserved_bytes"]=p["limits"][args.phase]["reserved_bytes"]
    if args.phase=="train" and any((args.out/f"{a}.pth").exists() for a in ARMS):
        raise FileExistsError("preserve prior run; do not restart a completed arm")
    if args.phase=="eval" and any((args.out/f).exists() for f in ("H_predictions.json.gz","H_eval.json","H_results.json")):
        raise FileExistsError("locked H output already exists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    device=_device(p)
    (run_train if args.phase=="train" else run_eval)(p,digest,args.out,admitted,device,start)


if __name__=="__main__":
    main()
