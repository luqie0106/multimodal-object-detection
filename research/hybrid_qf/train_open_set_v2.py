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

ROOT = Path.cwd().resolve()
sys.path.insert(0,str(ROOT))
from e05_competition_eval import Box, iou, score_competition, valid_box
from postproc_eval import fuse
from r9_cpu.d2_rt_duplicates_lib import nms
from open_set_v2 import Bank, OpenSet, Source, export, pack, training_loss
from der_set.setfusion import feature_arm

ARMS = ("A_to_B","B_only")
COUNTS = {"A":700,"B":700,"H":600}
WEIGHTS = {
    "D":"00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6",
    "E":"4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748",
    "R":"debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0",
}
PRECISIONS = {"D":"FP32","E":"FP32","R":"FP16"}
ANN = {"A":"69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665",
       "B":"3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a",
       "H":"0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d"}
TRAIN = dict(warm_passes=4,fine_passes=8,microbatch=4,warm_lr=3e-4,fine_lr=3e-4,wd=1e-4,clip=1.)
CLASSES_COMP = 12
POOLS = ("P2E2","P13E2")
EVAL_ARMS = (*ARMS,"A_to_B_perm_infer")
SOURCES = ("D_native","E_native","R_native")
MATURE_IDS = {"D":"R28_XFinal","E":"IRX_Train1400_Real","R":"RF_Native_Final"}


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
    def __init__(self, conf, split, admitted, *, supervised=True, endpoints=None, sealed_stems=None):
        self.raw={}
        self.refs={}
        if split=="H":
            if supervised or not endpoints or sealed_stems is None or len(set(sealed_stems))!=600:
                raise ValueError("H inference can open only the explicit label-free mature stem seal")
            self.stems=sorted(sealed_stems)
            self.gt=None
        else:
            if not supervised or endpoints is not None:
                raise ValueError("training cohorts require their pinned annotations and native training endpoints")
            coco,meta,self.stems=_official(conf,split)
            self.gt=_targets(coco,meta,self.stems)
        official=set(self.stems)
        for kind in "DER":
            partitions = conf["banks"][kind]
            if not partitions:
                raise ValueError(f"{split}/{kind}: missing archive")
            frames = {}
            for entry in partitions:
                p = Path(entry["path"])
                stamp = admitted[str(p)]
                expected=WEIGHTS[kind] if endpoints is None else endpoints[kind]["weights"]
                if endpoints is not None and stamp.get("endpoint_id")!=MATURE_IDS[kind]:
                    raise ValueError(f"H/{kind}: incorrect mature slot")
                if stamp["kind"]!=kind or stamp["split"]!=split or stamp["weights"]!=expected \
                   or stamp["native_forward_prec"]!=PRECISIONS[kind] or stamp["sha256"]!=entry["sha256"] \
                   or stamp["size"]!=p.stat().st_size:
                    raise ValueError(f"{split}/{kind}: archive seal or endpoint mismatch")
                if kind=="E" and p.suffix==".npz":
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

    def frame(self, stem, device, reference=None):
        banks = []
        for kind in "DER":
            info = self.raw[kind][stem]
            if kind=="E" and isinstance(info,tuple):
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
        if self.gt is None and reference is None:
            raise ValueError("an H image must use its genuine mature same-endpoint reference")
        if reference is not None:
            self.refs[stem]=reference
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
    if time.monotonic()-start+reserve>payload["gpu_s"] or \
       time.monotonic()+reserve>float(os.environ["MMD_V2_GPU_DEADLINE"]):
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
    forecast,htime = None,None
    steps_9_to_40 = None
    measured_first = None
    step8 = None
    step_walls = []
    done = 0
    watched=("class_head.weight","delta.weight","q_native.weight","q_generated.weight",
             "duplicate.0.weight","project.0.weight","project.1.weight","project.2.weight")
    admitted_grads={k:0. for k in watched}
    for arm in ARMS:
        torch.manual_seed(t["seed"])
        model=OpenSet().to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=t["warm_lr"],weight_decay=t["wd"])
        steps, log = 0, []
        params=dict(model.named_parameters())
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
                    step_time=time.monotonic()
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
                    if done<40:
                        for name in watched:
                            grad=params[name].grad
                            if grad is not None:
                                admitted_grads[name]=max(admitted_grads[name],float(grad.detach().norm()))
                    opt.step()
                    steps += 1
                    done += 1
                    if done<=40:
                        torch.cuda.synchronize()
                        step_walls.append(time.monotonic()-step_time)
                    if done==8:
                        torch.cuda.synchronize()
                        step8=time.monotonic()
                    if done==40:
                        torch.cuda.synchronize()
                        measured_first=time.monotonic()-start
                        steps_9_to_40=time.monotonic()-step8
                        # Include 3,600 already-approved mature inference image passes.
                        # A timed real prediction entry uses no H labels or readout.
                        if not all(admitted_grads.values()):
                            raise RuntimeError("admission found no effective gradient in a required model path")
                        htime=_estimate_h(p,ident,admitted,model,device)
                        robust=max(float(np.quantile(step_walls[8:],.75)),
                                   1.25*float(np.median(step_walls[8:])))
                        forecast=robust*(total_steps-40)+1.25*htime*3600+25.
                        print(json.dumps(dict(gpu_admit_steps=40,per_update_robust_s=robust,
                              eval_image_s=htime,forecast_remaining_s=forecast,gradients=admitted_grads)),flush=True)
                        _guard(p,start,reserve=forecast)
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
                  steps_9_to_40_wall_s=steps_9_to_40,first40_forecast_remaining_s=forecast,
                  mature_preflight_single_pass_s=htime,admitted_grad_norms=admitted_grads,reserved_bytes=torch.cuda.max_memory_reserved(),wall_s=time.monotonic()-start))


def _sha_path(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()


def _read_mature_ref(path,sha,stems):
    path=Path(path)
    if _sha_path(path)!=sha:
        raise ValueError("mature S0 differs from the verified replay")
    with (gzip.open if path.suffix==".gz" else open)(path,"rt") as f:
        raw=json.load(f)
    if set(raw)!=set(stems):
        raise ValueError("mature 600-image S0 coverage differs from H")
    out={stem:_boxes(rows) for stem,rows in raw.items()}
    for rows in out.values():
        if len(rows)>100 or not all(valid_box(b) and b.confidence>=.001 for b in rows) \
           or any(a.confidence<b.confidence for a,b in zip(rows,rows[1:])):
            raise ValueError("mature S0 legal order or capacity mismatch")
    return out


def _mature(p,stems,ident):
    """Frozen dual-pool S0 fixture; the trusted original RealCredit replay is upstream."""
    m=p["mature_s0"]
    seal=_json(m["replay_receipt"])
    if seal["plan_sha256"]!=m.get("accepted_replay_plan_sha256",ident) or set(seal["stems"])!=set(stems):
        raise ValueError("mature replay receipt did not come from this plan")
    if seal["scope"]!="mature_dual_S0" or set(seal["pools"])!=set(POOLS) \
       or seal["endpoint"]!=m["endpoint"] or seal["only_coordinate_endpoint_change"]!="D_E_R_same_forward_native" \
       or not seal["other_slots_and_credit_frozen"]:
        raise ValueError("wrong mature S0 replay or modified original routes/RealCredit")
    for k,e in m["endpoint"].items():
        if e["endpoint_id"]!=MATURE_IDS[k] or e["native_forward_prec"]!=PRECISIONS[k] \
           or len(e["weights"])!=64:
            raise ValueError(f"wrong mature endpoint for {k}")
    if set(m["endpoint"])!=set(MATURE_IDS):
        raise ValueError("mature replay must provide exactly the three reviewed endpoints")
    pools={}
    for pool,r in seal["pools"].items():
        if r["old_replayed_sha256"]!=r["old_anchor_sha256"] or not r["old_anchor_exact"] \
           or not r["actual_realcredit_sha256"] or not r["nonreplaced_slots_digest"]:
            raise ValueError(f"{pool}: the BF16 anchor must replay exactly")
        pools[pool]={
            "REF_endpoint":_read_mature_ref(r["same_endpoint_path"],r["same_endpoint_sha256"],stems),
            "REF_original":_read_mature_ref(r["old_anchor_path"],r["old_anchor_sha256"],stems),
        }
    return pools


@torch.no_grad()
def _estimate_h(p,ident,admitted,model,device):
    probe=Split(p["splits"]["H"],"H",admitted,supervised=False,
                endpoints=p["mature_s0"]["endpoint"],
                sealed_stems=_json(p["mature_s0"]["replay_receipt"])["stems"])
    pools=_mature(p,probe.stems,ident)
    model.eval()
    walls=[]
    try:
        for stem in probe.stems[:8]:
            torch.cuda.synchronize()
            begin=time.monotonic()
            x=probe.frame(stem,device,pools["P13E2"]["REF_endpoint"][stem])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                result=model(x)
            export(result,x["rows"][x["source"]==int(Source.REF)])
            torch.cuda.synchronize()
            walls.append(time.monotonic()-begin)
    finally:
        model.train()
    return float(np.quantile(walls[2:],.75))


def _perm(x):
    ft=x["feature"]
    alt=feature_arm(ft[None],x["rows"][None,:,5],x["rows"][None,:,0].long(),
          x["source"][None],torch.ones_like(x["visible"])[None],x["visible"][None],"PERM")[0]
    return dict(x,feature=alt),int((alt!=ft).any(1).sum())


def _native(x):
    cold={}; output={}
    z=x["rows"].cpu().tolist()
    sources=x["source"].cpu().tolist()
    ids=x["row_id"].cpu().tolist()
    for kind,s in enumerate(SOURCES):
        ix=[i for i,k in enumerate(sources) if k==kind]
        b=_boxes([z[i] for i in ix])
        chosen=nms([r for r in b if r.confidence>=.001],.70)
        after=set(map(id,chosen))
        top=sorted(chosen,key=lambda r:-r.confidence)[:100]
        top_ids=set(map(id,top))
        for j,r in zip(ix,b):
            cold[(kind,ids[j])]=("below_conf" if r.confidence<.001 else
                "NMS70" if id(r) not in after else "post_NMS_Top100" if id(r) not in top_ids else "old_top100")
        output[s]=top
    return output,cold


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
    h=Split(p["splits"]["H"],"H",admitted,supervised=False,
            endpoints=p["mature_s0"]["endpoint"],
            sealed_stems=_json(p["mature_s0"]["replay_receipt"])["stems"])
    for split in ("A","B"):
        _,_,tr=_official(p["splits"][split],split)
        if set(h.stems)&set(tr):
            raise ValueError(f"{split}/H image leakage")
    pools=_mature(p,h.stems,ident)
    outputs={pool:{**pools[pool],**{arm:{} for arm in EVAL_ARMS}} for pool in POOLS}
    outputs["native"]={arm:{} for arm in SOURCES}
    selection={pool:{arm:{"native":0,"ref":0,"new":0,"learned_duplicates":0,
                         "same_query_suppressed":0,"exact_suppressed":0,"permuted_visuals":0}
                     for arm in EVAL_ARMS} for pool in POOLS}
    ledger={pool:{arm:{} for arm in EVAL_ARMS} for pool in POOLS}
    for stem in h.stems:
        for pool in POOLS:
            x=h.frame(stem,device,pools[pool]["REF_endpoint"][stem])
            ref=x["rows"][x["source"]==int(Source.REF)]
            if pool==POOLS[0]:
                native,cold=_native(x)
                for name,rows in native.items():
                    outputs["native"][name][stem]=rows
            for arm in EVAL_ARMS:
                key="A_to_B" if arm=="A_to_B_perm_infer" else arm
                inp,moved=_perm(x) if arm!=key else (x,0)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    proposal=models[key](inp)
                boxes,audit=export(proposal,ref)
                outputs[pool][arm][stem]=_boxes(boxes.cpu().tolist())
                select=selection[pool][arm]
                select["native"]+=int(((audit["kind"]==0)&(audit["source"]!=int(Source.REF))).sum())
                select["ref"]+=int((audit["source"]==int(Source.REF)).sum())
                select["new"]+=int((audit["kind"]==1).sum())
                select["learned_duplicates"]+=audit["learned_duplicate"]
                select["same_query_suppressed"]+=audit["same_group"]
                select["exact_suppressed"]+=audit["exact_duplicate"]
                select["permuted_visuals"]+=moved
                ledger[pool][arm][stem]=[
                    [int(s),int(r),int(k),cold.get((int(s),int(r)),"REF")]
                    for s,r,k in zip(*(audit[k].cpu().tolist() for k in ("source","row_id","kind")))
                ]
                _guard(p,start)
    torch.cuda.synchronize()
    _guard(p,start)
    tmp=out/"H_predictions.json.gz.tmp"
    with gzip.open(tmp,"xt") as f:
        json.dump({pool:{arm:{s:[[x.category,*x.xywh,x.confidence] for x in rows]
                               for s,rows in preds.items()} for arm,preds in members.items()}
                   for pool,members in outputs.items()},f,allow_nan=False)
    tmp.replace(out/"H_predictions.json.gz")
    tmp=out/"H_selection.json.gz.tmp"
    with gzip.open(tmp,"xt") as f:
        json.dump(ledger,f,allow_nan=False)
    tmp.replace(out/"H_selection.json.gz")
    _guard(p,start)
    _write_json(out/"H_eval.json",dict(plan_sha256=ident,selection=selection,
                scope="mature_dual_S0",reserved_bytes=torch.cuda.max_memory_reserved(),wall_s=time.monotonic()-start))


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
    groups={"H600":hs,"H145_scene_disjoint":clean,"H455_shared_scenes":[s for s in hs if gs[s] in scene]}
    if terminal.get("scope")!="mature_dual_S0" or set(pred)!={*POOLS,"native"} \
       or set(pred["native"])!=set(SOURCES) or any(
            set(pred[pool])!={"REF_endpoint","REF_original",*EVAL_ARMS} for pool in POOLS) \
       or any(set(rows)!=set(hs) for members in pred.values() for rows in members.values()):
        raise ValueError("incomplete precommitted dual-pool H scoring arms")
    with gzip.open(out/"H_selection.json.gz","rt") as f:
        source=json.load(f)
    scores={}
    ledger={}
    for pool,members in pred.items():
        scores[pool]={};ledger[pool]={}
        for group,cohort in groups.items():
            official={s:gt[s] for s in cohort}
            scored={arm:{s:_boxes(members[arm][s]) for s in cohort} for arm in members}
            scores[pool][group]={arm:score_competition(official,rows) for arm,rows in scored.items()}
            if pool in POOLS:
                ref=_tp(official,scored["REF_endpoint"])
                for arm in EVAL_ARMS:
                    now=_tp(official,scored[arm])
                    ledger[pool].setdefault(group,{})[arm]=_delta(ref,now,source[pool][arm])
    _write_json(out/"H_results.json",dict(plan_sha256=ident,stats=scores,match_ledger=ledger,
                selection=terminal["selection"],cohort_counts={k:len(v) for k,v in groups.items()}))


def _tp(gt,rows):
    """Formal scorer's same-class sorted greedy identities on .75/.90/.95."""
    packed={i:[] for i in range(CLASSES_COMP)}
    for s,boxes in rows.items():
        for j,box in enumerate(boxes):
            packed[box.category].append((s,j,box,sorted(
                [(i,iou(box.xyxy,truth.xyxy)) for i,truth in enumerate(gt[s]) if truth.category==box.category],
                key=lambda x:-x[1])))
    out={}
    for t in (.75,.9,.95):
        used={}
        for candidates in packed.values():
            for s,j,b,truth in sorted(candidates,key=lambda z:-z[2].confidence):
                for i,overlap in truth:
                    if overlap<t:
                        break
                    if (s,i) not in used:
                        used[(s,i)]=(s,j)
                        break
        out[str(t)]=used
    return out


def _delta(ref,now,meta):
    from collections import Counter
    out={}
    for cut,w in now.items():
        old=ref[cut]
        new=w.keys()-old.keys()
        lost=old.keys()-w.keys()
        breakdown=Counter()
        for key in new:
            s,j=w[key]
            source,row,kind,discard=meta[s][j]
            breakdown[("source-"+str(source))+"/"+("new" if kind else "original")+"/"+discard]+=1
        out[cut]={"old":len(old),"current":len(w),"rescued":len(new),
                  "damaged":len(lost),"rescued_by_parent_state":dict(breakdown)}
    return out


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
    if p.get("evaluation_scope")!="mature_dual_S0":
        raise ValueError("same-parent H is not part of this dual-pool plan")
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
    if args.phase=="eval" and any((args.out/f).exists() for f in ("H_predictions.json.gz","H_selection.json.gz","H_eval.json","H_results.json")):
        raise FileExistsError("locked H output already exists")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start=time.monotonic()
    device=_device(p)
    (run_train if args.phase=="train" else run_eval)(p,digest,args.out,admitted,device,start)


if __name__=="__main__":
    main()
