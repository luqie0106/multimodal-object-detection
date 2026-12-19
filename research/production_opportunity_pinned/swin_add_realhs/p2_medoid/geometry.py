"""Replay original IRX HS, then exact-cache SAM plus the same geometry/Agree20/HS."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image
from sealed import ROOT,RUN,LEFT,LB,LB_S0,BASE_ZIP,CONTRACTS as c,LIM,sha,atomic,verify,R1_PINS,check
from audit_io import verify_restored_audit
from cap_recovery import (PRIOR, PRIOR_HASHES, FIRST, FUTURE, PREFIX, CACHE_DIGEST, CAP,
                          check_prior, cache_manifest, atomic_copy, COPY, PRIOR_PROJECTION)
g1=ROOT/"runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212"
strength=ROOT/"runs/research/sam-geometry-20261212/strength-47bb080/research/sam_geometry_20261212"
hg=ROOT/"runs/production/kiro-hg1-20261213a/research/kiro/hedge"
sys.path[:0]=[str(g1),str(strength),str(hg),str(ROOT)]
import common as C
from production_strength import interpolate
from r15_score import read
from r38_r39_evaluate import unpack
from e05_competition_eval import top_predictions, valid_box
from r32_production import text
from make_results_zip import check_archive, write_archive
import hedge as H
_,_,R,_=H.setup(g1)

params=C.load_protocol()
ext=params["extraction"]
IDENTITY=ROOT/"runs/data/mmd-test1000-identity/identity.json"
DIMENSIONS=ROOT/"runs/production/full-inference-20261213a/ECDetFull/report.json"
DONOR=LB/"geometry-cache"
CACHE=RUN/"geometry-cache"
hp=H.config()["hedge"]
assert (hp["min_iou_to_primary"],hp["max_iou_to_primary"],hp["lambda"])==(.50,.995,.03)
for p,h in [(IDENTITY,c["identity_sha"]),(DIMENSIONS,c["dimensions_sha"]),
            (Path(C.__file__),c["common_sha"]),(Path(C.PROTOCOL),c["protocol_sha"]),
            (Path(H.__file__),"775c64197222b8f89f104a9245fe2b113b8b663e0d0bf2498b8839ae927ee6b1"),
            (Path(H.PROTOCOL),"a80d70130cd7cfa399927840607e2db9e7a48c54b40d3aa1ee114c8091a5d104"),
            (Path(R.__file__),"07728110597f482daae015675b1d4b11e720c3476010dd3c877feb5a64c494da")]:
    assert sha(p)==h,f"Frozen implementation {p.name}"
identity=read(IDENTITY)
ids={Path(n).stem:n for n in identity["official_visible_ids"]}
dims=read(DIMENSIONS)["dimensions"]
assert len(ids)==1000 and set(ids)==set(dims)

def load_bank(path,digest):
    assert sha(path)==digest,"S0 identity"
    b=unpack(read(path))
    assert set(b)==set(ids)
    return b

def adjusted(boxes,ev,size):
    geometry=interpolate(boxes,ev,size,params["strategies"]["S2"],33)
    q=C.iou_pairs(ev["prompt"],ev["sam"])
    q[ev["area"]==0]=1.
    result=[]
    for box,v in zip(geometry,q):
        s=box.confidence
        u=s-.20*max(s-.001,0)*(1-float(np.clip(v,0,1)))
        # Match the historical Agree20 TXT round trip before consuming HS.
        result.append(C.Box(box.category,box.xywh,u))
    return sorted(result,key=lambda b:-b.confidence)

def do_hs(s0,ev,size,prim):
    ref=R.apply_rows(s0,ev,size,{"intensity":.33,"groups":"global"})[0]
    idx=H.align(ref,prim,tol=1e-8)
    assert idx is not None and len(idx)==len(ref),"Missing HS correspondence"
    extra=H.hedges(prim,H.sam_alt(ev)[idx],size,.03,.50,.995)
    final,flags=H.assemble(prim,extra)
    assert final==top_predictions(prim+extra) and all(valid_box(b) for b in final)
    return final,flags

def formatted_primary(boxes,ev,size):
    return [C.Box(row.category,tuple(float(f"{x:.8f}") for x in row.xywh),float(f"{row.confidence:.8f}"))
            for row in adjusted(boxes,ev,size)]


def lb():
    return load_bank(LB/"swin_s0.json.gz",LB_S0)


def tr():
    info=read(RUN/"fusion.json")
    assert (info["exit_code"],info["original_lb_s0_exact_images"],info["original_lb_s0_exact_rows"],
            info["changed_s0_images"],info["reconstructed_changed_rows"],info["selection"]["changed"])==(0,1000,100000,844,3662,3662)
    assert info["lb_s0_sha"]==LB_S0 and info["first_32_vendor_wbf_exact"] is True
    assert info["prior_receipt_sha"]==R1_PINS["complete.json"]
    assert info["prediction_sha256"]==info["prior_s0_sha"]==R1_PINS["p2_s0.json.gz"]
    z=check(RUN/"fixed-seat-audit.json.gz",info["audit_sha"])
    verify_restored_audit(z,ids,want_images=844,want_rows=3662)
    return load_bank(RUN/"p2_s0.json.gz",info["prediction_sha256"])


def replay():
    verify()
    b=lb()
    reports=read(LB/"sam.json")
    assert reports["exit_code"]==0 and reports["model_commit"]==params["model"]["commit"]
    ck=read(LB/"complete.json")["assets"]
    assert ck["sam.json"]==sha(LB/"sam.json")
    with ZipFile(LB/"delivery/results.zip") as z:
        for s,boxes in b.items():
            ev=C.read_evidence(DONOR,s,{"base":b},dims[s])["base"]
            out,_=do_hs(boxes,ev,dims[s],formatted_primary(boxes,ev,dims[s]))
            assert text(out)==z.read(s+".txt"),("Original LB final TXT mismatch",s)
    atomic(RUN/"anchor.json",dict(exit_code=0,original_lb_final_txt_exact_images=1000,lb_zip_sha=BASE_ZIP,
          lb_s0_sha=LB_S0,lb_sam_sha=ck["sam.json"],unchanged_original_61_7_sha=LEFT["zip_sha"]))


def plan_sam():
    parent,b=lb(),tr()
    result={}
    for s,boxes in b.items():
        size=dims[s]
        old={tuple(p) for p in C.to_pixel(parent[s],size)}
        target=[tuple(p) for p in C.to_pixel(boxes,size)]
        missing=[p for p in target if p not in old]
        if missing:result[s]=dict(new_rows=len(missing),new_unique=len(set(missing)))
    atomic(RUN/"prompt-plan.json",dict(images_encoded=len(result),
                 new_rows=sum(x["new_rows"] for x in result.values()),
                 new_unique_prompts=sum(x["new_unique"] for x in result.values()),per_image=result))


def checked_prefix(prior_directory,parent,treated,plan):
    files=cache_manifest(prior_directory,ids,plan)
    for stem in files:
        size=dims[stem]
        v=C.read_evidence(prior_directory,stem,{"base":treated},size)["base"]
        old=C.read_evidence(DONOR,stem,{"base":parent},size)["base"]
        lookup={}
        for j,xy in enumerate(old["prompt"]):lookup.setdefault(tuple(xy),j)
        new={}
        assert all(v[k].shape==old[k].shape and v[k].dtype==old[k].dtype and np.isfinite(v[k]).all()
                   for k in C.FIELDS), ('prefix SAM field contract',stem)
        for j,xy in enumerate(v["prompt"]):
            x=tuple(xy)
            if x in lookup:
                i=j if j<len(old["prompt"]) and tuple(old["prompt"][j])==x else lookup[x]
                assert all(np.array_equal(v[k][j],old[k][i]) for k in C.FIELDS), ('exact donor mismatch in retained partial mask',stem,j)
            elif x in new:
                assert all(np.array_equal(v[k][j],v[k][new[x]]) for k in C.FIELDS), ('inconsistent duplicate SAM prompt',stem,j)
            else:
                new[x]=j
        assert len(new)==plan["per_image"][stem]["new_unique"], ('partial SAM prompt identity',stem)
    return files


def restore_complete_inputs(pref_only=False):
    _,admission,plan=check_prior()
    verify()  # verifies original frozen 61.8 ZIP, 61.7 and signed L/B banks
    if pref_only:
        # Independent same-path QA without any new scoring, model or writing.
        victim=load_bank(PRIOR/"p2_s0.json.gz",PRIOR_HASHES["p2_s0.json.gz"])
        verify_restored_audit(PRIOR/"fixed-seat-audit.json.gz",ids,want_images=844,want_rows=3662)
    else:
        for name in COPY:atomic_copy(PRIOR/name,RUN/name,PRIOR_HASHES[name])
        victim=tr()
    p=checked_prefix(PRIOR/"geometry-cache",lb(),victim,plan)
    result=dict(exit_code=0,full_cpu_assets=PRIOR_HASHES["fusion.json"],prefix_sha256=CACHE_DIGEST,
                prefix_counts=FIRST,needed=FUTURE,prior_projection_s=admission["projected_s"],
                cap_s=CAP,formal_complete_sam=False)
    if not pref_only:
        (CACHE/"images").mkdir(parents=True,exist_ok=False)
        for stem,h in p.items():
            a=C.evidence_path(PRIOR/"geometry-cache",stem)
            atomic_copy(a,C.evidence_path(CACHE,stem),h)
        assert cache_manifest(CACHE,ids,plan)==p
        atomic(RUN/"partial-reuse.json",result)
    else:
        print(json.dumps(result,sort_keys=True),flush=True)


def sam():
    import time
    assert read(RUN/"anchor.json")["original_lb_final_txt_exact_images"]==1000
    b,parent=tr(),lb()
    p=read(RUN/"prompt-plan.json")
    fdvar=os.environ.get("MMD_GPU_LOCK_FD")
    use_gpu=bool(p["new_unique_prompts"])
    assert (fdvar is not None)==use_gpu
    if use_gpu:
        import fcntl
        import torch
        from extract import extract_image,sam2_commit
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        weights=ROOT/"weights/sam2.1_hiera_large.pt"
        assert sha(weights)==c["weights_sha"] and sam2_commit()==params["model"]["commit"] and sha(g1/"extract.py")==c["extract_sha"]
        fd=int(fdvar)
        assert os.path.samestat(os.fstat(fd),os.stat(ext["gpu_lock"]))
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        free,total=torch.cuda.mem_get_info()
        assert free >= max(ext["min_free_gib"],LIM['reserved']/2**30)*2**30
        # Owner's reserved 4.6 GiB is telemetry only; no allocator cap or synthetic OOM.
        torch.cuda.reset_peak_memory_stats()
    reuse=read(RUN/"partial-reuse.json")
    assert reuse["exit_code"]==0 and reuse["prefix_sha256"]==CACHE_DIGEST and not reuse["formal_complete_sam"]
    assert cache_manifest(CACHE,ids,p) and use_gpu
    assert float(os.environ["K_SAM_DEADLINE"])-time.monotonic()>PRIOR_PROJECTION+30
    predictor=None
    structure=np.ones((3,3),int) if ext["component_connectivity"]==8 else None
    counts=Counter(FIRST)
    start=time.monotonic()
    work_elapsed=0.
    started_warning=False
    reserve=0
    for idx,(s,name) in enumerate(ids.items(),1):
        if idx<=PREFIX:continue  # all old prefix rows/masks already checked; no second attempt
        size=dims[s]
        if not use_gpu:break  # direct physical donor reuse at emit if ALL prompts already exist
        prior=C.read_evidence(DONOR,s,{"base":parent},size)["base"]
        lookup={}
        for j,x in enumerate(prior["prompt"]):lookup.setdefault(tuple(x),(prior,j,"lb_cache"))
        points=C.to_pixel(b[s],size)
        missing_rows=[tuple(x) for x in points if tuple(x) not in lookup]
        missing=dict.fromkeys(missing_rows)
        audit=p["per_image"].get(s,dict(new_rows=0,new_unique=0))
        assert (len(missing_rows),len(missing))==(audit["new_rows"],audit["new_unique"])
        if missing:
            t0=time.monotonic()
            if predictor is None:
                predictor=SAM2ImagePredictor(build_sam2(params["model"]["config"],str(weights),device="cuda"))
            file=ROOT/"datasets/Test1000"/name
            ref=identity["files"][name]
            assert file.stat().st_size==ref["bytes"] and sha(file)==ref["sha256"]
            with Image.open(file) as im:
                assert list(im.size)==size
                image=np.array(im.convert("RGB"))
            new,t=extract_image(predictor,image,{"missing":np.array(list(missing),dtype=np.float64)},size,
                                ext["chunk"],ext["stability_offset"],structure)
            for j,k in enumerate(missing):lookup[k]=(new["missing"],j,"new")
            assert int(t["prompts"])==len(missing)
            counts["images_encoded"]+=1
            counts["new_unique_prompts"]+=len(missing)
            work_elapsed+=time.monotonic()-t0
            reserve=torch.cuda.max_memory_reserved()
            if reserve>LIM["reserved"] and not started_warning:
                print("WARN_CUDA_RESERVED_TELEMETRY",reserve,">",LIM["reserved"],flush=True)
                started_warning=True
        aligned=[(prior,j,"lb_cache") if j<len(prior["prompt"]) and tuple(x)==tuple(prior["prompt"][j])
                 else lookup[tuple(x)] for j,x in enumerate(points)]
        ev={"prompt":points}
        for field in C.FIELDS:
            if field!="prompt":
                ev[field]=np.array([e[field][j] for e,j,_ in aligned],dtype=prior[field].dtype).reshape((-1,*prior[field].shape[1:]))
        counts.update("rows_"+src for _,_,src in aligned)
        if missing:
            C.save_evidence(C.evidence_path(CACHE,s),size,{"base":ev},{})
        if idx==2*PREFIX:
            seen_i=counts["images_encoded"]-FIRST["images_encoded"]
            seen_u=counts["new_unique_prompts"]-FIRST["new_unique_prompts"]
            left_i=p["images_encoded"]-counts["images_encoded"]
            left_u=p["new_unique_prompts"]-counts["new_unique_prompts"]
            # Extrapolate the larger measured image/prompt load ratio, not mask-hit row count.
            # A prefix with no misses has no measured throughput; retain conservative cold-SAM receipt bounds.
            measured=work_elapsed*max(left_i/max(seen_i,1),left_u/max(seen_u,1)) if seen_i else 0.
            cold_floor=413.84*max(left_i/1000,left_u/99336)
            projected=1.2*(max(measured,cold_floor)+(time.monotonic()-start-work_elapsed)*(1000-idx)/(idx-PREFIX))+15.
            rem=float(os.environ["K_SAM_DEADLINE"])-time.monotonic()
            pr=dict(images=idx,previous_prefix_images=PREFIX,fresh_images=idx-PREFIX,remaining_s=rem,
                    projected_s=projected,counts=dict(counts),passed=projected<rem)
            atomic(RUN/"sam_admission.json",pr)
            assert pr["passed"],"SAM projected beyond fixed hard budget"
        if idx%250==0:print("SAM",idx,dict(counts),flush=True)
    if use_gpu:
        assert (counts["images_encoded"],counts["new_unique_prompts"],counts["rows_new"])==(p["images_encoded"],p["new_unique_prompts"],p["new_rows"])
    else:
        counts["rows_lb_cache"]=100000
    assert {x.stem for x in (CACHE/"images").iterdir() if x.suffix==".npz"}==set(p["per_image"])
    assert not any(x.name.endswith(".tmp.npz") for x in (CACHE/"images").iterdir())
    assert counts["rows_lb_cache"]+counts["rows_new"]==100000
    atomic(RUN/"sam.json",dict(counts=dict(counts),newly_evaluated=FUTURE,reused_verified_prefix=FIRST,
           partial_prefix_sha256=CACHE_DIGEST,peak_reserved_bytes=reserve,reserved_warning=started_warning,
           reserved_is_telemetry=True,wall_s=time.monotonic()-start,exit_code=0,model_commit=params["model"]["commit"]))


def evidence(s,boxes,parent):
    if s in read_plan["per_image"]:
        return C.read_evidence(CACHE,s,{"base":boxes},dims[s])["base"]
    got=C.read_evidence(DONOR,s,{"base":parent},dims[s])["base"]
    lookup={}
    for j,x in enumerate(got["prompt"]):lookup.setdefault(tuple(x),j)
    p=C.to_pixel(boxes[s],dims[s])
    indices=[j if j<len(got["prompt"]) and tuple(x)==tuple(got["prompt"][j]) else lookup[tuple(x)]
             for j,x in enumerate(p)]
    return {"prompt":p,**{name:x[indices] for name,x in got.items() if name!="prompt"}}

def emit():
    global read_plan
    read_plan=read(RUN/"prompt-plan.json")
    b,parent=tr(),lb()
    k=read(RUN/"sam.json")
    assert k["exit_code"]==0 and k["model_commit"]==params["model"]["commit"]
    assert k["newly_evaluated"]==FUTURE and k["reused_verified_prefix"]==FIRST
    assert set(read_plan["per_image"])=={p.stem for p in (CACHE/"images").glob("*.npz")}
    result={}
    counts=Counter()
    for s,boxes in b.items():
        ev=evidence(s,b,parent)
        prim=formatted_primary(boxes,ev,dims[s])
        result[s],flags=do_hs(boxes,ev,dims[s],prim)
        counts["hedges_in_top100"]+=sum(flags)
        counts["primaries_displaced"]+=len(prim)-(len(flags)-sum(flags))
    dest=RUN/"delivery"
    dest.mkdir(exist_ok=False)
    tmp=dest/"pending.zip"
    write_archive(result,tmp)
    parsed=check_archive(tmp,ids)
    with ZipFile(tmp) as z:
        assert z.testzip() is None and all(z.read(s+".txt")==text(rows) for s,rows in result.items())
    assert set(parsed)==set(ids) and len(parsed)==1000
    with ZipFile(LB/"delivery/results.zip") as original:
        for s,b in parsed.items():
            o=original.read(s+".txt")
            rows0=[x.split() for x in o.splitlines() if x.strip()]
            rows1=[x.split() for x in text(b).splitlines() if x.strip()]
            counts["changed_final_images"]+=int(rows0!=rows1)
            counts["shared_final_class_geometry_rows"]+=sum((Counter(tuple(x[:5]) for x in rows0)&Counter(tuple(x[:5]) for x in rows1)).values())
            counts["shared_final_all_fields_rows"]+=sum((Counter(tuple(x) for x in rows0)&Counter(tuple(x) for x in rows1)).values())
    if not counts["changed_final_images"]:
        tmp.unlink()
        raise RuntimeError("Treatment TXT is identical to the incumbent; no production package.")
    tmp.replace(dest/"results.zip")
    atomic(RUN/"package.json",dict(**counts,exit_code=0,images=1000,classes=12,crc_pass=True,
            zip_path=str(dest/"results.zip"),zip_sha256=sha(dest/"results.zip"),
            boxes=sum(map(len,parsed.values())),max_rows=max(map(len,parsed.values())),submitted=False))

if __name__=='__main__':
    {"reuse":restore_complete_inputs,"preflight_prefix":lambda:restore_complete_inputs(True),"sam":sam,"emit":emit}[sys.argv[1]]()
