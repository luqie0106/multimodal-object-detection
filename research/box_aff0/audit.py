#!/usr/bin/env python3
"""BOX-AFF0 v1: CPU-only topology support; no trained model and no masks emitted."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from collections import Counter, defaultdict
import struct
import time

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path.cwd()
JOB = Path(__file__).resolve().parent.parent
APPROVAL = "Sentinel_2c6d4a10838081919e7b55c8bd753bd8"
BASE = Path("runs/research/c3r-20261214a")
A = BASE / "A.json"
ANAMES = BASE / "A-manifest.txt"
R4 = Path("runs/val/mmd-r4a-scene-reviewed.json")
CFG = BASE / "cfg/ecdet/ecdet_x_tx_1024_mmd.yml"
FORMAL = BASE / "cfg/ecdet/ecdet_x_tx_1024_mmd_formal.yml"
SOURCES = {
    A: "69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665",
    ANAMES: "98422525e17fdd0594de57fd44feb60a7c3b7154d25d19e45a5ad3587763f09e",
    R4: "2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2",
    CFG: "7ee8a1a0d69b3f6b7de9334e14a05fc7ffff344323282b001ad6225bd50db538",
    FORMAL: "463f51b9594cc0219f8716073aa8e43952607d4ef0b70699556942928fd779f0",
}
IMAGES = (ROOT / "datasets/Train2000/visible").resolve()
N = 24
PAD = 2
SIDE = 28
CELLS = N*N
SEED = "BOX-AFF0-v1-20261216"
F32 = struct.Struct("<f")
XYZ = np.array([[.4124564,.3575761,.1804375],
                [.2126729,.7151522,.0721750],
                [.0193339,.1191920,.9503041]], dtype=np.float64)
POS = np.arange(-PAD, N+PAD, dtype=np.float64)+.5
G = np.arange(SIDE*SIDE).reshape(SIDE,SIDE)
IN = np.zeros((SIDE,SIDE),dtype=bool)
IN[PAD:-PAD,PAD:-PAD] = True
OUT = ~IN.ravel()
EDGE = []
for dy, dx in ((0,1),(1,-1),(1,0),(1,1)):
    yy, xx = np.indices((SIDE,SIDE))
    nb_y, nb_x = yy+dy, xx+dx
    keep=(nb_y<SIDE)&(nb_x>=0)&(nb_x<SIDE)
    v,w=G[keep],G[nb_y[keep],nb_x[keep]]
    keep=~(OUT[v] & OUT[w])
    EDGE.append((v[keep],w[keep]))
V,W=np.concatenate([x[0] for x in EDGE]),np.concatenate([x[1] for x in EDGE])


def need(cond, msg):
    if not cond:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def out(name, payload):
    p=JOB/name
    t=p.with_suffix(".tmp")
    with t.open("x") as f:
        json.dump(payload,f,indent=2,sort_keys=True,allow_nan=False,ensure_ascii=False)
        f.write("\n")
        f.flush(); os.fsync(f.fileno())
    t.rename(p)


def read(p):
    raw=p.read_bytes()
    need(sha(raw)==SOURCES[p],f"asset SHA256 mismatch: {p}")
    return raw


def groups_for_a(raw, stems):
    # Same A-only R4 map extraction used by the archived A0 audit.
    block=re.search(rb'(?ms)^  "scene_groups": \{\n(.*?)^  \}',raw)
    need(block is not None,"R4 group block missing")
    wanted={json.dumps(s,ensure_ascii=False).encode():s for s in stems}
    ans={}
    for line in block.group(1).splitlines():
        k, sep, v=line.strip().partition(b": ")
        if sep and k in wanted:
            s=wanted[k]
            need(s not in ans,"duplicate A scene mapping")
            ans[s]=json.loads(v.rstrip(b","))
    need(set(ans)==set(stems) and all(isinstance(x,str) and x for x in ans.values()),"A scene identity")
    need(len(set(ans.values()))==318,"A scene count mismatch")
    return ans


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def boxes(ann,w,h):
    x,y,bw,bh=(f32(z) for z in ann["bbox"])
    need(all(math.isfinite(z) for z in (x,y,bw,bh)),"nonfinite A rectangle")
    raw=(x,y,f32(x+bw),f32(y+bh))
    clip=tuple(min(hi,max(0,a)) for a,hi in zip(raw,(w,h,w,h)))
    s=(f32(1024/w),f32(1024/h))*2
    scaled=tuple(f32(a*r) for a,r in zip(clip,s))
    return raw,clip,scaled,tuple(float(t) for t in ann["bbox"][2:])


def valid(b,w,h):
    x,y,r,d=b
    a,c=f32(r-x),f32(d-y)
    return a>=1 and c>=1 and f32(a*c)>=1 and 0<=x<=r<=w and 0<=y<=d<=h


def intersect(x,y):
    return min(x[2],y[2])>max(x[0],y[0]) and min(x[3],y[3])>max(x[1],y[1])


def eligible(a, ann, all_boxes, w, h):
    raw,clip,g,wh=a
    x,y,r,d=g
    cw,ch=(r-x)/N,(d-y)/N
    if ann.get("iscrowd",0)!=0 or ann.get("ignore",0)!=0:
        return "ignore_or_crowd"
    if not valid(clip,w,h) or not valid(g,1024,1024):
        return "native_sanitize"
    if raw!=clip:
        return "source_box_truncated"
    if min(wh)<16:
        return "source_short_side_lt16"
    if min(r-x,d-y)<24:
        return "resize_short_side_lt24"
    outer=(x-PAD*cw,y-PAD*ch,r+PAD*cw,d+PAD*ch)
    if not (0<=outer[0]<outer[2]<=1024 and 0<=outer[1]<outer[3]<=1024):
        return "ring_outside_image"
    for other_id,b in all_boxes:
        if other_id!=ann["id"] and intersect(outer,b):
            return "ring_or_box_overlaps_other_gt"
    return None


def samples(rgb,b):
    x,y,r,d=b
    a,c=(r-x)/N,(d-y)/N
    result=np.zeros((SIDE,SIDE,3),dtype=np.float64)
    for i,j in ((-.25,-.25),(-.25,.25),(.25,-.25),(.25,.25)):
        # Coordinates are continuous edges; colour samples live at half centres.
        sx=np.clip(x+(POS+i)*a-.5,0,1023)
        sy=np.clip(y+(POS+j)*c-.5,0,1023)
        ix,iy=sx.astype(np.intp),sy.astype(np.intp)
        jx,jy=np.minimum(ix+1,1023),np.minimum(iy+1,1023)
        fx=(sx-ix)[None,:,None]; fy=(sy-iy)[:,None,None]
        top=(1-fx)*rgb[iy[:,None],ix]+fx*rgb[iy[:,None],jx]
        bottom=(1-fx)*rgb[jy[:,None],ix]+fx*rgb[jy[:,None],jx]
        result+=(1-fy)*top+fy*bottom
    return result.reshape(-1,3)/1020.


def rgb_to_lab(color):
    lin=np.where(color<.04045,color/12.92,((color+.055)/1.055)**2.4)
    t=(lin@XYZ.T)/[.95047,1.,1.08883]
    c=6./29.
    f=np.where(t>c**3,np.cbrt(t),t/(3*c*c)+4./29.)
    return np.stack((116*f[:,1]-16,500*(f[:,0]-f[:,1]),200*(f[:,1]-f[:,2])),axis=1)


def graph(lab):
    # e^(-distance/2)>=.3; equivalently distance <= -2 log(.3).
    delta=lab[V]-lab[W]
    sure=np.einsum("ij,ij->i",delta,delta)<=(-2*math.log(.3))**2
    v,w=V[sure],W[sure]
    conn=coo_matrix((np.ones(len(v),dtype=np.uint8),(v,w)),shape=(SIDE*SIDE,SIDE*SIDE))
    _,membership=connected_components(conn.tocsr(),directed=False)
    seed=np.zeros(SIDE*SIDE,dtype=bool)
    seed[membership[OUT]]=True
    c=seed[membership].reshape(SIDE,SIDE)[PAD:-PAD,PAD:-PAD]
    u=~c
    cc=int(c.sum())
    sym=int(np.count_nonzero(c!=c[::-1,::-1]))
    rows_cols=bool(np.all(u.any(axis=0)) and np.all(u.any(axis=1)))
    cut=int(np.count_nonzero(OUT[v]!=OUT[w]))
    need(bool(cut)==bool(cc),"ring connectivity witness disagrees with crossing edges")
    checks=dict(connected_min=cc*10>=CELLS,
                unconnected_min=(CELLS-cc)*5>=CELLS,
                projection_feasible=rows_cols,reflection_difference=sym*10>=CELLS)
    return checks,dict(cells_connected=cc,cells_unconnected=CELLS-cc,
                       selected_edges=int(len(v)),crossing_edges=cut,mirror_diff_cells=sym)


def plan(images, by_i):
    strata=defaultdict(list)
    for im in images:
        k=("short_le360" if min(im["width"],im["height"])<=360 else "short_gt360",
           "gt_le8" if len(by_i[im["id"]])<=8 else "gt_gt8")
        strata[k].append(im)
    key=lambda im:sha((SEED+"\0"+im["file_name"]).encode())
    for v in strata.values():
        v.sort(key=key)
    pilot=sorted((im for v in strata.values() for im in v[:8]),key=key)
    known={im["id"] for im in pilot}
    pilot+=sorted((im for im in images if im["id"] not in known),key=key)[:32-len(pilot)]
    known={im["id"] for im in pilot}
    remain=sorted((im for im in images if im["id"] not in known),key=key)
    return pilot+remain,{im["id"]:"/".join(k) for k,v in strata.items() for im in v}


def cg():
    need(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CUDA is not hidden")
    need(len(os.sched_getaffinity(0))==1,"not pinned to one CPU")
    root=Path("/sys/fs/cgroup")/next(x[3:].lstrip("/") for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::"))
    need((root/"memory.max").read_text().strip()==str(2*2**30),"cgroup RAM limit")
    need((root/"memory.swap.max").read_text().strip()=="0","swap limit")
    need(len(os.listdir("/proc/self/task"))==1,"numerical stack spawned threads")
    return root


def main():
    init_wall,init_cpu=time.monotonic(),time.process_time()
    root=cg()
    decision="STOP_SUPPORT"
    a=json.loads(read(A))
    names={x["id"]:x["name"] for x in a["categories"]}
    need(names==dict(enumerate(("person","boat","animal","seat","sign","bicycle","car","ball","light","garbage can","uav","tricycle"))),"class identity")
    filenames=[im["file_name"] for im in a["images"]]
    manifest=read(ANAMES).decode().splitlines()
    need(len(filenames)==len(set(filenames))==len(manifest)==700 and set(filenames)==set(manifest),"A image manifest identity")
    need(all(Path(n).name==n and Path(n).suffix.lower() in {".png",".jpg",".jpeg"} for n in filenames),"unsafe A filename")
    need(len({Path(n).stem for n in filenames})==700,"duplicate filename stem")
    scenes=groups_for_a(read(R4),{Path(n).stem for n in filenames})
    need(all(im["width"]>0 and im["height"]>0 for im in a["images"]),"invalid original dimensions")
    ids={im["id"] for im in a["images"]}
    need(len(ids)==700,"duplicate image ids")
    by_i=defaultdict(list)
    seen=set()
    for an in a["annotations"]:
        need(an["id"] not in seen and an["image_id"] in ids and an["category_id"] in names,"A GT identity")
        seen.add(an["id"]); by_i[an["image_id"]].append(an)
    need(len(seen)==5093,"A GT count")
    read(CFG);read(FORMAL)
    order,stratum=plan(a["images"],by_i)
    counts, dims, graphs, reasons, bucket=Counter(),defaultdict(Counter),Counter(),Counter(),Counter()
    checks_failed=Counter()
    supported_scenes=set()
    cpu_s, wall_s, done_s, sizes=Counter(),Counter(),Counter(),Counter(stratum.values())
    img_sha={}
    preflight=None
    for i,im in enumerate(order):
        if time.process_time()-init_cpu>282 or time.monotonic()-init_wall>397:
            decision="STOP_COST";break
        c0,t0=time.process_time(),time.monotonic()
        key=im["id"]
        nm=im["file_name"]
        p=(IMAGES/nm).resolve(strict=True)
        need(p.parent==IMAGES and p.name==nm,"RGB input escaped official visible root")
        raw=p.read_bytes()
        with Image.open(io.BytesIO(raw)) as src:
            need(src.size==(im["width"],im["height"]),"original RGB dimension mismatch: "+nm)
            need(src.format in {"JPEG","PNG"},"unexpected official RGB format")
            # Resize(value) is native PIL bilinear on the full image, no letterbox.
            rgb=np.asarray(src.convert("RGB").resize((1024,1024),resample=Image.Resampling.BILINEAR))
        need(rgb.shape==(1024,1024,3) and rgb.dtype==np.uint8,"canonical RGB/coordinate bridge")
        img_sha[nm]=sha(raw)
        del raw
        annotations=by_i[key]
        mapped=[boxes(an,im["width"],im["height"]) for an in annotations]
        occupied=[]
        for an,(_,b,g,_) in zip(annotations,mapped):
            if b[2]>b[0] and b[3]>b[1]:
                # Exclusions include others dropped by sanitize, any class/crowd.
                occupied.append((an["id"],g))
        for an,b in zip(annotations,mapped):
            counts["targets_seen"]+=1
            what=names[an["category_id"]]
            w,h=b[3]
            area=w*h
            size="small" if area<32*32 else "middle" if area<96*96 else "large"
            tag=(what,"size/"+size,"short_src/"+("lt8" if min(w,h)<8 else "8to16" if min(w,h)<16 else "ge16"),"all")
            for t in tag: dims[t]["seen"]+=1
            bad=eligible(b,an,occupied,im["width"],im["height"])
            if bad:
                reasons[bad]+=1
                for t in tag: dims[t][bad]+=1
                continue
            counts["graphs"]+=1
            for t in tag: dims[t]["graphs"]+=1
            gates,stat=graph(rgb_to_lab(samples(rgb,b[2])))
            graphs.update(stat)
            counts["full_box_incompatible_graphs"]+=int(stat["crossing_edges"]>0)
            counts["projection_feasible_graphs"]+=int(gates["projection_feasible"])
            fails=[tag for tag,passed in gates.items() if not passed]
            if fails:
                checks_failed.update(fails)
                for t in tag:
                    for fail in fails: dims[t]["fail_"+fail]+=1
                continue
            counts["supported"]+=1
            bucket[size]+=1
            supported_scenes.add(scenes[Path(nm).stem])
            for t in tag: dims[t]["supported"]+=1
        k=stratum[key]
        cpu_s[k]+=time.process_time()-c0; wall_s[k]+=time.monotonic()-t0; done_s[k]+=1
        del rgb
        if i==31:
            cpu_proj=(time.process_time()-init_cpu+sum(cpu_s[k]/done_s[k]*(n-done_s[k]) for k,n in sizes.items()))*1.2+8
            wall_proj=(time.monotonic()-init_wall+sum(wall_s[k]/done_s[k]*(n-done_s[k]) for k,n in sizes.items()))*1.2+12
            preflight=dict(images=32, stratum_sizes=dict(sizes), pilot_by_stratum=dict(done_s),
                           pilot_cpu_s=dict(cpu_s),pilot_wall_s=dict(wall_s),projected_cpu_s=cpu_proj,projected_wall_s=wall_proj,
                           classed_gates_unchanged=True, passed=cpu_proj<=292 and wall_proj<=405)
            out("preflight.json",preflight)
            if not preflight["passed"]:
                decision="STOP_COST";break
    full=len(img_sha)==700
    classes=[c for c in names.values() if dims[c]["supported"]>=30]
    gate=dict(enough_gt=counts["supported"]>=1000,enough_scenes=len(supported_scenes)>=100,
              enough_classes=len(classes)>=6,enough_middle=bucket["middle"]>=400)
    if full and decision!="STOP_COST":
        need(counts["targets_seen"]==5093,"not all A GT visited")
        decision="PASS_PROPOSAL_ONLY" if all(gate.values()) else "STOP_SUPPORT"
    need((root/"memory.swap.current").read_text().strip()=="0","swap observed")
    cpu=time.process_time()-init_cpu
    wall=time.monotonic()-init_wall
    if cpu>286 or wall>400:
        decision="STOP_COST"
    source=os.environ["FROZEN_SHA"]
    need(bool(re.fullmatch("[0-9a-f]{40}",source)),"frozen execution SHA")
    dig=sha("".join(f"{name}\t{h}\n" for name,h in sorted(img_sha.items())).encode())
    out("result.json",dict(experiment="BOX-AFF0 v1",source=source,approval=APPROVAL,
        scope="Only official A700 RGB, rectangles and A scene map; no masks, fitting, training or scoring",
        interpretation="Topology non-triviality and feasibility only; unknown correctness of latent foreground and no expected or actual AP result",
        decision=decision,coverage_gate=gate if full else None,classes_with_min_support=classes,
        images_checked=len(img_sha),image_name_and_file_sha256_digest=dig,
        input_identity_sha256={str(p):v for p,v in SOURCES.items()},supported_scenes=len(supported_scenes),
        counts=dict(counts),supported_size_bins=dict(bucket),strata_counts=dict(done_s),strata_details=dims,
        exclusions=dict(reasons),graph_failures=dict(checks_failed),graph_totals=dict(graphs),
        preflight=preflight,cpu_seconds=cpu,wall_seconds=wall,gpu_seconds=0))
    print(decision,len(img_sha),dict(counts),len(supported_scenes),gate,flush=True)


if __name__=="__main__":
    main()
