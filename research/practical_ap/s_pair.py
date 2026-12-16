"""S-PAIR v1 B700/H1-only runner. No model code, fit, image files or GPU."""
import collections
from dataclasses import replace
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path.cwd()
RUN = ROOT / "runs/research"
CF = RUN / "r26-a-cfmrc-20261216"
CF_SOURCE = "4e75960f1b0867c10fa5f147ef3182820d7f141a"
FA = "4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748"
SPEC = "b3ddd801788f38001404415075f8b9859369b11b"
FILES = {
    "F": ("r19-lf-e0-20261215a/inputs/B.json", "75abddeb667e48ec0f2065b59aae091b17f530c2e5cbe535092d7d3c433f0ddc"),
    "R": ("r20-lgf-20261215a/R/B.json.gz", "a302bed6aabf1ddbc8f37e049430acd7bcfe398435ab6129f07fc2177f4c84c7"),
    "D": ("r20-lgf-20261215a/D/B.json.gz", "51e15e9dd2259de5e5b1b3ad8bacc86d9e7fd43e44a0dd38436a89a252db9cb0"),
    "I": (CF.name+"/real-native.json.gz", "643450c487f42841eb9606ce3eb19f3b0713120eecac6309b863dc683a69fc34"),
    "J": (CF.name+"/real2-native.json.gz", "ad8c6d80bb5408aa3578e42934bc9e784930999f31c7e2908c6602ab6b441b60"),
    "V": (CF.name+"/rgb-native.json.gz", "57304756d5edbaaae50b46999cf50bb14bceaf0e51b307ccc6628cf1d1d00adf"),
    "B_gt": ("c3r-20261214a/B.json", "3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a"),
    "split": ("c3r-20261214a/split.json", "d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3"),
    "H1": (CF.name+"/H1.json", "9356b0f71a32e1ca7a4efa22178e592050fd5755829d63d8f61859d3ee351e7e"),
    "score": (CF.name+"/score.py", "5288e164bdcab83b4608a19e2d820a6598aee9ecac6deb274c46aa7f7bfb5ccd"),
    "prepare": (CF.name+"/prepare.py", "d1af1d190cf0e5f89db110b195818b97297411bd0c416f88c906ab806b945371"),
    "arm": (CF.name+"/arm.py", "85f970af5acb9482ee42d66e77b5d9e90653078d3f7b99c3ca388544f88ac5a0"),
}
CF_KEYS = {"I": ("real", 20261216), "J": ("real2", 20261217), "V": ("rgb", 20261216)}
T = (.50, .75, .90, .95)
COST = time.process_time()
WALL = time.monotonic()
OUT = Path(__file__).resolve().parent

def check(v, *msg):
    if not v:
        raise AssertionError(msg)

def status(*args):
    print(*args, "core_s", round(time.process_time()-COST, 3),
          "wall_s", round(time.monotonic()-WALL, 3), flush=True)

def read(p):
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt") as f:
        return json.load(f)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else sha310(f)

def sha310(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1<<20), b""):
        h.update(b)
    return h.hexdigest()

def write(name, obj):
    p = OUT / name
    tmp = p.with_suffix(".tmp")
    with (gzip.open(tmp,"wt",compresslevel=3) if p.suffix==".gz" else tmp.open("w")) as f:
        json.dump(obj,f,allow_nan=False,default=lambda a:a.tolist(),separators=(",",":") if p.suffix==".gz" else None,
                  indent=None if p.suffix==".gz" else 2)
        f.write("\n")
    check(sum(x.stat().st_size for x in OUT.iterdir() if x.is_file()) < int(.35*2**30), "disk")
    tmp.replace(p)

def admit():
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="", "GPU visible")
    service = CF/"stage1-1797392089591055228.start.exit"
    check("exit 0" in service.read_text().splitlines(), "CF terminal")
    result = read(CF/"result.json")
    check(result["source"]==CF_SOURCE and result["arms"]==["real","rgb","real2","realA"] and
          result["H1_only"] and not result["next_executed"], "CF result")
    identities = {"protocol":SPEC,"CF_verdict":result["verdict"],"CF_result":sha(CF/"result.json"),
                  "CF_exit":sha(service),"CF_payloads":{}, "source_sha":sha(Path(__file__))}
    for k,(p,h) in FILES.items():
        check(sha(RUN/p)==h, "wrong frozen SHA", k)
    identities["inputs"] = FILES
    for lab,(a,seed) in CF_KEYS.items():
        rec = read(CF/f"{a}-done.json")
        p,h = FILES[lab]
        e = rec["exports"]["native"]
        check(rec["arm"]==a and rec["source"]==CF_SOURCE and rec["FA"]==FA and rec["split"]=="H0" and
              rec["seed"]==seed and rec["updates"]==5040 and rec["epoch"]==30 and
              str(RUN/p)==e["path"] and h==e["sha"] and e["images"]==(700 if lab=="I" else 363),
              "wrong endpoint",a)
        identities["CF_payloads"][lab] = {"record":rec, "done_sha":sha(CF/f"{a}-done.json"),
                 "score_sha":sha(CF/f"{a}-score.json"), "aps_sha":sha(CF/f"{a}-aps.npz")}
    ra = read(CF/"realA-done.json")
    check(ra["arm"]=="realA" and ra["epoch"]==30 and ra["updates"]==5040 and ra["source"]==CF_SOURCE and
          ra["FA"]==FA and ra["split"]=="A350dp", "fourth endpoint")
    identities["preserved_realA_done_sha"] = sha(CF/"realA-done.json")
    check(identities["CF_payloads"]["I"]["record"]["init_hash"]==identities["CF_payloads"]["V"]["record"]["init_hash"],
          "same seed init mismatch")
    scene = ROOT/"runs/val/mmd-r4a-scene-reviewed.json"
    check(sha(scene)==read(RUN/FILES["split"][0])["source"],"scene source")
    identities["scene_sha"] = sha(scene)
    write("inputs.json",identities)
    return identities

def ingress(cf, lab, identities):
    path=RUN/FILES[lab][0]
    doc=read(path)
    raw=doc.get("rows",doc)
    st=set(cf.allnames if lab not in "JV" else cf.names)
    check(set(raw)==st and isinstance(raw,dict), "stem set", lab)
    count=sum(map(len,raw.values()))
    if lab in CF_KEYS:
        check(count==identities["CF_payloads"][lab]["record"]["exports"]["native"]["rows"], "rows",lab)
    retained={}
    for s in cf.names:
        rows=raw[s]
        check(all(len(r)==6 and all(math.isfinite(v) for v in r) and 0<=r[0]<=11 and int(r[0])==r[0]
                  and 0<=r[5]<=1 and r[3]>0 and r[4]>0 for r in rows), "bad raw",lab,s)
        boxes=cf.c.E.unpack({s:rows})[s]
        ids={id(b):j for j,b in enumerate(boxes)}
        keep=cf.c.nms([b for b in boxes if b.confidence>=.001],.70)
        retained[s]=[(b,((lab,ids[id(b)]),)) for b in keep]
    status("ingress", lab, len(raw), count)
    return retained

def keyed(rows):
    """Rows with immutable lineage; neither confidence rank nor clipped coords are identity."""
    return {p[0]:b for b,(p,*empty) in rows if not empty}

def matrix(a,b):
    a=np.array([x.xyxy for x in a]); b=np.array([x.xyxy for x in b])
    wh=np.maximum(0, np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    it=wh[...,0]*wh[...,1]
    un=np.prod(a[:,2:]-a[:,:2],axis=1)[:,None]+np.prod(b[:,2:]-b[:,:2],axis=1)[None,:]-it
    return it/un

def link(left,right):
    """Match only permitted same-class rows; confidence is not a matching key."""
    A=sorted(left,key=lambda p:p[1][0][1]); B=sorted(right,key=lambda p:p[1][0][1])
    by_a=collections.defaultdict(list); by_b=collections.defaultdict(list)
    for i,(b,ids) in enumerate(A):
        by_a[b.category].append(i)
    for j,(b,ids) in enumerate(B):
        by_b[b.category].append(j)
    matches={}
    used=set()
    for c,ii in by_a.items():
        jj=by_b[c]
        if not jj:
            continue
        m=matrix([A[i][0] for i in ii],[B[j][0] for j in jj])
        a,b=np.where(m>=.75)
        for k in np.lexsort((b,a,-m[a,b])):
            i,j=ii[a[k]],jj[b[k]]
            if i not in matches and j not in used:
                matches[i]=j;used.add(j)
    return A,B,matches,used

def fused(cf,left,right):
    if left is right:
        return left, {"self":len(left)}
    A,B,m,U=link(left,right)
    out=[]
    for i,(a,aid) in enumerate(A):
        if i in m:
            b,bid=B[m[i]]
            w,z=a.confidence,b.confidence
            coords=(w*np.array(a.xyxy)+z*np.array(b.xyxy))/(w+z)
            out.append((cf.c.box_at(replace(a,confidence=(w+z)/2),coords),aid+bid))
        else:
            out.append((replace(a,confidence=a.confidence/2),aid))
    out.extend((replace(b,confidence=b.confidence/2),bid) for j,(b,bid) in enumerate(B) if j not in U)
    index={id(b):ids for b,ids in out}
    eligible=[b for b,ids in out if b.confidence>=.001]
    kept=cf.c.nms(eligible,.70)
    stat=dict(left=len(A),right=len(B),pairs=len(m),left_only=len(A)-len(m),right_only=len(B)-len(m),
              floor_drop=len(out)-len(eligible),nms_drop=len(eligible)-len(kept),out=len(kept),
              surviving_singleton=sum(len(index[id(b)])==1 for b in kept))
    return [(b,index[id(b)]) for b in kept],stat

def coord_key(b,w):
    return (b.category,b.confidence*w,*np.clip(b.xyxy,0,1))

def pool(cf,streams):
    ww=(2,4,4)
    pred,members,err=cf.c.trace([[b for b,p in s] for s in streams],ww)
    ref=pred[:100]
    check(cf.top_predictions(ref)==ref,"WBF top order validity")
    # Numeric signature only reverses the identity that traced WBF lost.
    # Within each stream any ambiguity is a hard stop, never a best-rank guess.
    index=[{coord_key(b,w):(b,p) for b,p in s} for s,w in zip(streams,ww)]
    xs=[]
    for ci,M in enumerate(members[:100]):
        rows=[]
        for c,q,w,k,*xy in M:
            k=int(k)
            check(len(index[k])==len(streams[k]) and w==ww[k],"WBF ambiguous member")
            b,ids=index[k][(int(c),q,*xy)]
            rows.append((k,float(q),b,ids))
        # The original refs carry the source result from traced WBF byte-for-byte.
        xs.append(rows)
    return ref,xs,err

def fixed(cf,bs,members,delta):
    out=[]
    altered=0
    for b,M in zip(bs,members):
        qsum=sum(r[1] for r in M)
        mod=sum((q*delta.get(ids[0][1],0) for k,q,x,ids in M if k==0), start=0)
        coord=np.array(b.xyxy)+mod/qsum
        if np.any(mod!=0):
            eps=2*np.finfo(np.float32).eps
            check(np.all(coord>=-eps) and np.all(coord<=1+eps) and coord[0]<coord[2] and
                  coord[1]<coord[3],"fixed geometry outside legal boundary",coord)
            nb=cf.c.box_at(b,np.clip(coord,0,1))
            check(b.category==nb.category and b.confidence==nb.confidence,"fixed seat score drift")
            altered+=1
        else:
            nb=b
        out.append(nb)
    check(cf.top_predictions(out)==out,"fixed seat order")
    return out,altered

def donor_delta(A,B):
    left,right,links,_=link(A,B)
    return {left[i][1][0][1]:np.array(right[j][0].xyxy)-left[i][0].xyxy for i,j in links.items()}

def union_delta(a,b):
    return {i:(a.get(i,0)+b.get(i,0))/2 for i in a.keys()|b.keys()}

def row(b):
    return [b.category,*b.xywh,b.confidence]

def sig(ms):
    return tuple(sorted(id for k,q,b,ids in ms for id in ids))

def paired_summ(cf,v):
    return cf.describe(v)

def interp(w,a,b):
    a,b=np.asarray(a,dtype=np.float64),np.asarray(b,dtype=np.float64)
    score=lambda m:w@np.asarray(m,dtype=np.float64)
    n=score(np.ones_like(a))
    s=score(a); t=score(b)
    safe=np.maximum(1,n)
    va=np.maximum(0,score(a*a)-s*s/safe); vb=np.maximum(0,score(b*b)-t*t/safe)
    den=np.sqrt(va*vb)
    corr=np.divide(score(a*b)-s*t/safe,den,out=np.full_like(den,np.nan),where=den>1e-20)
    rms=np.sqrt(np.maximum(0, score((a-b)**2)/safe-((s-t)/safe)**2))
    rms=np.where(n>0,rms,np.nan)
    return corr,rms

def num(v):
    b=v[1:601]; b=b[np.isfinite(b)]
    return dict(point=float(v[0]) if np.isfinite(v[0]) else None,
                ci95=np.quantile(b,[.025,.975]) if len(b)>0 else None,
                valid_draws=len(b))

def native_pairs(cf,pred,led):
    # Every draw uses joint scene weights assembled by the unchanged CF bootstrap.
    gtkeys=[(s,i) for s in cf.names for i,g in enumerate(cf.gt[s])]
    stemid={s:j for j,s in enumerate(cf.names)}
    w=cf.weights[:,[stemid[s] for s,i in gtkeys]]
    n=w.sum(1)
    err={}
    for k in "IJV":
        m=led[k]["winner"][.50]
        err[k]=np.array([(np.array(pred[k][s][m[s,i]].xyxy)-cf.gt[s][i].xyxy)/np.tile(cf.gt[s][i].xywh[2:],2)
                         if (s,i) in m else np.full(4,np.nan) for s,i in gtkeys])
    out={}; saved={}
    for b in "JV":
        key="I"+b; out[key]={"strict":{}, "error":{}}
        for t in T:
            a0=np.array([p in led["I"]["winner"][t] for p in gtkeys])
            a1=np.array([p in led[b]["winner"][t] for p in gtkeys])
            both=w@(a0&a1); aa=w@(a0&~a1); bb=w@(a1&~a0); miss=n-aa-bb-both
            ratio=lambda x,y:np.divide(x,y,out=np.full(len(x),np.nan),where=y>0)
            phi,_=interp(w,~a0,~a1)
            rt=dict(shared=num(both),I_only=num(aa),other_only=num(bb),both_miss=num(miss),
                    I_rescues_other=num(ratio(aa,n-both-bb)),other_rescues_I=num(ratio(bb,n-both-aa)),
                    miss_phi=num(phi), dimensions=["stem","GT_original_index"])
            covs=[{p for p in led[k]["coverage"][t]} for k in ("I",b)]
            rt["any_candidate_coverage"]=dict(I=len(covs[0]),other=len(covs[1]),shared=len(covs[0]&covs[1]),
                                              I_only=len(covs[0]-covs[1]),other_only=len(covs[1]-covs[0]))
            out[key]["strict"][str(t)] = rt
            for k,v in (("I_only",aa),("other_only",bb),("miss_phi",phi),
                        ("I_rescues_other",ratio(aa,n-both-bb)),("other_rescues_I",ratio(bb,n-both-aa))):
                saved[key,t,k]=v
        for name,mask in (("paired",np.isfinite(err["I"][:,0])&np.isfinite(err[b][:,0])),
                          ("all_three",np.isfinite(err["I"][:,0])&np.isfinite(err["J"][:,0])&np.isfinite(err["V"][:,0]))):
            x=err["I"][mask];y=err[b][mask];ws=w[:,mask]
            oo=[]
            for j in range(4):
                corr,drms=interp(ws,x[:,j],y[:,j])
                r1=interp(ws,x[:,j],np.zeros(len(x)))[1]
                r2=interp(ws,y[:,j],np.zeros(len(y)))[1]
                oo.append(dict(pearson=num(corr),centered_error_RMS_I=num(r1),centered_error_RMS_other=num(r2),
                               centered_difference_RMS=num(drms)))
                saved[key,name,f"corr_{j}"]=corr
                saved[key,name,f"rms_{j}"]=drms
            out[key]["error"][name]=dict(n=int(mask.sum()),edges=oo)
    out["paired_contrasts_IJ_minus_IV"]={}
    for _,point,k in [t for t in saved if t[0]=="IJ"]:
        # The 'paired' geometry comparison has different support; common-support also reported.
        out["paired_contrasts_IJ_minus_IV"][f"{point}_{k}"] = num(saved["IJ",point,k]-saved["IV",point,k])
    return out

def events(led,sigmap,z,left,right,native_left,native_right):
    out={}
    def identity(arm,key,t):
        st=key[0]
        return tuple(sigmap[arm][st][led[arm]["winner"][t][key]])
    for t in T:
        mt={k:set(led[k]["winner"][t]) for k in (z,left,right,native_left,native_right)}
        A,B,C=(mt[k] for k in (left,right,z))
        bundle=dict(left_unique=len(A-B),right_unique=len(B-A),
                    left_unique_kept=len((A-B)&C),right_unique_kept=len((B-A)&C),
                    new_neither=len(C-(A|B)),lost_both=len((A&B)-C))
        for k,other,origin,peer in ((left,right,native_left,native_right),(right,left,native_right,native_left)):
            prior=mt[k]; unique=mt[origin]-mt[peer]
            shared=C&prior
            # The seat identity for fixed arms is exactly the immutable original cluster.
            # For real replay, both unchanged cluster and shared source-line lineage are reported.
            orig={(g[0],identity(k,g,t)):g for g in prior}
            new={(g[0],identity(z,g,t)):g for g in C}
            check(len(orig)==len(prior) and len(new)==len(C),"nonunique one-to-one seat identities",z,k,t)
            same=orig.keys()&new.keys()
            bundle[k]=dict(hits=len(prior),revived=len(C-prior),damaged=len(prior-C),net=len(C)-len(prior),
                           damage_rate=(len(prior-C)/len(prior) if prior else None),
                           shared_gt_changed_cluster=sum(identity(k,g,t)!=identity(z,g,t) for g in shared),
                           shared_gt_no_common_source_row=sum(not set(identity(k,g,t))&set(identity(z,g,t)) for g in shared),
                           same_cluster_gt_takeover=sum(orig[a]!=new[a] for a in same),
                           native_unique=len(unique),native_unique_other_pool_already_hit=len(unique&mt[other]),
                           native_unique_other_pool_missing_discounted=len(unique-mt[other]),
                           native_unique_missing_recovered=len((unique-mt[other])&C))
        out[str(t)]=bundle
    return out

def assess(cf,arr,ledger,sigmap):
    a=arr
    max3=lambda h,x,y,z:a[h]-np.maximum.reduce([a[x],a[y],a[z]])
    s=max3("PS","PI","PJ","PF");x=max3("PX","PI","PV","PF")
    strict=lambda v:v[:,:,[9,10]].mean(2) # AP90 and AP95 columns
    sw=strict(a["GS"])-np.maximum(strict(a["GI"]),strict(a["GJ"]))
    xw=strict(a["GX"])-np.maximum(strict(a["GI"]),strict(a["GV"]))
    def col(v):
        return np.repeat(v[:,:,None],11,axis=2)
    simple={b:paired_summ(cf,a["PS"]-a[b]) for b in ("PI","PJ","PF")}
    gates={"point_ge_.10":s[0,0,0]>=.1, "all_simple_lower_positive":all(v["mAP12"]["ci95"][0,0]>0 for v in simple.values()),
           "four_positive_folds":int((s[0,601:606,0]>0).sum())>=4, "mAP10_positive":s[1,0,0]>0}
    for b in ("PI","PJ","PF"):
        v=a["PS"][0,0]-a[b][0,0]
        gates[b+"_AP50_safe"]=v[1]>=-.10
        gates[b+"_AP95_safe"]=v[10]>=-.10
        gates[b+"_AP90_95_sum_nonnegative"]=v[9]+v[10]>=0
    ev={z:events(ledger,sigmap,z,l,r,"I",b) for z,l,r,b in
        (("PS","PI","PJ","J"),("PX","PI","PV","V"),("GS","GI","GJ","J"),("GX","GI","GV","V"))}
    gg={}
    for b in ("GI","GJ"):
        v=a["GS"]-a[b]
        gg[b+"_mAP12_positive"]=v[0,0,0]>0
        gg[b+"_strict_positive_CI"]=np.quantile(strict(v)[0,1:601],.025)>0
        gg[b+"_damage_safe"]=all(ev["GS"][str(t)][b]["damage_rate"] is not None and
                                 ev["GS"][str(t)][b]["damage_rate"]<=.05 for t in (.90,.95))
    gap=paired_summ(cf,col(sw-xw))
    return dict(g_S=paired_summ(cf,s),g_X=paired_summ(cf,x),g_S_minus_g_X=paired_summ(cf,s-x),
                PS_minus_PX=paired_summ(cf,a["PS"]-a["PX"]),PS_simple=simple,
                PX_simple={b:paired_summ(cf,a["PX"]-a[b]) for b in ("PI","PV","PF")},
                geo_simple={k:paired_summ(cf,a[z]-a[b]) for z,b,k in
                            (("GS","GI","GS-GI"),("GS","GJ","GS-GJ"),("GX","GI","GX-GI"),("GX","GV","GX-GV"))},
                geo_strict_S_vs_X=gap, investment_gates={k:bool(v) for k,v in gates.items()},
                geometry_gates={k:bool(v) for k,v in gg.items()},
                same_pair_geo_S_exceeds_X=bool(gap["mAP12"]["point"][0]>0 and gap["mAP12"]["ci95"][0,0]>0),
                investment_pass=bool(all(gates.values())), geometry_pass=bool(all(gg.values())),events=ev)

def main():
    identities=admit()
    sys.path.insert(0,str(CF))
    import score as cf
    check(Path(cf.__file__).resolve()==CF/"score.py","score import identity")
    check(len(cf.allnames)==len(set(cf.allnames))==700 and len(cf.names)==len(set(cf.names))==363 and
          cf.weights.shape==(751,363) and len(cf.scenes)==145, "CF splits")
    count=collections.Counter(g.category for s in cf.names for g in cf.gt[s])
    check([count[c] for c in range(12)]==[950,39,604,168,165,97,274,8,226,48,69,0], "H1 GT counts")
    hh=read(RUN/FILES["H1"][0]); stems={v["id"]:Path(v["file_name"]).stem for v in hh["images"]}
    dims={v["id"]:(v["width"],v["height"]) for v in hh["images"]}; seen=collections.Counter()
    for g in hh["annotations"]:
        iid=g["image_id"]; s=stems[iid]; w,h=dims[iid]; x,y,bw,bh=g["bbox"]
        target=cf.gt[s][seen[s]]; seen[s]+=1
        check(target.category==g["category_id"] and target.xywh==((x+bw/2)/w,(y+bh/2)/h,bw/w,bh/h),"H1 labels",s)
    check(all(seen[s]==len(cf.gt[s]) for s in cf.names),"H1 label counts all")
    banks={k:ingress(cf,k,identities) for k in "FIJVRD"}
    pred={k:{s:cf.top_predictions([b for b,p in banks[k][s]]) for s in cf.names} for k in "FIJV"}
    scores={}; led={}; report={}
    def evaluate(k):
        v=led[k]=cf.ledger.eval_exact(cf.gt,pred[k])
        scores[k]=cf.aps(pred[k])
        truth=np.r_[100*v["metrics"]["mAP50-95"],100*np.array(list(v["metrics"]["by_iou"].values()))]
        check(np.max(abs(truth-scores[k][0,0]))<1e-8,"resample parity",k)
        report[k]=dict(E05=v["metrics"], paired=paired_summ(cf,scores[k]))
        status("AP",k,*scores[k][:,0,0])
    for k in "FIJV":
        evaluate(k)
        if k=="F":
            history=np.load(CF/"ref-aps.npy",allow_pickle=False)
            check(abs(scores[k][0,0,0]-40.2570573909986)<1e-8,"reference endpoint AP")
        else:
            with np.load(CF/f"{CF_KEYS[k][0]}-aps.npz",allow_pickle=False) as h:
                history=h["native"]
        check(history.shape==(2,751,11) and np.max(abs(history-scores[k]))<1e-8,"history drift",k)
    write("admission.json",dict(passed=True,endpoints={k:scores[k][:,0,0] for k in "FIJV"}, H1=len(cf.names),scenes=cf.scenes))
    pair_summary=native_pairs(cf,pred,led)
    signature={k:{} for k in ("PF","PI","PJ","PV","PS","PX","GI","GJ","GV","GS","GX")}
    pairtable={}; flow={}; traces={}; changes=collections.Counter(); attrs=collections.defaultdict(collections.Counter)
    errmax=0
    for j,s in enumerate(cf.names):
        r,d=banks["R"][s],banks["D"][s]
        native={k:banks[k][s] for k in "FIJV"}
        native["S"],m=fused(cf,native["I"],native["J"])
        native["X"],x=fused(cf,native["I"],native["V"])
        attrs["S"].update(m);attrs["X"].update(x)
        check(fused(cf,native["I"],native["I"])[0]==native["I"],"self")
        flow[s]=dict(S=m,X=x)
        ds={k:donor_delta(native["F"],native[k]) for k in "IJV"}
        ds["S"]=union_delta(ds["I"],ds["J"]);ds["X"]=union_delta(ds["I"],ds["V"])
        pairtable[s]={k:[(a[i][1],b[v][1]) for i,v in match.items()] for k,aa,bb in
                      (("S",native["I"],native["J"]),("X",native["I"],native["V"]),
                       *((k,native["F"],native[k]) for k in "IJV")) for a,b,match,u in (link(aa,bb),)}
        traces[s]={}
        allpair={}
        for k,f in native.items():
            z="P"+k
            pred.setdefault(z,{})
            pred[z][s],members,err=pool(cf,(f,r,d))
            errmax=max(errmax,err)
            check(len({sig(M) for M in members})==len(members),"duplicate cluster identity",s,z)
            signature[z][s]=[sig(M) for M in members]
            traces[s][z]=[[[src,q,ids] for src,q,b,ids in M] for M in members]
            if k=="F":
                for k2,delta in ds.items():
                    g="G"+k2
                    pred.setdefault(g,{})
                    pred[g][s],n=fixed(cf,pred[z][s],members,delta)
                    signature[g][s]=signature[z][s]
                    changes[g]+=n
                z0,_=fixed(cf,pred[z][s],members,{})
                check(z0==pred[z][s],"identity geometry")
        for z,labs in (("PS",("PF","PI","PJ")),("PX",("PF","PI","PV"))):
            cur=set(signature[z][s]); new={r for sig0 in cur for r in sig0}
            for b in labs:
                bef=set(signature[b][s]); prior={r for sig0 in bef for r in sig0}
                allpair[z+"-"+b]=dict(seats_new=len(cur-bef),seats_gone=len(bef-cur),
                                       retained_orig_member=len(prior&new),old_members_lost=len(prior-new))
        flow[s]["pool"]=allpair
        if (j+1)%120==0: status("replay",j+1,len(cf.names))
    for k in "SX":
        pred[k]={s:cf.top_predictions([b for b,ids in fused(cf,banks["I"][s],banks["J" if k=="S" else "V"][s])[0]])
                 for s in cf.names}
    for k in ("S","X","PF","PI","PJ","PV","PS","PX","GI","GJ","GV","GS","GX"):
        evaluate(k)
    out=assess(cf,scores,led,signature)
    out.update(scores=report,native_pair=pair_summary,paired_input_flow=attrs,geometry_changed_seats=changes,WBF_max_lib_drift=errmax,
               scope=dict(images=363,scenes=145,gt=2648,source_protocol=SPEC),units=dict(E05="fraction",paired_AP="pp"),
               service=dict(cpu_s_in_python=time.process_time()-COST,wall_s_in_python=time.monotonic()-WALL))
    np.savez_compressed(OUT/"ap_arrays.npz",**scores)
    write("unlabeled_pairs.json.gz",pairtable)
    write("flow.json.gz",flow)
    write("cluster_origins.json.gz",traces)
    write("predictions.json.gz",{k:{s:[row(b) for b in v] for s,v in p.items()} for k,p in pred.items()})
    write("winning_gt.json.gz",{k:{str(t):dict(winner=[(s,i,x) for (s,i),x in l["winner"][t].items()],
                                                coverage=sorted(l["coverage"][t])) for t in l["winner"]} for k,l in led.items()})
    write("result.json",out)
    status("done","investment",out["investment_pass"],"geometry",out["geometry_pass"])

if __name__=="__main__":
    main()
