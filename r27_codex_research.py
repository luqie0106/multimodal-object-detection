"""R27 Codex: scene OOF identity-relative selection and fixed-pool quality ranking.

No detector/image access. Only private R27 output is written. All model choices frozen
before evaluating any new predictions. Set BLAS/OpenMP CPU limits before imports.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from e05_competition_eval import Box, IOU_THRESHOLDS, score_competition
from r24_data import read, save, sha, unpack, write_predictions
from r9_cpu.util import iou_matrix

ROOT = Path("runs/research/mmd-r27-codex")
PUBLIC = Path("runs/val/mmd-r26-local")
KEYS = ("mAP50-95", "AP50", "AP75", "AP90", "AP95")
CONFIG = dict(seed=27, folds=5, architectures=["select","rank"],
    modes=dict(G0="geometry without LQE, usable before native transfer",G="geometry + existing LQE",N="G + true new distribution features",S="G + partition-local shuffled new distribution features"),
    model=dict(max_iter=120, learning_rate=.06, max_leaf_nodes=15,
               min_samples_leaf=80,l2_regularization=10.,early_stopping=False,random_state=27),
    selection_min_gain=.01, proposals=["best_weighted_DEIMv2_member","leave_DEIMv2_out"],
    selection_target="mean piecewise-linear IoU threshold utility delta vs fixed identity-bound GT; no GT switch",
    ranking_target="mean of original Identity official greedy TP indicators at ten thresholds",
    score_mapping="clip(prediction,0,1)*.998+.001+1e-10*oldscore; original coordinates and pool",
    shuffle="query identity within each outer partition; same dominant native class, same predicted size preferred; cross scene; all occurrences share donor",
    bootstrap_repetitions=300, bootstrap_seed=20261124,
    stop="Exactly two architectures x G/N/S; no outer score driven retuning; no production authorization")


def metric(pred, truth):
    s = score_competition(truth,pred)
    return dict(s,AP50=s["mAP50"],AP90=s["by_iou"]["0.90"],AP95=s["by_iou"]["0.95"])


def utility(q):
    return np.clip((np.asarray(q)[...,None]-IOU_THRESHOLDS)/.05+.5,0,1).mean(-1)


def box(xy, old, score=None):
    x1,y1,x2,y2=np.clip(xy,0,1)
    return Box(old.category,((x1+x2)/2,(y1+y2)/2,x2-x1,y2-y1),old.confidence if score is None else score)


def load_view():
    p=ROOT/"native_view.npz"
    if not p.exists(): return None
    z=np.load(p)
    meta=read(p.with_suffix(".json"))
    assert sha(p)==meta["output_sha256"]
    query={str(k):i for i,k in enumerate(z["keys"])}
    raw={str(k):query[str(q)] for k,q in zip(z["raw_keys"],z["query_keys"])}
    return dict(z=z,raw=raw,keys=z["keys"],features=z["features"],category=z["category"],wh=z["wh"],lqe=z["lqe"])


def build():
    started=time.monotonic()
    man=read(PUBLIC/"data/manifest.json")
    base=unpack(read(PUBLIC/"data/baseline.json.gz"));truth=unpack(read(PUBLIC/"data/truth.json.gz"))
    assert sha(PUBLIC/"data/baseline.json.gz")=="4740185dd498b7d49db210f8f525d863cd9b6fdddc11183b4eb7ddeee1943e8e"
    idx=read(PUBLIC/"A/associations/index.json");wi=idx["W_index"]
    names=idx["names"];family=np.array([0 if n not in ("R","D","F","W") else ["Y","R","D","F","W"].index(n) for n in names])
    stems=list(base); records=[]; G=[]; P=[]; targets=[]; gains=[]; qnative=[]
    binding=[];features_hash={};view=load_view()
    for stem in stems:
        shard=PUBLIC/"A/associations"/(stem+".json.gz")
        features_hash[stem]=sha(shard)
        assert features_hash[stem]==idx["shards"][stem]
        rows=read(shard)["rows"];assert len(rows)==len(base[stem])==100
        xyall=np.array([b.xyxy for b in base[stem]])
        overlaps=iou_matrix(xyall,xyall)
        for j,(r,old) in enumerate(zip(rows,base[stem])):
            a=np.asarray(r["anchor"]); assert np.array_equal(a,xyall[j]) or np.allclose(a,xyall[j],atol=1e-15,rtol=0)
            wh=np.maximum(a[2:]-a[:2],1e-8);scale=np.tile(wh,2)
            m=np.asarray(r["members"]); fam=family[m[:,3].astype(int)]
            rel=(m[:,4:8]-a)/scale
            native=np.where(fam==4)[0]
            best=int(native[np.argmax(m[native,1])]) if len(native) else -1
            options=[a.copy(),a.copy()]
            if best>=0: options[0]=m[best,4:8].copy()
            other=m[fam!=4]
            if len(native) and len(other): options[1]=np.average(other[:,4:8],axis=0,weights=other[:,1])
            options=np.asarray(options)
            active=np.any(np.abs(options-a)>1e-12,axis=1)
            pixel=wh*np.asarray(man["dims"][stem])
            geo=[old.confidence,*np.log1p(pixel),np.log(wh[0]/wh[1]),len(m),len(set(fam)),len(native),*np.eye(12)[old.category]]
            for f in range(5):
                sel=fam==f
                if sel.any():
                    mf=m[sel];rf=rel[sel]
                    geo += [float(sel.sum()),float(mf[:,1].sum()),float(mf[:,1].max()),
                            *np.average(rf,axis=0,weights=mf[:,1]),*rf.std(0)]
                else: geo += [0.]*11
            neighbor=(np.array([b.category for b in base[stem]])==old.category)&(np.arange(100)!=j)
            for t in (.3,.5,.75):
                near=neighbor&(overlaps[j]>t)
                geo += [float(near.sum()),max([base[stem][k].confidence for k in np.where(near)[0]],default=0.),
                        float(sum(base[stem][k].confidence>old.confidence for k in np.where(near)[0]))]
            gt=np.array([b.xyxy for b in truth[stem] if b.category==old.category]).reshape(-1,4)
            if len(gt):
                qa=iou_matrix(a[None],gt)[0];k=int(qa.argmax());before=float(qa[k]);target=gt[k]
                qp=iou_matrix(options,target[None])[:,0]
            else: before=0.;qp=np.zeros(2);target=a.copy()
            gain=utility(qp)-utility(before)
            # All examples retained, including negatives; target is relative to the same bound object.
            props=np.c_[np.eye(2), (options-a)/scale, (options[:,2:]-options[:,:2])/wh]
            G.append(geo);P.append(props);gains.append(gain);targets.append(options)
            records.append(dict(stem=stem,row=j,scene=man["scenes"][stem],category=old.category,active=active.tolist(),
                                before=before,proposal_iou=qp.tolist(),wh=wh.tolist(),best_member=best))
            binding.append(target)
            qnative.append([view["raw"][stem+":"+str(rid)] for rid in r["raw_ids"] if rid>=0] if view else [])
    G=np.asarray(G,np.float32);P=np.asarray(P,np.float32);gains=np.asarray(gains,np.float32)
    scene=np.array([r["scene"] for r in records]);folds=list(GroupKFold(5).split(G,groups=scene))
    fold_ids=np.empty(len(records),int)
    for f,(tr,te) in enumerate(folds):
        assert set(scene[tr]).isdisjoint(scene[te]); fold_ids[te]=f
    # Actual original per-image greedy TP labels, generated without crossing image boundaries.
    rank_y=np.zeros(len(records),np.float32)
    for si,stem in enumerate(stems):
        for c in range(12):
            gt=[b for b in truth[stem] if b.category==c]
            ids=[j for j,b in enumerate(base[stem]) if b.category==c]
            order=sorted(ids,key=lambda j:-base[stem][j].confidence)
            ov=iou_matrix(xyall[:0],np.empty((0,4))) if not ids else iou_matrix(np.array([base[stem][j].xyxy for j in order]),np.array([b.xyxy for b in gt]).reshape(-1,4))
            for threshold in IOU_THRESHOLDS:
                used=set()
                for ii,j in enumerate(order):
                    eligible=sorted(np.where(ov[ii]>=threshold)[0],key=lambda k:-ov[ii,k])
                    pick=next((int(k) for k in eligible if int(k) not in used),None)
                    if pick is not None: used.add(pick);rank_y[si*100+j]+=.1
    data=dict(G=G,P=P,gains=gains,options=np.asarray(targets),records=records,folds=folds,fold_ids=fold_ids,
              rank_y=rank_y,base=base,truth=truth,man=man,view=view,qnative=qnative,binding=np.asarray(binding))
    save(ROOT/"data_identity.json",dict(images=len(stems),rows=len(records),scenes=len(set(scene)),features=G.shape[1],
        active_proposals=int(np.sum([r["active"] for r in records])),baseline_sha256=sha(PUBLIC/"data/baseline.json.gz"),
        association_sha256=features_hash,fold_by_stem={s:int(fold_ids[i*100]) for i,s in enumerate(stems)},
        fold_sizes=[dict(train=len(tr),test=len(te)) for tr,te in folds],seconds=time.monotonic()-started,
        native_available=view is not None))
    np.savez_compressed(ROOT/"design.npz",G=G,P=P,gains=gains,rank_y=rank_y,fold=fold_ids,
                        options=data["options"],binding=data["binding"])
    return data


def native_matrix(data, ids, shuffle, seed):
    """Partition-local query donor mapping; repeated queries always receive the same donor."""
    view=data["view"]; assert view is not None
    used=sorted({q for i in ids for q in data["qnative"][i]})
    donor={q:q for q in used};rng=np.random.default_rng(seed); fallback=0
    if shuffle:
        scenes={q:str(view["keys"][q]).rsplit(":",1)[0] for q in used}
        scenes={q:data["man"]["scenes"][s] for q,s in scenes.items()}
        dims={q:np.asarray(data["man"]["dims"][str(view["keys"][q]).rsplit(":",1)[0]]) for q in used}
        size={q:np.sqrt(np.prod(view["wh"][q]*dims[q])) for q in used}
        bucket=defaultdict(list);by_class=defaultdict(list)
        for q in used:
            b=0 if size[q]<32 else 1 if size[q]<96 else 2
            bucket[(int(view["category"][q]),b)].append(q);by_class[int(view["category"][q])].append(q)
        for qs in bucket.values():
            groups=defaultdict(list)
            for q in rng.permutation(qs):groups[scenes[int(q)]].append(int(q))
            ordered=[q for s in rng.permutation(list(groups)) for q in groups[s]]
            shift=max(map(len,groups.values()))
            if shift*2<=len(ordered):
                for q,d in zip(ordered,ordered[shift:]+ordered[:shift]): donor[q]=d
            else:
                # Sparse buckets: keep class and cross scene, prefer nearest size; replacement disclosed.
                for q in qs:
                    pool=[d for d in by_class[int(view["category"][q])] if scenes[q]!=scenes[d]]
                    if not pool: raise ValueError("No partition-local same-class cross-scene native donor")
                    distance=np.array([abs(np.log(max(size[d],1e-6)/max(size[q],1e-6))) for d in pool])
                    nearest=np.array(pool)[np.argsort(distance)[:min(32,len(pool))]]
                    donor[q]=int(rng.choice(nearest));fallback+=1
        assert all(scenes[q]!=scenes[d] and view["category"][q]==view["category"][d] for q,d in donor.items())
    matrix=[]
    for i in ids:
        rec=data["records"][i];qs=data["qnative"][i]
        if not qs: matrix.append(np.zeros(77));continue
        original=np.asarray(qs);ds=np.array([donor[q] for q in qs])
        v=view["features"][ds].astype(float).copy()
        scale=np.tile(rec["wh"],2)
        # Native widths are donor normalized-image widths canonicalized to donor box dimensions,
        # then expressed relative to recipient anchor dimensions using recipient DEIM/anchor ratio.
        donor_wh=np.tile(view["wh"][ds],(1,2))
        original_wh=np.tile(view["wh"][original],(1,2))
        for start in (0,4):
            v[:,start:start+4]=np.log1p(v[:,start:start+4]/np.maximum(donor_wh,1e-8)*original_wh/scale)
        v[:,20:28]=np.clip(v[:,20:28],-100,100)
        lqe=view["lqe"][original,rec["category"]]  # existing LQE remains unshuffled and in matched G control
        vv=np.r_[v.mean(0),v.min(0),v[:,0:4].max(0),np.std(v[:,0:4],axis=0),float(len(qs)>0),lqe.mean(),lqe.max(),lqe.min(),lqe.std()]
        assert len(vv)==77
        matrix.append(vv)
    audit=dict(partition_rows=len(ids),unique_queries=len(used),shuffle=shuffle,sparse_donors=fallback,
               donor_sha256=hashlib.sha256(np.asarray([(q,donor[q]) for q in used],np.int64).tobytes()).hexdigest())
    return np.asarray(matrix,np.float32),audit


def run(data, arch, mode):
    out=ROOT/"cases"/(arch+"-"+mode);out.mkdir(parents=True,exist_ok=True)
    if (out/"result.json").exists():return
    started=time.monotonic();n=len(data["records"]);oof=np.zeros((n,2) if arch=="select" else n)
    audits=[];fit_seconds=0.;predict_seconds=0.
    for f,(tr,te) in enumerate(data["folds"]):
        Xtr=data["G"][tr];Xte=data["G"][te]
        # Existing LQE is part of both controls when native view is available; isolate new distribution.
        if data["view"] is not None and mode!="G0":
            ntr,a=native_matrix(data,tr,mode=="S",2700+f*2)
            nte,b=native_matrix(data,te,mode=="S",2701+f*2)
            audits += [dict(fold=f,partition="train",**a),dict(fold=f,partition="test",**b)]
            Xtr=np.c_[Xtr,ntr[:,-4:]];Xte=np.c_[Xte,nte[:,-4:]]
            if mode!="G": Xtr=np.c_[Xtr,ntr[:,:-4]];Xte=np.c_[Xte,nte[:,:-4]]
        elif mode!="G0":raise FileNotFoundError("Compact native_view.npz required for G/N/S")
        if arch=="select":
            Xtr=np.c_[np.repeat(Xtr,2,axis=0),data["P"][tr].reshape(-1,8)]
            Xte=np.c_[np.repeat(Xte,2,axis=0),data["P"][te].reshape(-1,8)]
            y=data["gains"][tr].ravel()
            # inactive options are exact identity and need no learned rule.
            active=np.asarray([data["records"][i]["active"] for i in tr]).ravel()
            Xtr=Xtr[active];y=y[active]
        else:y=data["rank_y"][tr]
        model=HistGradientBoostingRegressor(**CONFIG["model"])
        tick=time.monotonic()
        with threadpool_limits(limits=4): model.fit(Xtr,y)
        fit=time.monotonic()-tick;fit_seconds+=fit
        tick=time.monotonic()
        with threadpool_limits(limits=4): p=model.predict(Xte)
        predtime=time.monotonic()-tick;predict_seconds+=predtime
        oof[te]=p.reshape(-1,2) if arch=="select" else p
        with open(out/f"fold{f}.pkl","wb") as file:pickle.dump(model,file)
        save(out/f"fold{f}.json",dict(fold=f,fit_rows=len(y),test_rows=len(te),features=Xtr.shape[1],fit_seconds=fit,predict_seconds=predtime,exit_code=0))
        print(arch,mode,"fold",f,"fit_s",round(fit,2),flush=True)
    pred={s:list(rows) for s,rows in data["base"].items()};choices=np.zeros(n,int)
    for i,r in enumerate(data["records"]):
        old=data["base"][r["stem"]][r["row"]]
        if arch=="select":
            gain=oof[i].copy();gain[~np.array(r["active"])]=-np.inf;k=int(gain.argmax())
            if gain[k]>CONFIG["selection_min_gain"]:
                pred[r["stem"]][r["row"]]=box(data["options"][i,k],old);choices[i]=k+1
        else:
            score=float(np.clip(oof[i],0,1)*.998+.001+1e-10*old.confidence)
            pred[r["stem"]][r["row"]]=Box(old.category,old.xywh,score)
    np.savez_compressed(out/"oof.npz",prediction=oof,choice=choices)
    write_predictions(out/"predictions.json.gz",pred)
    tick=time.monotonic();sc=metric(pred,data["truth"])
    base=read(ROOT/"cases/Identity/result.json")["metrics"]
    coordinate=[]
    for i,r in enumerate(data["records"]):
        b=pred[r["stem"]][r["row"]];before=r["before"]
        after=float(iou_matrix(np.array(b.xyxy)[None],data["binding"][i:i+1])[0,0]) if before>0 else 0.
        coordinate.append((before,after,choices[i]>0))
    coordinate=np.asarray(coordinate);high=coordinate[:,0]>=.9
    result=dict(architecture=arch,mode=mode,metrics=sc,delta_pp={k:100*(sc[k]-base[k]) for k in KEYS},
        class_delta_pp={k:100*(v["AP50-95"]-base["per_class"][k]["AP50-95"]) for k,v in sc["per_class"].items()},
        changed_coordinates=int((choices>0).sum()),choices={str(k):int((choices==k).sum()) for k in (0,1,2)},
        high_quality=dict(rows=int(high.sum()),improved=int(((coordinate[:,1]>coordinate[:,0]+1e-6)&high).sum()),
            degraded=int(((coordinate[:,1]<coordinate[:,0]-1e-6)&high).sum()),net_iou=float((coordinate[high,1]-coordinate[high,0]).sum())),
        top100_identity_changes=0,association_changes=0,score_changes=arch=="rank",coordinates_changed=arch=="select",
        fit_seconds=fit_seconds,predict_seconds=predict_seconds,score_seconds=time.monotonic()-tick,wall_seconds=time.monotonic()-started,
        prediction_sha256=sha(out/"predictions.json.gz"),native_audit=audits,exit_code=0)
    save(out/"result.json",result);print(arch,mode,"delta",result["delta_pp"],flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--modes",nargs="+",choices=["G0","G","N","S"],default=["G0"])
    args=parser.parse_args();ROOT.mkdir(parents=True,exist_ok=True)
    cfg=ROOT/"config.json"
    if cfg.exists():assert read(cfg)==CONFIG
    else:save(cfg,CONFIG)
    data=build()
    path=ROOT/"cases/Identity"
    if not (path/"result.json").exists():
        write_predictions(path/"predictions.json.gz",data["base"])
        sc=metric(data["base"],data["truth"]);assert abs(sc["mAP50-95"]-.5846211900083598)<1e-12
        save(path/"result.json",dict(metrics=sc,prediction_sha256=sha(path/"predictions.json.gz"),exit_code=0))
        print("Identity",sc["mAP50-95"],flush=True)
    for arch in CONFIG["architectures"]:
        for mode in args.modes:run(data,arch,mode)
    save(ROOT/"run_complete.json",dict(modes=args.modes,exit_code=0,script_sha256=sha(__file__),python=sys.version))


if __name__=="__main__":main()
