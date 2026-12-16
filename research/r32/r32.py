"""R32-L: pre-registered integer source-edge reference, B700 only. No fitting."""
from pathlib import Path
import os
import sys
import time
import gc

import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info

HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
RUN=ROOT/"runs/research"
PREV=RUN/"r28-k-local-response-20261216"
R29=RUN/"r29-opportunity-20261216a"
sys.path[:0]=[str(PREV),str(ROOT)]
import r28 as T

P=T.P
R=P.R
P.HERE=T.HERE=HERE
log,emit,summary=P.logged,P.emit,P.paired_summary
FREEZE="ba7feda0d62d94624f749379940654b4f109a44a"
Q=(0.,.01,.05,.10,.25,.50,.75,.90,.95,.99,1.)
SHA={
    PREV/"r28.py":"8d9e67a74c581e70e83e89c7ce1f23b0147f33f8d35eebe8dba33b85b08ec5d3",
    PREV/"lib/r27.py":"4668e0998fee6e9c04b05fc0d5329718488edac563f3f027f396d048eeac1098",
    R.C.B:"3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a",
    R29/"AP.npz":"c1c85ffc53322df6622131cb988ab0871b20f0973451a1229b19eb92ae88665a",
    R29/"matches.npz":"9e89bee758310a6a456c7eab2e4eeef7b10027fb0b0ed49c3de34f2c87f30b38",
}


def support(d,gt):
    im=np.array([i for i,s in enumerate(d.stems) for _ in d.gt[s]],int)
    assert im.size==len(gt)==5296 and d.dim.shape==(700,2) and (d.dim>0).all()
    sc=np.array([d.groups[s] for s in d.stems])
    dims=d.dim[im]
    px=gt*np.tile(dims,2)
    gap=np.abs(px-np.floor(px+.5))
    aligned=gap<=.02
    valid=aligned.all(1)
    np.savez(HERE/"grid.npz",source_dim=d.dim,image_idx=im,distance_px=gap,aligned=aligned)
    def describe(mask):
        a=gap[mask]
        return dict(annotations=len(a),scenes=len(np.unique(sc[im[mask]])),
                    aligned_scenes=len(np.unique(sc[im[mask&valid]])),
                    aligned_gt=valid[mask].sum(),aligned_gt_fraction=valid[mask].mean(),
                    aligned_edges=aligned[mask].sum(),aligned_edge_fraction=aligned[mask].mean(),
                    by_edge=aligned[mask].sum(0),quantiles=np.quantile(a,Q),quantiles_by_edge=np.quantile(a,Q,axis=0))
    by_size={}
    for w,h in np.unique(d.dim,axis=0):
        by_size[f"{w}x{h}"]=describe((dims==[w,h]).all(1))
    full=describe(np.ones(len(im),bool))
    gate=dict(edge_fraction=full["aligned_edge_fraction"]>=.95,gt_fraction=full["aligned_gt_fraction"]>=.90,
              scene_support=full["aligned_scenes"]>=200)
    doc=dict(freeze=FREEZE,all=full,source_sizes=by_size,gate=gate,quantile_levels=Q,tolerance_px=.02,
             passed=all(gate.values()))
    emit("L0.json",doc)
    return doc


def actions(d):
    b=np.array([r.ref.xyxy for r in d.rows],float)
    size=np.tile(d.dim[d.im],2)
    px=b*size
    raw=np.floor(px+.5)-px
    extent=np.abs(raw)
    lo,hi=px-extent,px+extent
    ok=(lo>=0).all(1)&(hi<=size).all(1)&(lo[:,2:]>hi[:,:2]).all(1)
    delta=raw.copy()
    delta[~ok]=0
    rand=np.random.default_rng(20261216).integers(0,2,(len(b),4))*2-1
    coords={"W0":b}
    err={}
    for k,x in (("L",delta),("M",-delta),("D",delta*rand)):
        moved=b.copy()
        moved[ok]=((px[ok]+x[ok])/size[ok])
        assert P.legal(moved[ok]).all() and np.array_equal(b[~ok],moved[~ok])
        err[k]=np.abs(np.abs((moved-b)*size)-np.abs(delta)).max()
        assert err[k]<=1e-9
        coords[k]=moved
    np.savez(HERE/"projections.npz",stems=d.stems,safe=ok,delta_px=delta,sign=rand,**coords)
    return coords,ok,size,dict(eligible=ok.sum(),moved=(delta!=0).any(1).sum(),immobile=(~ok).sum(),
                  max_step_error_px=err,displacement_px_quantiles=np.quantile(np.abs(delta[ok]),Q))


def mechanism(d,gt,baseline,ok,size,coords):
    row0=baseline[:,0]
    eligible=(row0>=0)&ok[np.maximum(row0,0)]
    rows=row0[eligible]
    truth=gt[eligible]
    assert len(np.unique(rows))==len(rows)>0
    im=d.im[rows]
    gtpx=truth*size[rows]
    mae,mse,iou,edge={},{},{},{}
    for k,x in coords.items():
        p=np.array([d.rows[i].ref.xyxy if k=="W0" else P.C.box_at(d.rows[i].ref,x[i]).xyxy for i in rows])
        e=np.abs(p*size[rows]-gtpx)
        edge[k]=e
        mae[k]=P.avg_by_im(d.W[:606],im,e.mean(1))
        mse[k]=P.avg_by_im(d.W[:606],im,(e*e).mean(1))
        ov=np.array([P.A.iou(q,z) for q,z in zip(p,truth)])
        if k=="W0":
            assert (ov>=.5).all()
        iou[k]=P.avg_by_im(d.W[:606],im,ov)
    far=edge["W0"]>=.5
    comparison={k:dict(mae_saving=summary(mae[k]-mae["L"]),iou_gain=summary(iou["L"]-iou[k]))
                for k in ("W0","M","D")}
    passed=all(q["valid"]>=570 and q["ci95"][0]>0 for v in comparison.values() for q in v.values())
    return dict(gt_matches=eligible.sum(),reference_count=(row0>=0).sum(),far_edges=far.sum(),
                far_improved=(far&(edge["L"]<edge["W0"])).sum(),far_worse=(far&(edge["L"]>edge["W0"])).sum(),
                values={k:dict(mae=summary(mae[k]),mse=summary(mse[k]),iou=summary(iou[k])) for k in coords},
                L_minus=comparison,passed=passed)


def formal(d,gt,ix):
    coords,ok,size,detail=actions(d)
    rec={}
    for k,boxes in coords.items():
        rec[k]=P.budgets_progress(k,boxes,gt,ix,d)
        if k=="W0":
            with np.load(R29/"matches.npz") as old:
                assert np.array_equal(old["W0"],rec[k][1])
            with np.load(R29/"AP.npz") as old:
                assert np.max(np.abs(old["AP"][list(old["arms"]).index("W0")]-rec[k][0]))<1e-8
    np.savez(HERE/"matches.npz",**{k:v[1] for k,v in rec.items()})
    np.savez(HERE/"AP.npz",arms=list(rec),AP=np.stack([v[0] for v in rec.values()]),
             envelope=np.stack([v[2] for v in rec.values()]))
    mech=mechanism(d,gt,rec["W0"][1],ok,size,coords)
    base,mp,env,_=rec["W0"]
    risk={}
    for k,(a,m,e,_) in rec.items():
        val=100*(e-env)
        neg=np.minimum(val,0).mean((0,2))
        pos=np.maximum(val,0).mean((0,2))
        assert np.max(np.abs(pos+neg-(a-base)[:,0].mean(0)))<1e-9
        loss=((m<0)&(mp>=0)).sum(0)
        risk[k]=dict(rescue=((mp<0)&(m>=0)).sum(0),lost=loss,former_hit=(mp>=0).sum(0),
                    same_gt_reassigned=((m>=0)&(mp>=0)&(m!=mp)).sum(0),
                    loss_fraction=loss/(mp>=0).sum(0),positive_pp=pos,negative_pp=neg)
    primary=rec["L"][0]
    comp={k:summary((primary-rec[k][0]).mean((0,2))) for k in ("W0","M","D")}
    gains=summary((primary-base).mean(0))
    point=gains["point"]
    gate=dict(local_reference=mech["passed"],size=comp["W0"]["point"]>=.10,
              intervals=all(v["valid"]>=570 and v["ci95"][0]>0 for v in comp.values()),
              folds=(comp["W0"]["fold"]>0).sum()>=4,
              beats_W1=primary[:,0].mean()>43.42282168,
              strict=(point[0]>=-.10 and point[9]>=-.10 and point[8:].sum()>=0),
              original_hits=(risk["L"]["loss_fraction"][8:]<=.05).all())
    return dict(actions=detail,mech=mech,score={k:v[3] for k,v in rec.items()},
                risk=risk,L_minus=comp,L_minus_W0_pp=gains,passed=all(gate.values()),gate=gate)


def main():
    assert not (HERE/"result.json").exists() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert os.sched_getaffinity(0)=={6} and os.getpriority(os.PRIO_PROCESS,0)==19
    with threadpool_limits(1):
        assert all(v["num_threads"]==1 for v in threadpool_info())
        for p,h in SHA.items():
            assert R.sha(p)==h,p
        log("load B and validate immutable W0")
        d,streams=P.trace()
        del streams
        gc.collect()
        gt,_,ix=T.gt_index(d)
        emit("identity.json",dict(protocol=FREEZE,source={str(p):v for p,v in SHA.items()},
                                  threads=threadpool_info(),images=len(d.stems),W0_rows=len(d.rows)))
        log("L0")
        l0=support(d,gt)
        out=dict(freeze=FREEZE,verdict="STOP_L0",L0=l0["gate"],fits=0,executed_L1=False)
        if l0["passed"]:
            log("L0 passed; L1")
            l1=formal(d,gt,ix)
            out.update(L1=l1,executed_L1=True,
                       verdict="CONFIRMATION_REVIEW_ONLY" if l1["passed"] else "STOP_L1")
        out["process_s"]=time.process_time()
        emit("result.json",out)
        log(out["verdict"])


if __name__=="__main__":
    main()
