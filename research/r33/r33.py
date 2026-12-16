"""R33-X exchange diagnostic: B700, frozen signed responses, no new fits."""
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
FREEZE="cb7721e32f48861fe124d2d03409c161547f9f91"
R30=RUN/"r30-phase-20261216a"
SHA={
    PREV/"r28.py":"8d9e67a74c581e70e83e89c7ce1f23b0147f33f8d35eebe8dba33b85b08ec5d3",
    PREV/"lib/r27.py":"4668e0998fee6e9c04b05fc0d5329718488edac563f3f027f396d048eeac1098",
    R.C.B:"3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a",
    R29/"AP.npz":"c1c85ffc53322df6622131cb988ab0871b20f0973451a1229b19eb92ae88665a",
    R29/"matches.npz":"9e89bee758310a6a456c7eab2e4eeef7b10027fb0b0ed49c3de34f2c87f30b38",
    R29/"bounds.npz":"c0bd4d9b3c188b0257839d31d662a7083a3e61b31b16577dce33e2041c3ee3e9",
    PREV/"local_table.npz":"a389c9bc8246b816f44646461fc390e23b154f23bad49b73f0b6405f62ba1e65",
    R30/"local.npz":"723bcfdf01b73c432307aa09922305301c83b7e9c116a051c20c0e8f6da7eef6",
}


def pair_records(ids,b,im,score,cls,fold,dim,scene):
    """No labels, match flags, utilities or donor actions. All stored IDs refer to W0."""
    by_image=[{} for _ in range(700)]
    assert np.isfinite(score).all() and np.all(dim>0)
    def key(i):
        return (-float(score[i]),int(i))
    for i in ids:
        m=by_image[im[i]]
        if cls[i] not in m or key(i)<key(m[cls[i]]):
            m[cls[i]]=i
    records=[]
    anchors=[]
    cells={}
    for j,m in enumerate(by_image):
        a=sorted(m.values(),key=key)
        anchors.extend(a)
        for i in a:
            for k in a:
                if cls[i]==cls[k]:
                    continue
                if (np.minimum(b[i,2:],b[k,2:])<=np.maximum(b[i,:2],b[k,:2])).any():
                    record=(int(i),int(k))
                    cell=(int(fold[i]),*map(int,dim[j]),int(cls[i]),int(cls[k]))
                    cells.setdefault(cell,{}).setdefault(scene[j],[]).append(record)
                    records.append(record)
                    break
    pairs=[]
    groups=[]
    for cell,m in sorted(cells.items()):
        for q in m.values():
            q.sort(reverse=True)
        n=sum(map(len,m.values()))
        optimum=min(n//2,n-max(map(len,m.values())))
        start=len(pairs)
        while True:
            queue=sorted((q for q in m.values() if q),key=lambda q:(-len(q),q[-1][0]))
            if len(queue)<2:
                break
            pairs.append([queue[0].pop(),queue[1].pop()])
            groups.append(cell)
        assert len(pairs)-start==optimum
    pairs=np.array(pairs,int).reshape(-1,2,2)
    groups=np.array(groups,int).reshape(-1,5)
    t,w=pairs[:,:,0],pairs[:,:,1]
    assert len(np.unique(t))==t.size
    assert np.all(scene[im[t[:,0]]]!=scene[im[t[:,1]]])
    assert np.all(im[t]==im[w]) and np.all(cls[t]!=cls[w])
    assert np.all(fold[t]==groups[:,0,None]) and np.all(dim[im[t]]==groups[:,None,1:3])
    assert np.all(cls[t]==groups[:,3,None]) and np.all(cls[w]==groups[:,4,None])
    assert len(set(zip(im[t].flat,cls[t].flat)))==t.size
    nsc=np.unique(scene[im[t]]).size
    np.savez(HERE/"pairs.npz",anchors=anchors,all_records=records,paired=pairs,cell=groups,
             image=im,category=cls,score=score,fold=fold,dim=dim,scene=scene)
    meta=dict(anchors=len(anchors),records=len(records),cells=len(cells),pairs=len(pairs),
              paired_cells=len(np.unique(groups,axis=0)),targets=t.size,
              images=np.unique(im[t]).size,scenes=nsc,witnesses=np.unique(w).size,
              paired_records_by_fold=np.bincount(fold[t].ravel().astype(int),minlength=5),
              passed=t.size>=50 and nsc>=30,sha256=R.sha(HERE/"pairs.npz"))
    emit("pairing.json",meta)
    return t,w,groups,meta


def ratio(n,d):
    return np.divide(n,d,out=np.full_like(n,np.nan,dtype=float),where=d>0)


def evaluate(d,b,gt,ix,ids,menu,scene,t,w,cells):
    v=np.full(len(b),-1,int)
    v[ids]=np.arange(len(ids))
    a1,a2=v[t],v[w]
    assert (a1>=0).all() and (a2>=0).all()
    with np.load(R30/"local.npz") as f:
        assert np.array_equal(f["row"],ids)
        U,Z=f["continuous"],f["official"]
    with np.load(R29/"bounds.npz") as f:
        assert np.array_equal(f["row"],ids)
        flips=f["action_changes"]
    assert U.shape==Z.shape==(13071,8) and np.isfinite(U).all()
    assert np.array_equal(Z,flips.mean(2))
    # Final action code 8 is no motion. Repeated donor seats use the same W0 prior.
    recmd=U.argmax(1)
    recmd[U.max(1)<=0]=8
    same=recmd[a2]
    cross=same[:,::-1].copy()
    grid={"SAME":same,"CROSS":cross}
    counts=[]
    for key in np.unique(cells,axis=0):
        mask=(cells==key).all(1)
        hist=np.bincount(same[mask].ravel(),minlength=9)
        assert np.array_equal(hist,np.bincount(cross[mask].ravel(),minlength=9))
        counts.append([*key,*hist])
    images=d.im[t]
    wt=d.W[:606].astype(float)
    pair_wt=wt[:,images[:,0]]*wt[:,images[:,1]]
    assert (pair_wt[0]==1).all() and np.array_equal(pair_wt[601:],wt[601:,images[:,0]])
    D=(U[:,::2]-U[:,1::2])*.5
    E=(U[:,::2]+U[:,1::2])*.5
    with np.load(R29/"matches.npz") as f:
        baseline=f["W0"]
    hit0=flags(baseline)[:,0]
    full_hit=(hit0[t]&hit0[w]).all(1)
    def rho(V,mask):
        x=V[a1[:,0]]-V[a1[:,1]]
        y=V[a2[:,0]]-V[a2[:,1]]
        power=(x*x).sum(1)
        donor=(y*y).sum(1)
        num=2*(x*y).sum(1)
        weight=pair_wt*mask
        val=ratio(weight@num,weight@(power+donor))
        assert (abs(val[np.isfinite(val)])<=1+1e-10).all()
        return dict(coefficient=summary(val),target_energy=power[mask].sum(),
                    donor_energy=donor[mask].sum(),both_nonzero=((power>0)&(donor>0)&mask).sum(),
                    total=mask.sum())
    def transfer(vv):
        table=np.column_stack((vv,np.zeros(len(ids))))
        u,vv2=table[a1,same],table[a1,cross]
        z=u-vv2
        def average(y):
            return summary(ratio(pair_wt@y.mean(1),pair_wt.sum(1)))
        def counts(y):
            return dict(positive=(y>0).sum(),negative=(y<0).sum(),nonzero=(y!=0).sum(),
                        scenes=np.unique(scene[images[y!=0]]).size)
        return dict(diff=average(z),SAME=average(u),CROSS=average(vv2),changes=counts(z),
                    SAME_sign=counts(u),CROSS_sign=counts(vv2))
    active=np.ones(len(t),bool)
    odd=rho(D,active)
    sm=transfer(U)
    raw=transfer(Z)
    metrics=dict(direction=odd,even=rho(E,active),all_four_matched=rho(D,full_hit),
                 smooth=sm,discrete=raw,action_hist=np.bincount(same.ravel(),minlength=9),
                 switch_rows=(same!=cross).sum(),switch_scenes=np.unique(scene[images[same!=cross]]).size,
                 pair_weighted_valid=(pair_wt[1:601].sum(1)>0).sum())
    np.savez(HERE/"transfer.npz",target=t,witness=w,cell=cells,ledger=np.asarray(counts),
             same=same,cross=cross,target_U=U[a1],witness_U=U[a2],target_Z=Z[a1],witness_Z=Z[a2],
             origin_both_hit=full_hit,pair_weight=pair_wt)
    def pass_metric(x):
        return x["valid"]>=570 and x["ci95"][0]>0 and (x["fold"]>0).sum()>=4
    gate=dict(direction=pass_metric(odd["coefficient"]),smooth=pass_metric(sm["diff"]),
              discrete=pass_metric(raw["diff"]),changed_scenes=raw["changes"]["scenes"]>=30)
    results={}
    saved={}
    for name in ("W0","SAME","CROSS"):
        act=grid[name] if name!="W0" else np.full_like(same,8)
        moved=act!=8
        coords=b.copy()
        coords[t[moved]]=menu[a1[moved],act[moved]]
        saved[name]=coords
        results[name]=P.budgets_progress(name,coords,gt,ix,d)
        if name=="W0":
            assert np.array_equal(results[name][1],baseline)
            with np.load(R29/"AP.npz") as f:
                assert np.max(abs(f["AP"][list(f["arms"]).index("W0")]-results[name][0]))<1e-8
        delta=(flags(results[name][1]).astype(int)-flags(baseline).astype(int))[t]
        assert np.array_equal(delta[moved],flips[a1[moved],act[moved]]) and (delta[~moved]==0).all()
    np.savez(HERE/"coords.npz",stems=d.stems,**saved)
    np.savez(HERE/"matches.npz",**{k:q[1] for k,q in results.items()})
    np.savez(HERE/"AP.npz",arms=list(results),AP=np.stack([q[0] for q in results.values()]),
             envelope=np.stack([q[2] for q in results.values()]))
    base,mp,env,_=results["W0"]
    risk={}
    for name,(ap,m,e,_) in results.items():
        gain=100*(e-env)
        n=np.minimum(gain,0).mean((0,2))
        p=np.maximum(gain,0).mean((0,2))
        assert np.max(abs((n+p)-(ap-base)[:,0].mean(0)))<1e-9
        lost=((m<0)&(mp>=0)).sum(0)
        risk[name]=dict(lost=lost,rescued=((m>=0)&(mp<0)).sum(0),ref_hits=(mp>=0).sum(0),
                        reassigned=((m>=0)&(mp>=0)&(m!=mp)).sum(0),
                        damage=lost/(mp>=0).sum(0),positive_pp=p,negative_pp=n)
    core=results["SAME"][0]
    comparisons={}
    for ref in ("W0","CROSS"):
        effect=core-results[ref][0]
        a=summary(effect.mean((0,2)))
        comparisons[ref]=dict(mean=a,thresholds=summary(effect.mean(0)))
        gate["formal_"+ref]=a["point"]>=.10 and pass_metric(a)
    x=comparisons["W0"]["thresholds"]["point"]
    gate["strict"]=x[0]>=-.10 and x[9]>=-.10 and x[8:].sum()>=0
    gate["retention"]=(risk["SAME"]["damage"][8:]<=.05).all()
    return dict(mechanism=metrics,formal={k:q[3] for k,q in results.items()},
                SAME_minus=comparisons,risk=risk,W0_exact=True,single_row_delta_exact=True,
                gate=gate,passed=all(gate.values()))


def flags(mapping):
    out=np.zeros((70000,10),bool)
    gt,k=np.nonzero(mapping>=0)
    out[mapping[gt,k],k]=True
    assert out.sum()==len(gt)
    return out


def main():
    assert not (HERE/"result.json").exists() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert os.sched_getaffinity(0)=={6} and os.getpriority(os.PRIO_PROCESS,0)==19
    with threadpool_limits(1):
        assert all(v["num_threads"]==1 for v in threadpool_info())
        for path,h in SHA.items():
            assert R.sha(path)==h,path
        log("B700 W0: build label-free crossover graph")
        d,streams=P.trace()
        del streams
        gc.collect()
        b=np.asarray([r.ref.xyxy for r in d.rows],float)
        scene=np.asarray([d.groups[s] for s in d.stems])
        assert len(np.unique(scene))==290
        with np.load(PREV/"local_table.npz") as f:
            ids=f["row"]
            assert len(ids)==13071 and list(f["stems"])==d.stems
            assert np.array_equal(f["W0"],b[ids]) and np.array_equal(f["fold"],d.fo[ids])
            assert list(f["action"])==["T+","T-","S+","S-"] and list(f["axis"])==["x","y"]
            menu=f["candidate"].reshape(len(ids),8,4)
        emit("identity.json",dict(protocol=FREEZE,source={str(p):v for p,v in SHA.items()},
                                  threads=threadpool_info(),images=len(d.stems),W0_rows=len(d.rows)))
        t,w,cells,a=pair_records(ids,b,d.im,d.s,d.cls,d.fo,d.dim,scene)
        out=dict(freeze=FREEZE,verdict="STOP_SUPPORT",pairing=a,fits=0,executed=False)
        if a["passed"]:
            log("pairing admitted; recover frozen local responses and score")
            gt,_,ix=T.gt_index(d)
            results=evaluate(d,b,gt,ix,ids,menu,scene,t,w,cells)
            out.update(verification=results,executed=True,verdict=(
                "FUTURE_UNLABELED_REVIEW_ONLY" if results["passed"] else "STOP_TRANSFER"))
        out["process_s"]=time.process_time()
        emit("result.json",out)
        log(out["verdict"])


if __name__=="__main__":
    main()
