"""R30-P: exact threshold critical points for existing B700 outputs. No fits or new policy."""
from pathlib import Path
import os
import sys
import time
import gc

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits, threadpool_info

HERE = Path(__file__).resolve().parent
RUN = Path.cwd()/"runs/research"
R28 = RUN/"r28-k-local-response-20261216"
R29 = RUN/"r29-opportunity-20261216a"
sys.path[:0] = [str(R28),str(Path.cwd())]
import r28 as T

P = T.P
R = P.R
T.HERE = P.HERE = HERE
emit,log,summary = P.emit,P.logged,P.paired_summary
FROZEN = "45b2b5091250a868a8512ea52bdd660551c6699a"
ARMS = ("W0","C","P","X","PAIR")
MAIN = ("W0","X","PAIR")
L,H = .475,.975
TS = np.asarray(R.T)
PRIMARY = np.r_[0,601:606]
BOOT = np.arange(1,601)
FIXED = {
    R28/"r28.py":"8d9e67a74c581e70e83e89c7ce1f23b0147f33f8d35eebe8dba33b85b08ec5d3",
    R28/"lib/r27.py":"4668e0998fee6e9c04b05fc0d5329718488edac563f3f027f396d048eeac1098",
    R28/"local_table.npz":"a389c9bc8246b816f44646461fc390e23b154f23bad49b73f0b6405f62ba1e65",
    R29/"AP.npz":"c1c85ffc53322df6622131cb988ab0871b20f0973451a1229b19eb92ae88665a",
    R29/"bounds.npz":"c0bd4d9b3c188b0257839d31d662a7083a3e61b31b16577dce33e2041c3ee3e9",
    R29/"decisions.npz":"1c9bd2d3cff6963a520dd54b0c9ebe0254cad542ac9e2e9ca48af6bec0e0f696",
    R29/"matches.npz":"9e89bee758310a6a456c7eab2e4eeef7b10027fb0b0ed49c3de34f2c87f30b38",
    R29/"oof.npz":"0339c25739305389e53c2169bfd0d0f61f6b13352aac75e52707ca6cfd98ba7b",
    R29/"opportunity.npz":"312abc71c16f8aac220876d6c512a9f98136eabe3aee9acbf2a2695477d739d9",
}


def assets():
    for p,val in FIXED.items():
        assert R.sha(p)==val, p
    d,streams=P.trace()
    del streams
    gc.collect()
    gt,gc0,ix=T.gt_index(d)
    with np.load(R29/"opportunity.npz") as f:
        ids=f["row"]
        pi=f["pi"]
        assert list(f["stems"])==d.stems and np.array_equal(f["fold"],d.fo[ids])
    with np.load(R29/"decisions.npz") as f:
        assert np.array_equal(f["row"],ids)
        policy={k:f[k] for k in ARMS}
        assert all(x.sum()==(0 if k=="W0" else 5676) for k,x in policy.items())
    with np.load(R28/"local_table.npz") as f:
        assert np.array_equal(f["row"],ids) and list(f["stems"])==d.stems
        assert np.array_equal(f["W0"],[d.rows[i].ref.xyxy for i in ids])
        menu=f["candidate"].reshape(len(ids),8,4)
    with np.load(R29/"AP.npz") as f:
        keys=list(f["arms"])
        ap=f["AP"]
        old={k:ap[keys.index(k)] for k in ARMS}
    with np.load(R29/"oof.npz") as f:
        assert np.array_equal(f["row"],ids) and np.array_equal(f["fold"],d.fo[ids])
        predictions={k:f["p"+k]*f["q"+k] for k in ("PAIR","X")}
    n=np.array([np.bincount([v.category for v in d.gt[s]],minlength=12) for s in d.stems])
    return d,gt,ix,n,ids,pi,menu,policy,old,predictions


def transitions(order, prev):
    # Restrict to (.475,.975]. A GT can be acquired in at most one interval on this row.
    cap=H
    acquired=[]
    for j,overlap in order:
        hi=min(cap,overlap)
        if hi<=L: break
        old=prev[j]
        if old<hi:
            acquired.append((j,old,hi))
        cap=min(old,cap)  # old state, not the newest endpoint
    return acquired


def trace(d,gt,ix,ids,pi,menu,policy):
    rmap=np.full(len(d.rows),-1,int)
    rmap[ids]=np.arange(len(ids))
    event={k:[[] for _ in range(12)] for k in ARMS}
    smooth=np.zeros((len(ids),8))
    flips=np.zeros((len(ids),8,10),np.int8)
    for im,s in enumerate(d.stems):
        rows=np.arange(100*im,100*im+100)
        for cat,gi in ix[s].items():
            prior={k:[L]*len(gi) for k in ARMS}
            truth=gt[gi]
            members=rows[d.cls[rows]==cat]
            assert (np.diff(d.rank[members])>0).all()
            for i in members:
                row=rmap[i]
                ref=d.rows[i].ref
                table=[P.A.ovs(ref.xyxy,truth)]
                if row>=0:
                    table.extend(P.A.ovs(P.C.box_at(ref,box).xyxy,truth) for box in menu[row])
                    length=np.zeros(9)
                    matching=np.zeros((9,10),np.int8)
                    for a,ordered in enumerate(table):
                        for _,lo,hi in transitions(ordered,prior["W0"]):
                            length[a]+=2*(hi-lo)
                            matching[a]+=(TS>lo)&(TS<=hi)
                    assert matching.max()<=1 and length.max()<=1+1e-12
                    smooth[row]=length[1:]-length[0]
                    flips[row]=matching[1:]-matching[0]
                for arm in ARMS:
                    a=pi[row]+1 if row>=0 and policy[arm][row] else 0
                    before=prior[arm]
                    for j,lo,hi in transitions(table[a],before):
                        event[arm][cat].append((int(i),int(gi[j]),lo,hi))
                        before[j]=hi
    with np.load(R29/"bounds.npz") as f:
        assert np.array_equal(f["row"],ids) and np.array_equal(f["action_changes"],flips)
    return event,smooth,flips.mean(2)


def compile_events(d,n,event,old):
    event_store={}
    max_error={}
    caches={}
    count={}
    costs={}
    hdr=dict(names=list(ARMS),stems=d.stems,thresholds=TS)
    w=d.W[:606]
    with np.load(R29/"matches.npz") as saved:
        for arm in ARMS:
            match=np.full((5296,10),-1,np.int32)
            flag=np.zeros((70000,10),bool)
            smooth_recall=np.zeros((700,12))
            metric=np.zeros((12,606,10))
            caches[arm]=[]
            count[arm]=[]
            costs[arm]=0
            for cat,entries in enumerate(event[arm]):
                order=d.orders[cat]
                tab=np.asarray(entries,float).reshape(-1,4)
                hdr[f"{arm}_{cat}"]=tab
                ii=tab[:,0].astype(int)
                gg=tab[:,1].astype(int)
                lo,hi=tab[:,2],tab[:,3]
                smooth_recall[:,cat]=np.bincount(d.im[ii],weights=2*(hi-lo),minlength=700)
                for h,t in enumerate(TS):
                    mask=(lo<t)&(hi>=t)
                    assert np.unique(ii[mask]).size==np.unique(gg[mask]).size==mask.sum()
                    match[gg[mask],h]=ii[mask]
                    flag[ii[mask],h]=True
                # Existing official row sequence on every one of the 606 samples
                bits=flag[order].T
                den=w@n[:,cat]
                metric[cat]=R.paired(w,den,d.im[order],np.nonzero(bits)[1],
                                             np.r_[0,bits.sum(1).cumsum()])
                compact,inv=np.unique(d.rank[ii],return_inverse=True)
                inv=inv.ravel()
                xy=np.r_[hi,lo]
                dec=np.argsort(-xy,kind="stable")
                plus=np.r_[np.ones(len(ii),np.int32),-np.ones(len(ii),np.int32)][dec]
                ptr=np.r_[inv,inv][dec]
                levels=np.unique(np.r_[L,H,xy])[::-1].copy()
                offset=np.searchsorted(-xy[dec],-levels,side="left")
                ticks=np.searchsorted(-levels,-TS,side="right")-1
                caches[arm].append((den,d.im[order],compact,ptr,plus,levels,offset,ticks))
                count[arm].append([int(len(tab)),int(len(compact)),int(len(levels)-1)])
                costs[arm]+=len(compact)*(len(levels)-1)
            assert np.array_equal(match,saved[arm])
            max_error[arm]=np.max(np.abs(old[arm]-metric))
            assert max_error[arm]<1e-8
            assert np.all(smooth_recall<=n+1e-10)
            discrete=np.zeros((700,12))
            np.add.at(discrete,(d.im,d.cls),flag.mean(1))
            event_store[arm]=(smooth_recall,discrete)
    np.savez(HERE/"critical_points.npz",**hdr)
    emit("identity.json",dict(frozen=FROZEN, assets={str(p):h for p,h in FIXED.items()},
         class_order=R.CLASSES, max_error_full_fold_bootstrap_pp=max_error,
         all_GT_assignments_exact=True, original_local_action_threshold_bits_exact=True,
         counts_intervals_rows_levels=count, comparison_volume_per_draw=costs, raw=d.info["paths"],
         libraries=threadpool_info(), code={m.__name__:R.sha(Path(m.__file__))
                                  for m in (T,P,R,P.A,P.C,sys.modules["e05_competition_eval"])}))
    return caches,event_store,costs


@njit
def integral_kernel(weights, which, den, images, starts, ptr, add, levels, offset, ticks):
    """Descending threshold sweep; each TP copy block charges its right endpoint."""
    answer=np.zeros(len(which))
    evaluated=np.zeros((len(which),10))
    curve=np.zeros(len(levels)-1)
    for wi in range(len(which)):
        r=which[wi]
        n=den[r]
        if n==0 or len(starts)==0:
            continue
        freq=weights[r]
        right=np.empty(len(starts),dtype=np.int64)
        w=np.empty(len(starts),dtype=np.int64)
        bits=np.zeros(len(starts),np.int32)
        rank=0
        cursor=0
        for at in range(len(starts)):
            while cursor<=starts[at]:
                rank+=freq[images[cursor]]
                cursor+=1
            right[at]=rank
            w[at]=freq[images[starts[at]]]
        eta=np.empty(n+1,np.int64)
        for j in range(n+1):
            eta[j]=(100*j+n-1)//n
        hit=0
        current=0.
        tin=9
        for k in range(len(levels)-1):
            changed=False
            for m in range(offset[k],offset[k+1]):
                j=ptr[m]
                bits[j]+=add[m]
                hit+=add[m]*w[j]
                if w[j]:
                    changed=True
            assert 0<=hit<=n
            if changed:
                remaining=hit
                area=0.
                best=0.
                for j in range(len(starts)-1,-1,-1):
                    assert 0<=bits[j]<=1
                    if bits[j] and w[j]:
                        best=max(best,remaining/right[j])
                        assert remaining>=w[j]
                        area+=best*(eta[remaining]-eta[remaining-w[j]])
                        remaining-=w[j]
                assert remaining==0
                current=area*100/101
            answer[wi]+=current*2*(levels[k]-levels[k+1])
            if r==0:
                curve[k]=current
            while tin>=0 and ticks[tin]==k:
                evaluated[wi,tin]=current
                tin-=1
        assert tin==-1
    return answer,evaluated,curve


def curve_for(caches,weights,k,which,official):
    out=np.zeros(len(which))
    err=0.
    functions=[]
    for cat,pack in enumerate(caches[k]):
        avg,ticks,curve=integral_kernel(weights,which,*pack)
        err=max(err,float(np.max(np.abs(ticks-official[k][cat,which]))))
        if which[0]==0:
            assert np.min(np.diff(curve),initial=0.)>=-1e-9
            functions.append((pack[5],curve))
        out+=avg/12.
    assert err<1e-8,(k,err)
    return out,err,functions


def sign_measure(curves,results,official):
    # Integrate sign length exactly between all event offsets, not an optimization scan.
    endpoints=[np.array([-.025,.025])]
    for name in MAIN:
        for levels,_ in curves[name]:
            y=(levels[:,None]-TS).ravel()
            endpoints.append(y[(y>-.025)&(y<.025)])
    x=np.unique(np.concatenate(endpoints))
    mid=(x[1:]+x[:-1])/2
    mass=np.diff(x)/.05
    values={}
    for k in MAIN:
        y=np.zeros(len(mid))
        for levels,f in curves[k]:
            where=np.searchsorted(-levels,-(mid[:,None]+TS),side="right")-1
            y+=f[np.clip(where,0,len(f)-1)].mean(1)/12.
        assert abs(y@mass-results[k][0])<1e-8
        values[k]=y
    measure={}
    for other in ("W0","X"):
        official_delta=official["PAIR"][:,0,:].mean()-official[other][:,0,:].mean()
        v=values["PAIR"]-values[other]
        change=np.sum(mass[v*np.sign(official_delta)<-1e-10])
        measure[other]=dict(same=np.sum(mass[v*np.sign(official_delta)>1e-10]),opposite=change,
                            zero=np.sum(mass[np.abs(v)<=1e-10]),mean_delta=v@mass,
                            phase_std=np.sqrt(((v-v@mass)**2)@mass), official_delta=official_delta,
                            official_minus_mean=official_delta-v@mass)
    return dict(intervals=len(mid),pair_minus=measure)


def used_cpu():
    path=next(l.split(":",2)[2] for l in Path("/proc/self/cgroup").read_text().splitlines() if l.startswith("0:"))
    stat=Path("/sys/fs/cgroup"+path)/"cpu.stat"
    current=int(dict(v.split() for v in stat.read_text().splitlines())["usage_usec"])/1e6
    return current+int((HERE/"PRIOR_CORE_SEC_CEIL").read_text())


def full_integrals(d,old,caches,costs):
    w=d.W[:606]
    out={k:np.full(606,np.nan) for k in ARMS}
    curves={}
    times={}
    errors={}
    # Warm up on the first real class. Nothing beyond its timing enters admission.
    integral_kernel(w,PRIMARY,*caches["W0"][0])
    for k in ARMS:
        t=time.process_time()
        out[k][PRIMARY],errors[k],curves[k]=curve_for(caches,w,k,PRIMARY,old)
        times[k]=time.process_time()-t
    measures=sign_measure(curves,out,old)
    # CPU projection multiplies empirical 6-draw cost by 100 then 3.2x for denser replicates.
    # Stop if the complete 600-scene run does not fit. Retain point and fold values.
    projection=sum(times[k] for k in MAIN)*100*3.2
    elapsed=used_cpu()
    budget=dict(pilot_cpu=times,used_s=elapsed,projected_extra_s=projection,
                scan_pairs_per_draw=costs,guard_s=1160.,reserve_after_projection_s=40.,
                admitted=elapsed+projection+40<1160)
    emit("integral_admission.json",budget)
    log("integral boot budget "+str(budget))
    if budget["admitted"]:
        for k in MAIN:
            start=time.process_time()
            out[k][BOOT],errors[k+"_boot"],_=curve_for(caches,w,k,BOOT,old)
            times[k+"_boot"]=time.process_time()-start
            log(k+" exact 600 scene integrals")
    return out,measures,times,errors,budget["admitted"]


def lower(v):
    return v["valid"]>=570 and v["ci95"][0]>0


def folds(v):
    return (v["fold"]>0).sum()>=4


def analyze(d,n,ids,pi,policy,old,pred,ledger,smooth,grid,integrals,measures,boot):
    im=d.im[ids]
    cl=d.cls[ids]
    w=d.W[:606]
    den=w@n
    r=np.arange(len(ids))
    def macro(a):
        return 100*np.divide(w@a,den,out=np.zeros(den.shape),where=den>0).mean(1)
    def impact(v):
        a=np.zeros((700,12))
        np.add.at(a,(im,cl),v)
        return macro(a)
    def avg(z):
        return P.avg_by_im(w,im,z)
    def report(z):
        return summary(z) if np.isfinite(z[1:601]).all() else dict(point=z[0],fold=z[601:606])
    A={k:old[k].mean((0,2)) for k in ARMS}
    Lc={}
    Lg={}
    Rc={}
    Rg={}
    row_smooth=smooth[r,pi]
    row_other=smooth[r,pi^1]
    row_grid=grid[r,pi]
    D=(row_smooth-row_other)/2
    E=(row_smooth+row_other)/2
    directional={}
    stored={}
    for k,mask in dict(ALL=np.ones(len(ids),bool),**policy).items():
        if k=="W0": continue
        macro_D=impact(D*mask)
        macro_E=impact(E*mask)
        macro_U=impact(row_smooth*mask)
        assert abs(macro_D+macro_E-macro_U).max()<1e-8
        directional[k]=dict(D=summary(macro_D),E=summary(macro_E),total=summary(macro_U),
                            selected_rows=mask.sum(),
                            mean_row_D=summary(P.avg_by_im(w,im[mask],D[mask])),
                            mean_row_E=summary(P.avg_by_im(w,im[mask],E[mask])))
        stored[k+"_D"]=macro_D
        stored[k+"_E"]=macro_E
    for k,mask in policy.items():
        Lc[k]=impact(row_smooth*mask)
        Lg[k]=impact(row_grid*mask)
        Rc[k]=macro(ledger[k][0])
        Rg[k]=macro(ledger[k][1])
        stored.update({k+"_smoothAP":integrals[k],k+"_L":Lc[k],k+"_R":Rc[k],
                       k+"_officialAP":A[k],k+"_officialL":Lg[k],k+"_officialR":Rg[k]})
    def diff(a,b):
        observed=A[a]-A[b]
        delta=integrals[a]-integrals[b]
        local=Lc[a]-Lc[b]
        recall=Rc[a]-Rc[b]
        order=delta-recall
        reassignment=recall-local
        phase=observed-delta
        assert np.nanmax(abs(observed-local-reassignment-order-phase))<1e-8
        return {key:report(val) for key,val in dict(official=observed,integrated=delta,
                  local=local,later_matching=reassignment,rank_envelope=order,grid=phase,
                  integrated_recall=recall,official_local=Lg[a]-Lg[b],official_recall=Rg[a]-Rg[b]).items()}
    contrast={k+"_vs_W0":diff(k,"W0") for k in ARMS if k!="W0"}
    contrast["PAIR_vs_X"]=diff("PAIR","X")
    smooth_target=smooth.mean(1)
    grid_target=grid.mean(1)
    benefit={}
    for k,f in pred.items():
        smooth_skill=avg(2*f*smooth_target-f*f)
        original_skill=avg(2*f*grid_target-f*f)
        sampling=avg(2*f*(grid_target-smooth_target))
        assert abs(smooth_skill+sampling-original_skill).max()<1e-12
        benefit[k]={"smooth":smooth_skill,"grid_residual":sampling,"official":original_skill}
    benefit["PAIR_minus_X"]={k:benefit["PAIR"][k]-benefit["X"][k] for k in benefit["PAIR"]}
    for k,t in benefit.items():
        for typ,vec in t.items():
            stored[k+"_skill_"+typ]=vec
    pred_skill={k:{t:summary(z) for t,z in y.items()} for k,y in benefit.items()}
    phase=measures["pair_minus"]["W0"]
    h1=dict(direction=all(lower(directional[k]["D"]) and folds(directional[k]["D"])
                          for k in ("ALL","PAIR")),
            even_negative=directional["PAIR"]["E"]["ci95"][1]<0,
            total_nonpositive=directional["PAIR"]["total"]["point"]<=0)
    h2=dict(opposite_length=phase["opposite"]>=.25,grid_magnitude=abs(phase["official_minus_mean"])>=.025)
    effect=contrast["PAIR_vs_W0"]["integrated"]
    h3=dict(magnitude=effect["point"]>=.10,folds=folds(effect),
            paired=lower(effect) and lower(contrast["PAIR_vs_X"]["integrated"]) if boot else None,
            smooth_skill=lower(pred_skill["PAIR"]["smooth"]) and lower(pred_skill["PAIR_minus_X"]["smooth"]),
            grid_shortfall=phase["official_minus_mean"]<=-.05)
    np.savez(HERE/"components.npz",**stored)
    np.savez(HERE/"local.npz",row=ids,pi=pi,continuous=smooth,official=grid,D=D,E=E)
    return dict(frozen=FROZEN,
        ap={k:dict(official=summary(A[k]),integrated=report(integrals[k])) for k in ARMS},
        contrasts=contrast,directional=directional,skill=pred_skill,phase_measure=measures,
        checks=dict(H1=h1,H2=h2,H3=h3),
        verdict=dict(H1=all(h1.values()),H2=all(h2.values()),H3=all(h3.values()) if boot else "not_evaluated"),
        disposition="stop_diagnostic_only")


def main():
    assert not (HERE/"result.json").exists() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert os.sched_getaffinity(0)=={6} and os.getpriority(os.PRIO_PROCESS,0)==19
    with threadpool_limits(1):
        assert all(v["num_threads"]==1 for v in threadpool_info())
        log("R30 critical sets; raw B700 only")
        d,gt,ix,n,ids,pi,menu,policy,old,predictions=assets()
        event,smooth,grid=trace(d,gt,ix,ids,pi,menu,policy)
        log("local bits reproduced; validating all formal greedy identities")
        caches,ledger,costs=compile_events(d,n,event,old)
        log("all five arms validated; exact sweep")
        integrated,phases,times,errors,boot=full_integrals(d,old,caches,costs)
        result=analyze(d,n,ids,pi,policy,old,predictions,ledger,smooth,grid,integrated,phases,boot)
        result.update(integral_cpu_seconds=times,max_kernel_grid_error_pp=errors,boot_complete=boot)
        emit("result.json",result)
        log(str(result["verdict"]))


if __name__=="__main__":
    main()
