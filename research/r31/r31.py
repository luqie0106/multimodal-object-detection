"""R31-S: algebraic equal-signature membership and two-sided oracle certificates; no fitting."""
from pathlib import Path
import gc
import os
import time
import sys

import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info

HERE = Path(__file__).resolve().parent
RUN = Path.cwd()/"runs/research"
SRC = RUN/"r29-opportunity-20261216a"
sys.path[:0] = [str(SRC), str(Path.cwd())]
import r29 as M

P,T,R = M.P,M.T,M.R
M.HERE=P.HERE=T.HERE=HERE
emit,log,summary = P.emit,P.logged,P.paired_summary
FROZEN = "6c664fa4c393a58d6279c6b6363a52693d36f908"
SHA = {
    SRC/"r29.py":"7bed77cfb7aa130705124f9736a743f127643c0c5098916cfb702a2920441684",
    M.PREV/"r28.py":"8d9e67a74c581e70e83e89c7ce1f23b0147f33f8d35eebe8dba33b85b08ec5d3",
    M.PREV/"lib/r27.py":"4668e0998fee6e9c04b05fc0d5329718488edac563f3f027f396d048eeac1098",
    M.PREV/"local_table.npz":"a389c9bc8246b816f44646461fc390e23b154f23bad49b73f0b6405f62ba1e65",
    T.SOURCE/"actions.npz":"0ad8aa01e60bc260be1ca83a16f1eb7c810a4677a4a5fbdbfda8478a19af42fd",
    SRC/"AP.npz":"c1c85ffc53322df6622131cb988ab0871b20f0973451a1229b19eb92ae88665a",
    SRC/"bounds.npz":"c0bd4d9b3c188b0257839d31d662a7083a3e61b31b16577dce33e2041c3ee3e9",
    SRC/"decisions.npz":"1c9bd2d3cff6963a520dd54b0c9ebe0254cad542ac9e2e9ca48af6bec0e0f696",
    SRC/"matches.npz":"9e89bee758310a6a456c7eab2e4eeef7b10027fb0b0ed49c3de34f2c87f30b38",
    SRC/"opportunity.npz":"312abc71c16f8aac220876d6c512a9f98136eabe3aee9acbf2a2695477d739d9",
}
TH = np.asarray(R.T)
END = np.r_[0.,TH,1.]
CORNERS = ((np.arange(16)[:,None] >> np.arange(4)) & 1).astype(bool)
W,N,U = 1,-1,0
ZERO = (0,)*10
EMPTY = ((),)*10
UP = ("F","notN","W","Jrelax")
LOW = ("F","W")


def inputs():
    for p,v in SHA.items():
        assert R.sha(p)==v,p
    d,streams=P.trace()
    del streams
    gc.collect()
    gt,_,ix=T.gt_index(d)
    with np.load(SRC/"opportunity.npz") as f:
        ids,pi,sc=f["row"],f["pi"],f["scene"]
        assert len(ids)==13071 and list(f["stems"])==d.stems and np.array_equal(f["fold"],d.fo[ids])
        assert np.array_equal(sc,[d.groups[d.rows[i].stem] for i in ids])
    b=np.asarray([x.ref.xyxy for x in d.rows])
    with np.load(T.SOURCE/"actions.npz") as f:
        src=f["row"]
        j=np.searchsorted(src,ids)
        assert (np.diff(src)>0).all() and np.array_equal(src[j],ids)
        assert list(f["stem"])==d.stems and np.array_equal(f["fold"][j],d.fo[ids])
        assert np.array_equal(f["W0"][j],b[ids])
        lo,hi=np.maximum(f["j_min"][j],0),np.minimum(f["j_max"][j],1)
        assert (lo<=b[ids]).all() and (b[ids]<=hi).all()
    with np.load(M.PREV/"local_table.npz") as f:
        assert np.array_equal(f["row"],ids) and list(f["stems"])==d.stems
        assert np.array_equal(f["W0"],b[ids])
        menu=np.concatenate((b[ids,None,:],f["candidate"].reshape(len(ids),8,4)),axis=1)
        assert P.legal(menu.reshape(-1,4)).all()
    with np.load(SRC/"matches.npz") as f:
        saved={k:f[k] for k in ("W0","PAIR")}
    with np.load(SRC/"AP.npz") as f:
        names,ap=list(f["arms"]),f["AP"]
        old={k:ap[names.index(k)] for k in saved}
    with np.load(SRC/"decisions.npz") as f:
        assert np.array_equal(f["row"],ids) and f["PAIR"].sum()==5676
        pair=f["PAIR"]
    with np.load(SRC/"bounds.npz") as f:
        assert np.array_equal(f["row"],ids) and list(f["arms"])[3]=="EIGHT"
        virtual,change=f["virtual_tp"][3],f["action_changes"]
    return d,gt,ix,b,ids,sc,pi,menu,lo,hi,pair,saved,old,virtual,change


def signature(order):
    if not order or order[0][1]<TH[0]:
        return EMPTY
    return tuple(tuple(1<<int(j) for j,z in order if z>=t) for t in TH)


def extreme(lo,hi,truth):
    # The projection is the maximizer if positive overlap is possible.
    best=np.clip(truth,lo,hi)
    high=np.array([P.A.iou(z,g) if z[0]<z[2] and z[1]<z[3] else 0. for z,g in zip(best,truth)])
    corners=np.where(CORNERS,lo,hi)
    bad=(corners[:,:2]>=corners[:,2:]).any(1)
    if bad.any():
        low=np.zeros(len(truth))
        worst=np.tile(corners[bad][0],(len(truth),1))
    else:
        mat=P.iou_mat(corners,truth)
        low=mat.min(0)
        worst=corners[mat.argmin(0)]
    area=np.prod(truth[:,2:]-truth[:,:2],axis=1)
    assert (area>0).all() and (low<=high+1e-12).all()
    eps=np.maximum(1.e-10,1.e-13/area)
    return low-eps,high+eps,worst,best


def certify(ref,truth,menu,inside,signs,lo,hi):
    """Only materialize analytic candidates locally as existence proofs. No coordinates retained."""
    low,high,worst,best=extreme(lo,hi,truth)
    # A k-threshold signature needs IoU in [END[k],END[k+1]) (inclusive max at k=10).
    cand=np.flatnonzero(high>=TH[0])
    cl={s:W for s,ok in zip(signs,inside) if ok}
    def check(pt,goal):
        if not ((lo<=pt).all() and (pt<=hi).all() and (pt[2:]>pt[:2]).all()):
            return False
        xy=P.C.box_at(ref,pt).xyxy
        return signature(P.A.ovs(xy,truth))==goal
    # A signature shared by multiple actions has the union of their witnesses.
    for s in dict.fromkeys(signs):
        k=np.array([sum(bool((1<<j)&sum(line)) for line in s) for j in range(len(truth))])
        impossible=((high<END[k])|((k<10)&(low>=END[k+1]))).any()
        if impossible:
            assert s not in cl
            cl[s]=N
            continue
        if s in cl:
            continue
        if (any(check(np.clip(z,lo,hi),s) for z,t in zip(menu,signs) if t==s)
                or any(check(best[j],s) for j in cand)):
            cl[s]=W
            continue
        cl[s]=U
        if len(cand)!=1:
            continue
        j=int(cand[0])
        start=menu[0]
        origin=P.A.iou(start,truth[j])
        up=origin<END[k[j]]
        stop=best[j] if up else worst[j]
        mid=(max(END[k[j]],low[j])+min(END[k[j]+1],high[j]))/2
        a,b=0.,1.
        for _ in range(48):
            u=(a+b)*.5
            pt=np.clip(start+u*(stop-start),lo,hi)
            if check(pt,s):
                cl[s]=W
                break
            # A degenerate far corner is never used as a candidate.
            if (pt[:2]>=pt[2:]).any():
                q=0.
            else:
                q=P.A.iou(pt,truth[j])
            if (q<mid)==up:
                a=u
            else:
                b=u
    assert cl[signs[0]]==W
    return np.array([cl[s] for s in signs],np.int8),high


def grab(used,order):
    for bit in order:
        if not used&bit:
            return bit
    return 0


def step(used,sg):
    return tuple(v|grab(v,q) for v,q in zip(used,sg))


def upper(sigs,allowed,reach,caps):
    """Prefix-wise TP domination; reach[t] is either None (fixed) or flexible GT eligibility."""
    size=np.zeros((len(sigs),10),np.int32)
    for h in range(10):
        states=(0,)
        for j,(table,subset) in enumerate(zip(sigs,allowed)):
            if states is None:
                size[j,h]=min(caps["gts"],size[j-1,h]+1)
                continue
            if reach is not None and reach[j] is not None:
                choices={()}
                choices.update((1<<int(m),) for m in np.flatnonzero(reach[j]>=TH[h]))
            else:
                choices={table[k][h] for k in subset}
            try:
                states=M.advance(states,choices)
            except MemoryError as exc:
                if str(exc)!="protocol antichain limit":
                    raise
                caps["relaxed"]+=1
                states=None
                size[j,h]=min(caps["gts"],size[j-1,h]+1 if j else 1)
                continue
            caps["peak"]=max(caps["peak"],len(states))
            size[j,h]=max(z.bit_count() for z in states)
    change=np.diff(size,axis=0,prepend=0)
    assert np.isin(change,[0,1]).all()
    return size,change>0


def witness(sigs,allowed,target):
    """All-threshold path for exact prefix maxima, else deterministic local fallback."""
    peak=1
    states={ZERO:()}
    why="no_joint_prefix"
    for j,(table,subset) in enumerate(zip(sigs,allowed)):
        dest=tuple(target[j])
        nxt={}
        if not any(dest):
            states={ZERO:(*states[ZERO],0)}
            continue
        for prev,path in states.items():
            for a in subset:
                mv=step(prev,table[a])
                if mv not in nxt and tuple(q.bit_count() for q in mv)==dest:
                    nxt[mv]=(*path,a)
            if len(nxt)>4096:
                why="state_cap"
                break
        peak=max(peak,len(nxt))
        if not nxt or len(nxt)>4096:
            break
        states=nxt
    else:
        return next(iter(states.values())),peak,"attained"
    path=[]
    used=ZERO
    for table,subset in zip(sigs,allowed):
        a=max(subset,key=lambda k:sum(bool(grab(v,u)) for v,u in zip(used,table[k])))
        path.append(a)
        used=step(used,table[a])
    return tuple(path),peak,why


def path_match(rows,sigs,path,gi,out):
    used=ZERO
    for i,table,a in zip(rows,sigs,path):
        new=step(used,table[a])
        for h,(u,v) in enumerate(zip(used,new)):
            if v!=u:
                j=gi[(v^u).bit_length()-1]
                assert out[j,h]==-1
                out[j,h]=i
        used=new

def audit(d,gt,ix,b,ids,sc,pi,menu,lo,hi,pair,saved,old,virtual,change):
    n=len(ids)
    pos=np.full(len(b),-1,int)
    pos[ids]=np.arange(n)
    inside=((lo[:,None]<=menu)&(menu<=hi[:,None])).all(2)
    assert inside[:,0].all()
    # Image-class cells without GT have exactly the empty W0 signature.
    status=np.full((n,9),W,np.int8)
    different=np.zeros((n,9),bool)
    bits=np.zeros((n,8,10),np.int8)
    needs=np.zeros((n,10),bool)
    flags={key:np.zeros_like(virtual) for key in UP}
    chosen={key:np.zeros(len(b),np.int8) for key in LOW}
    rec={key:np.full((len(gt),10),-1,np.int32) for key in (*LOW,"W0","PAIR")}
    caps={key:dict(peak=1,relaxed=0) for key in UP}
    paths={key:dict(peak=1,attained=0,no_joint_prefix=0,state_cap=0) for key in LOW}
    same=np.zeros_like(rec["PAIR"],bool)
    byrank=np.zeros_like(same)
    for im,stem in enumerate(d.stems):
        ii=np.arange(im*100,im*100+100)
        for cat,gi in ix[stem].items():
            rows=ii[d.cls[ii]==cat]
            if not len(rows):
                continue
            assert (np.diff(d.rank[rows])>0).all()
            truth=gt[gi]
            sigs,reach,full,optim,sure=[],[],[],[],[]
            original=np.zeros(len(rows),int)
            follow=np.zeros(len(rows),int)
            visited=ZERO
            prefix=np.zeros(len(gi),float)
            for l,i in enumerate(rows):
                ref=d.rows[i].ref
                k=pos[i]
                opts=[ref.xyxy]
                if k>=0:
                    opts.extend(P.C.box_at(ref,z).xyxy for z in menu[k,1:])
                lines=[P.A.ovs(box,truth) for box in opts]
                tab=[signature(u) for u in lines]
                unique=list(dict.fromkeys(tab))
                menu_ids=[tab.index(s) for s in unique]
                sigs.append(tab)
                full.append(menu_ids)
                if k<0:
                    hi_i=np.array([q for j,q in sorted(lines[0])])
                    reach.append(None)
                    optim.append([0])
                    sure.append([0])
                else:
                    sign,hi_i=certify(ref,truth,menu[k],inside[k],tab,lo[k],hi[k])
                    status[k]=sign
                    different[k]=[s!=tab[0] for s in tab]
                    reach.append(hi_i)
                    optim.append([m for m in menu_ids if sign[m]!=N])
                    sure.append([m for m in menu_ids if sign[m]==W])
                    follow[l]=pi[k]+1 if pair[k] else 0
                    for h,t in enumerate(TH):
                        hit=bool(grab(visited[h],tab[0][h]))
                        bits[k,:,h]=[int(bool(grab(visited[h],s[h])))-int(hit) for s in tab[1:]]
                        if (bits[k,:,h]>0).any():
                            ok=any(q>=t and not visited[h]&(1<<j) for j,q in enumerate(hi_i))
                            needs[k,h]=not ok
                            if not ok:
                                assert (sign[1:][bits[k,:,h]>0]==N).all()
                visited=step(visited,tab[0])
                prefix=np.maximum(prefix,hi_i)
                for j,h in zip(*np.nonzero((saved["PAIR"][gi]==i)&(saved["W0"][gi]<0))):
                    same[gi[j],h]=hi_i[j]<TH[h]
                    byrank[gi[j],h]=prefix[j]<TH[h]
            for key,path in (("W0",original),("PAIR",follow)):
                path_match(rows,sigs,path,gi,rec[key])
            for key,allowed in (("F",full),("notN",optim),("W",sure),("Jrelax",full)):
                caps[key]["gts"]=len(gi)
                tar,tp=upper(sigs,allowed,reach if key=="Jrelax" else None,caps[key])
                flags[key][rows]=tp
                if key in LOW:
                    path,peak,why=witness(sigs,allowed,tar)
                    paths[key][why]+=1
                    paths[key]["peak"]=max(paths[key]["peak"],peak)
                    chosen[key][rows]=path
                    path_match(rows,sigs,path,gi,rec[key])
        if (im+1)%175==0:
            log("image "+str(im+1))
    for key in caps:
        caps[key].pop("gts",None)
    assert (bits==change).all() and np.array_equal(flags["F"],virtual)
    assert all(np.array_equal(saved[k],rec[k]) for k in saved)
    assert (status[np.arange(n),chosen["W"][ids]]==W).all()
    assert not (byrank&~same).any()
    aug=(saved["W0"]<0)&(saved["PAIR"]>=0)
    def formal(sel):
        return dict(threshold=sel.sum(0),events=sel.sum(),gt=sel.any(1).sum(),
                    scenes=len({d.groups[d.rows[i].stem] for i in saved["PAIR"][sel]}))
    np.savez(HERE/"signature.npz",row=ids,scene=sc,code=status,changed=different,inside=inside,
             local_gain=bits>0,local_required=needs,full_rescue=aug,same_required=same,
             by_rank_required=byrank,thresholds=TH)
    np.savez(HERE/"paths.npz",**{"upper_"+k:v for k,v in flags.items()},
             **{"path_"+k:v for k,v in chosen.items()},**{"match_"+k:v for k,v in rec.items()})
    def cnt(mask):
        r=mask.any(1)
        return dict(actions=mask.sum(),rows=r.sum(),scenes=len(np.unique(sc[r])))
    def stages(sel):
        outside=~inside[:,1:]
        alter=different[:,1:]
        gains=(bits>0).any(2)
        require=((bits>0)&needs[:,None,:]).any(2)
        code=status[:,1:]
        return dict(total=cnt(sel),outside=cnt(sel&outside),different=cnt(sel&alter),
                    changed_outside=cnt(sel&alter&outside),gain=cnt(sel&gains),
                    necessary_same=cnt(sel&require),
                    by_code={key:dict(total=cnt(sel&(code==x)),
                                      outside=cnt(sel&(code==x)&outside),
                                      gain=cnt(sel&(code==x)&gains),
                                      changed=cnt(sel&(code==x)&alter)) for key,x in (("W",W),("N",N),("U",U))},
                    local_tp_gain=((bits>0)&sel[:,:,None]).sum((0,1)),
                    necessary_tp_gain=((bits>0)&sel[:,:,None]&needs[:,None,:]).sum((0,1)))
    which=np.arange(8)==pi[:,None]
    scope={"all":np.ones_like(which,bool),"proposal":which,"PAIR":which&pair[:,None]}
    book=dict(actions={k:stages(sel) for k,sel in scope.items()},
              formal_PAIR=dict(rescued=formal(aug),necessary_same_GT=formal(same),
                               necessary_same_GT_by_rank=formal(byrank)),
              thresholds=TH,upper_dp=caps,joint_dp=paths)
    emit("diagnosis.json",book)
    log("identical local flags, original matches and R29 relaxed upper; cross-check paths via E05")
    metric={}
    for key,flag in flags.items():
        metric["U_"+key]=M.ap_virtual(d,flag)
    for key,assignment in chosen.items():
        boxes=b.copy()
        boxes[ids]=menu[np.arange(n),assignment[ids]]
        ap,mp,_,_=P.score(d,boxes,gt,ix)
        assert np.array_equal(mp,rec[key])
        metric["L_"+key]=ap
    for k in ("W0","PAIR"):
        check=np.zeros_like(virtual)
        gi,hh=np.nonzero(rec[k]>=0)
        check[rec[k][gi,hh],hh]=True
        assert np.max(abs(M.ap_virtual(d,check)-old[k]))<1e-8
    for high,low in (("U_F","U_notN"),("U_notN","U_W"),("U_W","L_W"),("U_F","L_F"),
                     ("U_Jrelax","U_W"),("U_F","W0"),("U_F","PAIR"),("U_W","W0")):
        ref=metric[low] if low in metric else old[low]
        assert (metric[high]>=ref-1e-8).all(),(high,low)
    emit("identity.json",dict(protocol=FROZEN,source_SHA={str(k):h for k,h in SHA.items()},
         same_R29_virtual=True,same_action_bits=True,W0_and_PAIR_all_matches_and_AP=True,
         paths_verified_E05=True,images=700,rows=len(b),V=n,GT=len(gt),scenes=len(np.unique(sc)),
         numerical_threads=threadpool_info()))
    return book,metric,chosen


def result(book,metric,old):
    w0=old["W0"]
    names=list(metric)
    means={k:a.mean((0,2)) for k,a in metric.items()}
    def delta(a,b):
        return means[a]-means[b]
    high=delta("U_F","L_W")
    low=np.maximum(0,delta("L_F","U_notN"))
    broad=np.maximum(0,delta("L_F","U_Jrelax"))
    assert (high>=np.maximum(low,broad)-1e-8).all()
    def decide(bound):
        l,u=summary(bound),summary(high)
        supported=dict(point=l["point"]>=.1,confidence=l["ci95"][0]>0,
                       folds=(l["fold"]>0).sum()>=4,sites=book["actions"]["all"]["necessary_same"]["scenes"]>=30)
        close=(u["point"]<.1 and u["ci95"][1]<.1)
        return dict(lower=l,upper=u,width=summary(high-bound),
                    positive_gate=supported,stop_small=close,
                    verdict="NOT_NEEDED_AT_SCALE" if close else "NECESSITY_SUPPORTED" if all(supported.values()) else "UNRESOLVED")
    np.savez(HERE/"bounds.npz",names=names,AP=np.stack(list(metric.values())),W0=w0,
             gap_upper=high,signature_lower=low,broad_lower=broad)
    emit("result.json",dict(freeze=FROZEN,signature=decide(low),broad=decide(broad),
         scores={k:dict(mAP=summary(a.mean((0,2))),AP=summary(a.mean(0)),
             lift=summary((a-w0).mean((0,2))),lift_by_iou=summary((a-w0).mean(0)),
             class_lift=(a-w0)[:,0].mean(1)) for k,a in metric.items()},
         max_errors={label:np.max(abs(metric["U_"+label]-metric["L_"+label])) for label in LOW},
         fits=0,process_s=time.process_time()))


def main():
    assert not (HERE/"result.json").exists() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert os.sched_getaffinity(0)=={6} and os.getpriority(os.PRIO_PROCESS,0)==19
    with threadpool_limits(1):
        assert all(x["num_threads"]==1 for x in threadpool_info())
        log("B700 same identity")
        args=inputs()
        log("loaded, begin certificates")
        book,m,_=audit(*args)
        result(book,m,args[-3])
        log("complete")


if __name__=="__main__":
    main()
