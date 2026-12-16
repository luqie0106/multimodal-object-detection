"""R34-I: exact disjoint image-class endpoint interference, B700 only, no new fits/actions."""
from pathlib import Path
import os
import sys
import time
import gc

import numpy as np
from numba import njit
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
FREEZE="758d7f133e136d9b3265f34aed2075d79a83a943"
SHA={
    PREV/"r28.py":"8d9e67a74c581e70e83e89c7ce1f23b0147f33f8d35eebe8dba33b85b08ec5d3",
    PREV/"lib/r27.py":"4668e0998fee6e9c04b05fc0d5329718488edac563f3f027f396d048eeac1098",
    R.C.B:"3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a",
    R29/"AP.npz":"c1c85ffc53322df6622131cb988ab0871b20f0973451a1229b19eb92ae88665a",
    R29/"matches.npz":"9e89bee758310a6a456c7eab2e4eeef7b10027fb0b0ed49c3de34f2c87f30b38",
}


ARMS=("PAIR","P")
EPS=1e-10


@njit
def exact_ap(n_tp,slots,ims,copies,r_end,bits,switched,swap_im):
    """Reverse precision envelope. Slots[k] counts recall samples requiring k TPs."""
    remain=n_tp
    top=0.
    score=0.
    for j in range(len(ims)-1,-1,-1):
        image=ims[j]
        hit=switched[j] if image==swap_im else bits[j]
        if not hit:
            continue
        for back in range(copies[image]):
            assert remain>0
            top=max(top,remain/(r_end[j]-back))
            score+=slots[remain]*top
            remain-=1
    assert remain==0
    return 100*score/101


@njit
def overlays(W,den,all_im,rows,u,y0,y1,changed):
    # rows indexed within a class; u is that class's union of original and edited TP images,
    # repeated for every TP-eligible row, in the original score/tie order.
    metrics=np.zeros((len(W),5))
    blocks=np.zeros((len(W),len(changed),2))
    ends=np.empty(len(rows),np.int64)
    diff=np.zeros(W.shape[1],np.int64)
    slots=np.empty(den.max()+1,np.int64)
    rank=np.empty(len(all_im),np.int64)
    for z in range(len(W)):
        n=den[z]
        if n==0:
            continue
        w=W[z]
        nr=0
        for j,im in enumerate(all_im):
            nr+=w[im]
            rank[j]=nr
        slots[:n+1]=0
        for s in range(101):
            m=s*n//100+1
            if m<=n:
                slots[m]+=1
        n0=n1=0
        diff[:]=0
        for j in range(len(rows)):
            ends[j]=rank[rows[j]]
            c=w[u[j]]
            if y0[j]:
                n0+=c
                diff[u[j]]-=c
            if y1[j]:
                n1+=c
                diff[u[j]]+=c
        assert n0<=n and n1<=n
        f0=exact_ap(n0,slots,u,w,ends,y0,y1,-1)
        f1=exact_ap(n1,slots,u,w,ends,y1,y0,-1)
        metrics[z,0]=f0
        metrics[z,1]=f1
        metrics[z,2]=100*(n1-n0)/n
        for k,i in enumerate(changed):
            if not w[i]:
                continue
            assert 0<=n0+diff[i]<=n and 0<=n1-diff[i]<=n
            m=exact_ap(n0+diff[i],slots,u,w,ends,y0,y1,i)-f0
            e=f1-exact_ap(n1-diff[i],slots,u,w,ends,y1,y0,i)
            blocks[z,k,0]=m
            blocks[z,k,1]=e
            metrics[z,3]+=m
            metrics[z,4]+=e
    return metrics,blocks


def prepare():
    for path,h in SHA.items():
        assert R.sha(path)==h,path
    d,streams=P.trace()
    del streams
    gc.collect()
    gt,gc0,ix=T.gt_index(d)
    gi=np.array([i for i,s in enumerate(d.stems) for _ in d.gt[s]])
    scene=np.asarray([d.groups[s] for s in d.stems])
    assert len(gi)==5296 and len(np.unique(scene))==290
    w=d.W[:606].astype(np.int64)
    assert (w==d.W[:606]).all() and (w[0]==1).all() and (w>=0).all()
    cnt=np.zeros((700,12),int)
    np.add.at(cnt,(gi,gc0),1)
    den=w@cnt
    with np.load(R29/"AP.npz") as f:
        keys=f["arms"].tolist()
        ap=f["AP"]
        old={k:ap[keys.index(k)] for k in ("W0",*ARMS)}
    flags={}
    with np.load(R29/"matches.npz") as matches:
        for k in old:
            q=matches[k]
            assert q.shape==(5296,10) and (q>=-1).all() and (q<70000).all()
            g,t=np.nonzero(q>=0)
            r=q[g,t]
            assert (gi[g]==d.im[r]).all() and (gc0[g]==d.cls[r]).all()
            y=np.zeros((70000,10),bool)
            y[r,t]=True
            assert y.sum()==len(g)
            flags[k]=y
        b=np.asarray([row.ref.xyxy for row in d.rows])
        wa,wm,_,_=P.score(d,b,gt,ix)
        assert np.array_equal(wm,matches["W0"]) and np.max(abs(wa-old["W0"]))<1e-8
    exact={}
    for arm in ARMS:
        y0=flags["W0"]
        y1=flags[arm]
        block_ids=np.unique(12*d.im[(y0!=y1).any(1)]+d.cls[(y0!=y1).any(1)])
        idx=np.full(700*12,-1,int)
        idx[block_ids]=np.arange(len(block_ids))
        jobs=[]
        support=np.zeros((len(block_ids),2),bool)
        for c,order in enumerate(d.orders):
            ids=np.flatnonzero(d.cls==c)
            assert np.array_equal(ids[np.argsort(-d.s[ids],kind="stable")],order)
            im=d.im[order]
            a0,a1=y0[order],y1[order]
            for i in np.unique(im[(a0!=a1).any(1)]):
                sel=(im==i)
                signed=np.cumsum(a1[sel].astype(np.int64)-a0[sel].astype(np.int64),axis=0)
                support[idx[i*12+c]]=[(signed>0).any(),(signed<0).any()]
            for t in range(10):
                u=np.flatnonzero(a0[:,t]|a1[:,t])
                active=np.unique(im[a0[:,t]!=a1[:,t]])
                bindex=idx[active*12+c]
                assert (bindex>=0).all()
                jobs.append((c,t,bindex,(den[:,c].copy(),im,u,im[u],a0[u,t],a1[u,t],active)))
        assert support.any(1).all()
        exact[arm]=dict(ids=block_ids,support=support,jobs=jobs,
                        block=np.zeros((606,len(block_ids),2)),state=np.zeros((606,12,10,5)))
    emit("identity.json",dict(frozen=FREEZE,asset_sha={str(p):v for p,v in SHA.items()},
                threads=threadpool_info(),W0_mapping_exact=True,order_exact=True,
                images=len(d.stems),scenes=len(np.unique(scene)),counts=cnt.sum(0),
                cols=R.CLASSES,TPs={k:v.sum(0) for k,v in flags.items()}))
    np.savez(HERE/"source_order.npz",stems=d.stems,scene=scene,im=d.im,category=d.cls,
             conf=d.s,rank=d.rank,images_per_draw=w,gt_counts=cnt,**flags)
    return w,old,exact,scene


def run_chunk(w,old,plans,lo,hi):
    errors={}
    for arm,v in plans.items():
        for c,t,index,(den,*kwargs) in v["jobs"]:
            z,r=overlays(w[lo:hi],den[lo:hi],*kwargs)
            v["state"][lo:hi,c,t]=z
            v["block"][lo:hi,index,:]+=r/120
        for i,k in enumerate(("W0",arm)):
            err=np.max(np.abs(v["state"][lo:hi,:,:,i]-old[k][:,lo:hi].transpose(1,0,2)))
            errors[arm+"/"+k]=err
            assert err<1e-8,(k,err)
        assert np.max(abs(v["block"][lo:hi].sum(1)-v["state"][lo:hi,:,:,3:].mean((1,2))))<1e-8
    return errors


def assess(arm,plan,scene):
    ids=plan["ids"]
    support=plan["support"]
    data=plan["state"]
    m,e=plan["block"].transpose(2,0,1)
    bscene=scene[ids//12]
    # A pre-registered tolerance only for direction signs. AP arithmetic stays unrounded.
    def sgn(x):
        return (x>EPS).astype(int)-(x<-EPS).astype(int)
    x=sgn(m)
    y=sgn(e)
    plus,minus=support.T
    assert ((x[:,~minus]>=0)&(y[:,~minus]>=0)).all()
    assert ((x[:,~plus]<=0)&(y[:,~plus]<=0)).all()
    mixed=plus&minus
    flip=x*y<0
    assert not flip[:,~mixed].any()
    changed=(x==0)^(y==0)
    def groups(mask):
        return dict(blocks=mask.sum(),scenes=len(np.unique(bscene[mask])))
    def share(mask):
        den=np.abs(e).sum(1)
        return np.divide((np.abs(e)*mask).sum(1),den,out=np.full(606,np.nan),where=den>0)
    L=share(flip)
    flipsummary=summary(L)
    count=groups(flip[0])
    census=dict(active=groups(plus|minus),dominant=groups(plus&~minus),dominated=groups(minus&~plus),
                mixed=groups(mixed),strict_flips=count,zero_changes=groups(changed[0]),
                exit_abs=summary(np.abs(e).sum(1)),exit_flip_abs=summary((np.abs(e)*flip).sum(1)),
                by_sign={f"{i},{j}":groups((x[0]==i)&(y[0]==j)) for i in (-1,0,1) for j in (-1,0,1)})
    v0,v1,r,M,E=data.transpose(3,0,1,2)
    delta=v1-v0
    I=delta-M
    values=dict(delta=delta,recall=r,isolated=M,terminal=E,isolated_minus_recall=M-r,
                interference=I,terminal_minus_delta=E-delta)
    assert np.max(abs(r+(M-r)+I-delta))<1e-9
    ma={key:summary(a.mean((1,2))) for key,a in values.items()}
    th={key:summary(a.mean(1)) for key,a in values.items()}
    h=ma["interference"]
    lo,hi=h["ci95"]
    scale=h["valid"]>=570 and abs(h["point"])>=.10 and (lo>0 or hi<0) and (
        (h["fold"]*h["point"]>0).sum()>=4)
    small=h["valid"]>=570 and lo>-.10 and hi<.10
    price="MATERIAL" if scale else ("BELOW_SCALE" if small else "UNRESOLVED")
    has_support=census["mixed"]["scenes"]>=30
    reversal=(has_support and count["scenes"]>=30 and flipsummary["valid"]>=570 and
              L[0]>=.1 and flipsummary["ci95"][0]>.05 and (L[601:]>=.1).sum()>=4)
    direction="CONTEXT_REVERSAL" if reversal else ("NO_CERTIFICATE_SUPPORT" if not has_support else "NOT_ESTABLISHED")
    np.savez(HERE/(arm+".npz"),block=ids,prefix_support=support,m=m,e=e,share=L,states=data)
    return dict(main=ma,threshold=th,census=census,L=flipsummary,
               all_blocks_sign_certified=True,net_gate=price,reversal_gate=direction,passed=scale and reversal)


def main():
    assert not (HERE/"result.json").exists() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert os.sched_getaffinity(0)=={6} and os.getpriority(os.PRIO_PROCESS,0)==19
    with threadpool_limits(1):
        assert all(v["num_threads"]==1 for v in threadpool_info())
        log("B700 W0 and frozen match identities")
        w,old,plans,scene=prepare()
        log("pilot: first 32 with compile")
        start=time.process_time()
        err0=run_chunk(w,old,plans,0,32)
        used=time.process_time()
        pilot=used-start
        prior=int((HERE/"PRIOR_CORE_SEC_CEIL").read_text())
        forecast=used+prior+pilot*(574/32)*1.50+30
        receipt=dict(total_s_projected=forecast,prior=prior,cpu_s=used,measured_s=pilot,
                     max_e05_error=err0,admit=forecast<1185)
        emit("admission.json",receipt)
        if not receipt["admit"]:
            emit("result.json",dict(freeze=FREEZE,verdict="STOP_BUDGET",admission=receipt))
            return
        log("admitted; remaining 574 resamples")
        err=run_chunk(w,old,plans,32,606)
        findings={k:assess(k,plans[k],scene) for k in ARMS}
        decision="CONTEXT_RESEARCH_REVIEW_ONLY" if findings["PAIR"]["passed"] else "STOP"
        emit("result.json",dict(freeze=FREEZE,verdict=decision,full_e05_max_err=err0,
              remaining_e05_max_err=err,fits=0,policies_added=0,arms=findings,process_s=time.process_time()))
        log(decision)


if __name__=="__main__":
    main()
