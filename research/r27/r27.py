"""Frozen 7307957 R27: B700 only, no model imports or detector forward."""
import json
import os
import sys
import gc
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
RUN = ROOT/"runs/research"
sys.path.insert(0, str(RUN/"r22-kiro-20261215"))
import r22 as R
from e05_competition_eval import score_competition, valid_box

C, A = R.C, R.A
NAMES = ("F","G","GLP","GHP","GHL","PERM")
BLOCKS = ("GHLP", "G", "GLP", "GHP", "GHL", "GHLP")
T = (.75,.90,.95)
TIDX = np.array([5,8,9])
CK = "4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748"
HASH = {
    "parents.npz": "fb3666d928812f9f0ad4d05b6855e2f3d830dd3fe5847c1c884e032af231302a",
    "requests.npz": "d94642375116d59b54a6877a9196e2d1f72d47b8e17555f586ce6ac991d8a347",
    "fdr.npz": "2ec3187e93e60dc80f1b5a9f586aec4c314714e7b600a6cc0531950ead0220ea",
    "fdr_actions.npz": "a9addaf123554d32c97814d55901eae4137c4ebbdc1b3ec19894f9637ca20d15",
}

def emit(name, payload):
    def clean(a):
        if isinstance(a, dict): return {str(k):clean(v) for k,v in a.items()}
        if isinstance(a,np.ndarray): return clean(a.tolist())
        if isinstance(a,(list,tuple)): return [clean(x) for x in a]
        if isinstance(a,np.generic): return clean(a.item())
        if isinstance(a,float) and not np.isfinite(a): return None
        return a
    p=HERE/name
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean(payload),ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    tmp.replace(p)

def logged(s):
    print(s,"core_s",round(time.process_time(),3),flush=True)

def xy(a):
    return np.c_[a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2]

def legal(a):
    return np.isfinite(a).all(1)&(a>=0).all(1)&(a<=1).all(1)&(a[:,2:]>a[:,:2]).all(1)

def iou_mat(a,b):
    wh=np.maximum(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]),0)
    inter=wh[...,0]*wh[...,1]
    sa=np.prod(a[:,2:]-a[:,:2],axis=1)
    sb=np.prod(b[:,2:]-b[:,:2],axis=1)
    return inter/np.maximum(sa[:,None]+sb[None,:]-inter,1e-30)

def trace():
    # Capture the read-only streams feeding the R20 trace. Do not re-export raw candidates.
    streams=[]
    base=C.trace
    def intercept(per,ww,verify=True):
        streams.append(per)
        return base(per,ww,verify)
    C.trace=intercept
    try:
        d=R.initialize()
    finally:
        C.trace=base
    assert len(streams)==700 and len(d.stems)==700 and len(d.scene)==290 and d.nc.sum()==5296
    assert abs(d.ref_ap[0,0]-43.30130565)<1e-6
    assert len(d.rows)==70000 and np.all(np.bincount(d.im)==100)
    return d,streams

def features(d, streams):
    qdir=RUN/"r24-a-20261215"
    fdir=RUN/"r25-b-mh-20261215"
    for p in (qdir/"parents.npz",qdir/"requests.npz",fdir/"fdr.npz",fdir/"fdr_actions.npz"):
        assert R.sha(p)==HASH[p.name], str(p)
    for p in (qdir/"capture.json",fdir/"capture.json"):
        assert R.read(p)["checkpoint"]==CK
    assert R.read(fdir/"capture.json")["max_error"]<1e-5
    b=np.array([r.ref.xyxy for r in d.rows],np.float64)
    s=np.tile(d.wh,2)
    counts=np.zeros((70000,3),np.int32)
    highest=np.zeros((70000,3,5),np.float64)
    i0=b.copy()
    i1=b.copy()
    for k,row in enumerate(d.rows):
        t=row.a
        i0[k]=np.minimum(b[k],t[:,4:].min(0))
        i1[k]=np.maximum(b[k],t[:,4:].max(0))
        for j in range(3):
            m=t[t[:,3]==j]
            counts[k,j]=len(m)
            if len(m):
                n=m[np.argmax(m[:,1]/m[:,2])]
                highest[k,j]=np.r_[n[1]/n[2],(n[4:]-b[k])/s[k]]
    members=(counts>0).all(1)
    assert int(members.sum())==15254 and int((members&d.m).sum())==3357
    with np.load(qdir/"parents.npz") as p, np.load(qdir/"requests.npz") as v:
        assert d.stems==list(p["stems"])==list(v["stems"])
        assert np.array_equal(d.dim,p["dims"]) and np.array_equal(d.cls,p["cls"])
        assert np.array_equal(d.s,p["confidence"])
        assert np.array_equal(p["boxes"],[r.ref.xywh for r in d.rows])
        h=v["hidden"]
        assert h.shape==(700,100,256) and h.dtype==np.float32
        h=h.reshape(70000,256)
        q=np.clip(xy(v["raw_cxcywh"].reshape(-1,4).astype(float)),0,1)

    with np.load(fdir/"fdr_actions.npz") as link:
        linked=link["linked"]; queries=link["queries"]
    assert linked.shape==queries.shape==(54288,) and (np.diff(linked)>0).all()
    assert (linked>=0).all() and (linked<70000).all()
    assert (queries>=0).all() and (queries<210000).all() and np.array_equal(queries//300,d.im[linked])

    sel=members[linked]&legal(q[linked])
    ids=linked[sel]
    qids=queries[sel]
    with np.load(fdir/"fdr.npz") as z:
        assert list(z["stems"])==d.stems and np.array_equal(z["query"],np.arange(300))
        flat=z["top_flat"]
        assert flat.shape==(700,300) and (flat>=0).all() and (flat<3600).all()
        native=z["native"]
        assert native.shape==(700,300,6)
        ii=d.im[ids]
        ident=(flat[ii]//12==qids[:,None]%300)&(flat[ii]%12==d.cls[ids,None])&(native[ii,:,5]>=.001)
        assert (ident.sum(1)==1).all()
        n0=xy(z["boxes"].reshape(-1,4)[qids].astype(float))
        n=np.clip(n0,0,1)
        nf=xy(native[ii,np.argmax(ident,axis=1),1:5].astype(float))
        assert np.max(abs(n-nf))<=1e-6
        # Historical match is same-image/same-class at IoU>=.50, not BF16 row identity.
        wh=np.maximum(np.minimum(nf[:,2:],b[ids,2:])-np.maximum(nf[:,:2],b[ids,:2]),0)
        u=wh.prod(1)
        ov=u/(np.prod(nf[:,2:]-nf[:,:2],axis=1)+d.wh[ids].prod(1)-u)
        assert (ov>=.50-1e-12).all()
        ref=z["ref"].reshape(-1,4)[qids].astype(float)
        assert (ref[:,2:]>0).all() and abs(float(z["reg_scale"].item()))>0
        t=z["project"].reshape(33).astype(float)
        p=softmax(z["corners"].reshape(-1,4,33)[qids].astype(float),axis=2)
    del ident,native
    grid=np.vstack((-t[::-1],-t[::-1],t,t))
    p[:,:2]=p[:,:2,::-1].copy()
    lo=np.empty((len(ids),4,2))
    full=np.empty_like(p)
    for k in range(4):
        t=grid[k]
        assert (np.diff(t)>0).all()
        span=np.stack((np.ones(33),t,t*t),axis=1)
        u=np.linalg.qr(span,mode="reduced")[0]
        lo[:,k]=p[:,k]@span[:,1:]
        full[:,k]=p[:,k]-(p[:,k]@u)@u.T
    j0=i0[ids].copy(); j1=i1[ids].copy()
    for k,im in enumerate(d.stems):
        for c in range(12):
            rows=np.flatnonzero((d.im[ids]==k)&(d.cls[ids]==c))
            if not len(rows): continue
            pool=np.array([v.xyxy for vs in streams[k] for v in vs if v.category==c])
            # IoU uses unrounded source boxes; the stored support box uses image clipping.
            if len(pool):
                ov=iou_mat(b[ids[rows]],pool)>=.50
                clipped=np.clip(pool,0,1)
                for j,mask in zip(rows,ov):
                    if mask.any():
                        j0[j]=np.minimum(j0[j],clipped[mask].min(0))
                        j1[j]=np.maximum(j1[j],clipped[mask].max(0))
    j0=np.minimum(np.minimum(j0,q[ids]),nf)
    j1=np.maximum(np.maximum(j1,q[ids]),nf)
    assert (j0<=b[ids]).all() and (j1>=b[ids]).all()
    dr=d.dim[d.im[ids]]
    dims=d.wh[ids]*dr
    delta=lambda a:(a-b[ids])/s[ids]
    G=np.column_stack((np.eye(12)[d.cls[ids]],b[ids],d.s[ids],(dr==[640,360]).all(1),
         np.log(dims),counts[ids],highest[ids].reshape(-1,15),delta(i0[ids]),delta(i1[ids]),
         delta(j0),delta(j1),delta(q[ids]),delta(nf),delta(n0),delta(xy(ref))))
    feats=dict(G=G,H=h[ids],L=lo.reshape(-1,8),P=full.reshape(-1,132))
    assert all(np.isfinite(v).all() for v in feats.values())
    receipt=dict(asset_sha=HASH, raw=d.info["paths"], checkpoint=CK, images=700, scenes=290, rows=70000,
                 three_families=15254, associated=54288, three_and_associated=int(members[linked].sum()),
                 apply=len(ids),apply_scenes=len({d.groups[d.rows[k].stem] for k in ids}),matched=int(d.m[ids].sum()),
                 repeated_queries=int(len(qids)-len(np.unique(qids))),near_native_max=float(abs(n-nf).max()),
                 columns={k:v.shape[1] for k,v in feats.items()})
    emit("admission.json",receipt)
    return b,s,ids,(i0[ids],i1[ids],j0,j1),feats,dims.prod(1)

def paired_summary(a):
    a=np.asarray(a,dtype=float); z=a[1:601]
    lo=np.full(a.shape[1:],np.nan); hi=lo.copy()
    count=np.isfinite(z).sum(0)
    for k in np.ndindex(lo.shape):
        if count[k]>=570:
            lo[k],hi[k]=np.nanpercentile(z[(slice(None),)+k],[2.5,97.5])
    return dict(point=a[0],ci95=[lo,hi],valid=count,fold=a[601:606])

def per_donor(d, ids, tr, area, fold):
    a,s=area[tr],d.s[ids[tr]]
    tert=lambda v:np.searchsorted(np.quantile(v,[1/3,2/3],method="linear"),v,side="left")
    cell=9*d.cls[ids[tr]]+3*tert(a)+tert(s)
    donor=np.arange(len(tr))
    rng=np.random.default_rng(20261227+fold)
    for k in np.unique(cell):
        k=rng.permutation(np.flatnonzero(cell==k))
        donor[k]=np.roll(k,1)
    gs=np.array([d.groups[d.rows[i].stem] for i in ids[tr]])
    return donor,int((donor==np.arange(len(tr))).sum()),int((gs==gs[donor]).sum())

def oof_fit(d, ids, feats, area, y):
    fo=d.fo[ids]
    pred=np.full((6,len(ids),4),np.nan)
    meta=[]
    for fold in range(5):
        tr=np.flatnonzero((fo!=fold)&d.m[ids])
        te=np.flatnonzero(fo==fold)
        assert not {d.groups[d.rows[i].stem] for i in ids[tr]}&{d.groups[d.rows[i].stem] for i in ids[te]}
        perm,si,ss=per_donor(d,ids,tr,area,fold)
        meta.append(dict(train=len(tr),test=len(te),same_scene=ss,singletons=si))
        yt=y[tr]
        avg=yt.mean(0)
        trv={}; tev={}
        for k,v in feats.items():
            z=v[tr].astype(float)
            mu=z.mean(0); sd=z.std(0); good=sd>=1e-8
            den=np.where(good,sd,1)*np.sqrt(v.shape[1])
            trv[k]=np.where(good,(z-mu)/den,0)
            tev[k]=np.where(good,(v[te].astype(float)-mu)/den,0)
        for i,n in enumerate(BLOCKS):
            x=np.column_stack([trv[k] if i!=5 or k=="G" else trv[k][perm] for k in n])
            cov=x.T@x/len(x)
            cov.flat[::len(cov)+1]+=.1
            coef=np.linalg.solve(cov,x.T@(yt-avg)/len(x))
            pred[i,te]=avg+np.column_stack([tev[k] for k in n])@coef
    assert np.isfinite(pred).all()
    return pred,meta

def avg_by_im(w, im, x, den=None):
    if den is None: den=np.ones(len(im))
    a=w@np.bincount(im,weights=x,minlength=700)
    b=w@np.bincount(im,weights=den,minlength=700)
    v=np.full(w.shape[0],np.nan,float)
    return np.divide(a,b,out=v,where=b>0)

def direction(d,ids,pred,r):
    w=d.W[:606]
    im=d.im[ids]
    gs=np.array([d.groups[d.rows[k].stem] for k in ids])
    count=[]; stages={}
    sample=[(k,sign, np.isfinite(r[:,k])&(r[:,k]*sign>=.005)) for k in range(4) for sign in (-1,1)]
    for k,sign,m in sample:
        count.append(dict(edge=k,sgn=sign,edges=int(m.sum()),scenes=len(set(gs[m]))))
    for j,key in enumerate(NAMES):
        per=[]
        for k,sign,m in sample:
            t=pred[j,m,k]*sign
            per.append(avg_by_im(w,im[m],(t>0)+.5*(t==0)))
        v=np.mean(per,axis=0)
        valid=np.isfinite(r)
        ii=np.repeat(im[:,None],4,axis=1)
        z=np.clip(pred[j],-1,1)*.02
        delta=avg_by_im(w,ii[valid],((r-z)**2-r*r)[valid])
        internal=valid&(r==0)
        zero_amp=avg_by_im(w,ii[internal], np.abs(z[internal]))
        stages[key]=(v,dict(BA=paired_summary(v),cells=paired_summary(np.array(per).T),mse_delta_zero=paired_summary(delta),
                            internal_mean_absolute_dose=paired_summary(zero_amp),
                            internal_nonzero=paired_summary(avg_by_im(w,ii[internal],(z[internal]!=0).astype(float))),
                            request_quantiles=np.quantile(r[valid],[0,.1,.25,.5,.75,.9,1]),
                            prediction_quantiles=np.quantile(z[valid],[0,.1,.25,.5,.75,.9,1])))
    f=stages["F"][0]
    diff={k:paired_summary(f-(stages[k][0] if k!="chance" else .5)) for k in
          ("G","PERM","chance","GHL","GLP","GHP")}
    gate=dict(support=all(q["edges"]>=50 and q["scenes"]>=20 for q in count), point=bool(f[0]>=.52),
              lower=all(diff[k]["ci95"][0]>0 for k in ("G","PERM","chance")))
    return dict(support=count,arms={k:v[1] for k,v in stages.items()},F_minus=diff,gate=gate,
                passed=all(gate.values()))

def actions(b,s,interval,pred):
    i0,i1,j0,j1=interval
    fwd={}; fb={}; rev=None
    for k,z in zip(NAMES,pred):
        d=np.sign(z)*np.maximum(0.,np.minimum(np.minimum(.02*s*np.abs(z),.02*s),np.minimum(b,1-b)))
        m=~(legal(b+d)&legal(b-d))
        d[m]=0
        fwd[k]=b+d
        fwd[k][m]=b[m]
        fb[k]=int(m.sum())
        if k=="F": rev=b-d
    assert np.max(abs(abs(rev-b)-abs(fwd["F"]-b)))<=2e-16
    fwd["W0"]=b.copy()
    fwd["REV"]=rev
    fwd["CLIP"]=np.clip(fwd["F"],j0,j1)
    return fwd,fb

def score(d,allcoords,gtxy,gtidx):
    # Same matching/stable AP convention as E05 and R25-B mapping without duplicate per-arm prep.
    preds={}; ids=np.arange(70000).reshape(700,100)
    maps=np.full((len(gtxy),10),-1,np.int32)
    flag=np.zeros((70000,10),bool)
    wg=d.W[:606]
    for i,s in enumerate(d.stems):
        src=ids[i]
        preds[s]=[r if r.xyxy==tuple(q) else C.box_at(r,q) for r,q in zip(d.ref[s],allcoords[src])]
        assert all(valid_box(r) for r in preds[s])
        for c,gt in gtidx[s].items():
            zz=src[d.cls[src]==c]
            if not len(zz):continue
            table=[A.ovs(b.xyxy,gtxy[gt]) for j,b in zip(src,preds[s]) if d.cls[j]==c]
            for k,t in enumerate(R.T):
                match=A.assign(table,t,len(gt))
                ok=match>=0
                maps[gt[match[ok]],k]=zz[ok]
                flag[zz[ok],k]=True
    ap=np.empty((12,len(wg),10))
    env=np.zeros((12,10,101))
    ns=np.array([np.bincount([v.category for v in d.gt[im]],minlength=12) for im in d.stems])
    for c,z in enumerate(d.orders):
        mask=flag[z].T
        cnt=mask.sum(1)
        pos=np.nonzero(mask)[1]
        n=wg@ns[:,c]
        ap[c]=R.paired(wg,n,d.im[z],pos,np.r_[0,cnt.cumsum()])
        if n[0]:
            for k in range(10):
                where=np.flatnonzero(mask[k])
                prec=np.arange(1,len(where)+1)/(1+where)
                prec=np.r_[np.maximum.accumulate(prec[::-1])[::-1],0.]
                j=np.arange(101)*n[0]//100
                env[c,k]=prec[np.minimum(j,len(where))]
    m=score_competition(d.gt,preds)
    # Validate every arm's actual AP vector (with native stable sorting and API).
    assert np.max(abs(ap[:,0]-100*np.array([list(m["per_class"][k]["by_iou"].values()) for k in R.CLASSES])))<1e-8
    aud=dict(mAP12=paired_summary(ap.mean((0,2))),AP=paired_summary(ap.mean(0)),
             mAP10=paired_summary(ap[~np.isin(R.CLASSES,("ball","tricycle"))].mean((0,2))),
             per_class=ap[:,0],formal_tp=(maps>=0).sum(0))
    return ap,maps,env,aud

def budgets_progress(k,allcoords,gtxy,gtidx,d):
    logged("D1 "+k)
    ap,mp,env,aud=score(d,allcoords,gtxy,gtidx)
    return ap,mp,env,aud


def group_risk(gain,loss,good,other):
    return dict(rescued=gain.sum(0),lost=loss.sum(0),old_good=good.sum(0),old_miss=other.sum(0),
                rescue_rate=np.divide(gain.sum(0),other.sum(0),out=np.full(3,np.nan),where=other.sum(0)>0),
                damage_rate=np.divide(loss.sum(0),good.sum(0),out=np.full(3,np.nan),where=good.sum(0)>0))

def risk(d, ids, b, gt, m, gcls, maps, envs, saved, verified):
    qi=ids[m]
    v=lambda name:iou_mat_diag(saved[name][m],gt)
    W=d.W[:606]
    out={}
    for base in ("W0","CLIP"):
        v0,v1=v(base),v("F")
        a=(v0[:,None]>=T); y=(v1[:,None]>=T)
        gain=~a&y; loss=a&~y
        fixed=group_risk(gain,loss,a,~a)
        fixed["same_side_real_excess"]=group_risk(gain&verified[:,None],loss&verified[:,None],
                                                   a&verified[:,None],~a&verified[:,None])
        p,q=maps[base][:,TIDX],maps["F"][:,TIDX]
        a=(p>=0); y=(q>=0)
        gain=~a&y; loss=a&~y
        formal=group_risk(gain,loss,a,~a)
        formal["reassigned"]=((p!=q)&a&y).sum(0)
        formal["per_class"]={k:group_risk(gain[gcls==j],loss[gcls==j],a[gcls==j],~a[gcls==j])
                              for j,k in enumerate(R.CLASSES)}
        a10=a&(p%100<10); y10=y&(q%100<10)
        formal["top10_hit_changes"]=group_risk(~a10&y10,a10&~y10,a10,~a10)
        env=100*(envs["F"]-envs[base])
        out[base]=dict(fixed=fixed,formal=formal,
                       precision_envelope_pos=np.maximum(env,0).mean((0,2)),
                       precision_envelope_neg=np.minimum(env,0).mean((0,2)))
    return out

def iou_mat_diag(a,g):
    wh=np.maximum(np.minimum(a[:,2:],g[:,2:])-np.maximum(a[:,:2],g[:,:2]),0)
    v=wh.prod(1)
    return v/(np.prod(a[:,2:]-a[:,:2],axis=1)+np.prod(g[:,2:]-g[:,:2],axis=1)-v)

def interval_stats(d,ids, interval,a,s,g,m):
    i0,i1,j0,j1=interval
    tol=s*1e-6
    c=a["F"]
    out={}
    for name,b in a.items():
        in_i=(b>=i0-tol)&(b<=i1+tol)
        in_j=(b>=j0-tol)&(b<=j1+tol)
        assert not np.any(in_i&~in_j)
        ex=(b-np.clip(b,j0,j1))/s
        out[name]=dict(rows=[in_i.all(1).sum(),(in_j.all(1)&~in_i.all(1)).sum(),(~in_j.all(1)).sum()],
                       edges=[in_i.sum(),(in_j&~in_i).sum(),(~in_j).sum()],
                       outside_J_abs_quantiles=np.quantile(abs(ex[~in_j]),[0,.25,.5,.75,1]) if (~in_j).any() else [],
                       material_ext_edges=(abs(ex)>=.005).sum(),
                       acted_rows=np.any(abs(b-a["W0"])>tol,axis=1).sum())
    ex=(c-np.clip(c,j0,j1))/s
    x=(abs(ex[m])>=.005)
    r=(g-np.clip(g,j0[m],j1[m]))/s[m]
    zz=ex[m]
    ok=np.sign(zz)==np.sign(r)
    ins=np.abs(r)<=1e-6
    good=x&ok&~ins
    off=abs(c[m]-g)/s[m]
    ctl=abs(a["CLIP"][m]-g)/s[m]
    dif=off-ctl
    scenes=len({d.groups[d.rows[i].stem] for i in ids[m][x.any(1)]})
    by={}
    for name,v in dict(correct=good,wrong=x&~ok&~ins,target_inside=x&ins).items():
        by[name]=dict(edges=v.sum(),err_reduced=(v&(dif<0)).sum(),err_increased=(v&(dif>0)).sum(),
                      err_delta=dif[v].mean() if v.any() else None)
    return dict(arms=out,material_ext_matched_scenes=scenes,material_ext_matched_edges=x.sum(),
                material_ext_err_delta=dif[x].mean() if x.any() else None,breakdown=by),good.any(1)

def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
    with threadpool_limits(1):
        logged("start B700; sources identity check")
        d,streams=trace()
        b,s,ids,interval,feats,area=features(d,streams)
        del streams
        gc.collect()
        logged(f"admitted {len(ids)}")
        i0,i1,j0,j1=interval
        m=d.m[ids]
        g=np.array([d.rows[k].gt for k in ids[m]])
        r=np.full((len(ids),4),np.nan)
        r[m]=(g-np.clip(g,j0[m],j1[m]))/s[ids][m]
        y=np.clip(r/.02,-1,1)
        oof_path=HERE/"oof.npz"
        if oof_path.exists():
            parent=HERE/"parent-admission.json"
            assert parent.exists() and R.read(parent)["asset_sha"]==HASH and R.read(parent)["raw"]==d.info["paths"]
            with np.load(oof_path) as frozen:
                assert tuple(frozen["names"])==NAMES and np.array_equal(frozen["row"],ids)
                assert np.array_equal(frozen["fold"],d.fo[ids])
                oof=frozen["pred"]
                assert oof.shape==(6,len(ids),4) and np.isfinite(oof).all()
            meta=[]
            # Read only fold ownership and the deterministic permutation bookkeeping, no fits.
            for f in range(5):
                tr=np.flatnonzero((d.fo[ids]!=f)&d.m[ids])
                te=np.flatnonzero(d.fo[ids]==f)
                _,si,ss=per_donor(d,ids,tr,area,f)
                meta.append(dict(train=len(tr),test=len(te),same_scene=ss,singletons=si))
            logged("reused intact cached OOF; no fit; SHA256 "+R.sha(oof_path))
        else:
            oof,meta=oof_fit(d, ids, feats, area, y)
            np.savez(oof_path, names=NAMES,row=ids,pred=oof,fold=d.fo[ids])
        del feats
        d0=direction(d,ids,oof,r)
        d0["fold_fit_receipt"]=meta
        emit("direction.json",d0)
        logged(f"D0 complete pass={d0['passed']}; D1 will execute regardless")
        coords,fb=actions(b[ids],s[ids],interval,oof)
        evidence,verified=interval_stats(d,ids,interval,coords,s[ids],g,m)
        np.savez(HERE/"actions.npz",row=ids,stem=d.stems,fold=d.fo[ids],
                 i_min=i0,i_max=i1,j_min=j0,j_max=j1,**coords)
        gtxy=np.asarray([v.xyxy for st in d.stems for v in d.gt[st]],np.float64)
        cls=np.asarray([v.category for st in d.stems for v in d.gt[st]])
        gi=0; gtidx={}
        for st in d.stems:
            gg=defaultdict(list)
            for o in d.gt[st]:
                gg[o.category].append(gi)
                gi+=1
            gtidx[st]={k:np.array(v,int) for k,v in gg.items()}
        aps={}; maps={}; envs={}; sdoc={}
        for k in ("W0",*NAMES,"REV","CLIP"):
            z=b.copy(); z[ids]=coords[k]
            aps[k], maps[k], envs[k], sdoc[k]=budgets_progress(k,z,gtxy,gtidx,d)
            # Retain valid completed indicators in case of resource stop.
            emit("partial_scores.json",sdoc)
        assert abs(aps["W0"].mean(0)-d.ref_ap[:606,1:]).max()<1e-8
        rr=risk(d,ids,b,g,m,cls,maps,envs,coords,verified)
        for k in ("W0","CLIP"):
            observed=aps["F"][:,0,:].mean(0)-aps[k][:,0,:].mean(0)
            assert np.max(np.abs(observed-rr[k]["precision_envelope_pos"]-rr[k]["precision_envelope_neg"]))<1e-8
        np.savez(HERE/"matches.npz",**{k:maps[k] for k in ("W0","F","CLIP")})
        dif={k:paired_summary((aps["F"]-v).mean((0,2))) for k,v in aps.items() if k!="F"}
        diff_ap=(aps["F"]-aps["W0"]).mean(0)
        lp=lambda k:float(dif[k]["ci95"][0])>0
        gate=dict(direction=d0["passed"],outside_support=evidence["material_ext_matched_scenes"]>=30,
                  outside_value=dif["CLIP"]["point"]>=.03 and lp("CLIP"),
                  outside_err=evidence["material_ext_err_delta"] is not None and evidence["material_ext_err_delta"]<0,
                  compared_to_W0=dif["W0"]["point"]>=.10 and lp("W0") and (dif["W0"]["fold"]>0).sum()>=4,
                  compared_to_W1=aps["F"][:,0,:].mean()>43.42282168,
                  G_REV_PERM=all(lp(k) for k in ("G","REV","PERM")),
                  strict_AP=(diff_ap[0,[0,9]]>=-.10).all() and diff_ap[0,8:].sum()>=0,
                  strict_lost=(rr["W0"]["formal"]["damage_rate"][1:]<=.05).all())
        if all(gate.values()): verdict="candidate_for_new_confirmation_only"
        elif not d0["gate"]["support"] or not gate["outside_support"]: verdict="stop_insufficient_identifiable_support"
        elif not (gate["strict_AP"] and gate["strict_lost"]): verdict="stop_safety"
        elif dif["W0"]["ci95"][1]<.10 or dif["CLIP"]["ci95"][1]<.03: verdict="stop_effect_too_small_for_this_recipe"
        else: verdict="stop_no_gate_pass_uncertain"
        emit("result.json",dict(verdict=verdict,gate=gate,R27_freeze="7307957e6990f30ee3f43e2286dfc2661758f95a",
                                 scores=sdoc,F_mAP12_minus=dif,F_minus_W0_AP=paired_summary(diff_ap),
                                 direction=d0["gate"],extrapolation=evidence, risk=rr, fallback=fb))
        logged(f"D2 {verdict} gate={gate}")

if __name__=="__main__":
    main()
