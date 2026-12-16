"""Exact V-STRIP B700 development protocol, frozen before fitting."""
import collections
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_info, threadpool_limits

ROOT=Path.cwd()
RUN=ROOT/"runs/research"
OUT=Path(__file__).resolve().parent
OLD=RUN/"r28-k-local-response-20261216"
R29=RUN/"r29-opportunity-20261216a"
PARENT=RUN/"r24-a-20261215"/"parents.npz"
B=RUN/"c3r-20261214a"/"B.json"
SPEC="b3ddd801788f38001404415075f8b9859369b11b"
CLOCK=time.process_time()
START=time.monotonic()
SHA={
    B:"3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a",
    PARENT:"fb3666d928812f9f0ad4d05b6855e2f3d830dd3fe5847c1c884e032af231302a",
    OLD/"local_table.npz":"a389c9bc8246b816f44646461fc390e23b154f23bad49b73f0b6405f62ba1e65",
    OLD/"matches.npz":"9e5b39ff2bd3b1840f92f4ebc85efd3b063d8ef823149cbf235f57975a2a8861",
    OLD/"r28.py":"8d9e67a74c581e70e83e89c7ce1f23b0147f33f8d35eebe8dba33b85b08ec5d3",
    OLD/"lib/r27.py":"4668e0998fee6e9c04b05fc0d5329718488edac563f3f027f396d048eeac1098",
    R29/"opportunity.npz":"312abc71c16f8aac220876d6c512a9f98136eabe3aee9acbf2a2695477d739d9",
    R29/"bounds.npz":"c0bd4d9b3c188b0257839d31d662a7083a3e61b31b16577dce33e2041c3ee3e9",
    RUN/"r22-kiro-20261215"/"r22.py":"504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db",
    RUN/"r21-a0-20261215"/"a0.py":"8b9b2a90983ab7a083628b04ce91ebb1fb19ed4c9831a1efb8b88693b3574f10",
    RUN/"r20-lgf-20261215a"/"src"/"clusters.py":"8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f",
    ROOT/"e05_competition_eval.py":"22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2",
}
M=("G","RGB","V","PERM")
TIDX=np.array([0,5,8,9])
SPEC_HGB=dict(loss="squared_error",max_iter=40,learning_rate=.08,max_leaf_nodes=15,
              min_samples_leaf=100,l2_regularization=1,random_state=31,early_stopping=False)

def check(x,*msg):
    if not x:
        raise AssertionError(msg)

def cpu():
    return time.process_time()-CLOCK

def note(*args):
    print(*args,"CPU",round(cpu(),3),"wall",round(time.monotonic()-START,3),flush=True)

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def safe_disk():
    check(sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())<=.5*2**30,"disk")

def admit():
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="","GPU hidden")
    check(len(os.sched_getaffinity(0))==1,"not on a single physical CPU")
    check(all(r["num_threads"]==1 for r in threadpool_info()),"native libraries not single thread")
    for p,h in SHA.items():
        check(sha(p)==h,"input/source hash",p)
    sys.path[:0]=[str(OLD),str(ROOT)]
    import r28 as K
    K.P.HERE=OUT
    for nm in ["r28","r27","r22","a0","clusters","e05_competition_eval"]:
        p=Path(sys.modules[nm].__file__).resolve()
        check(p in SHA,"imported file identity",nm,p)
    return K

def domain(K):
    P=K.P
    # Reuse legacy read-only constructors; no label-generation or detector exports.
    d,streams=P.trace()
    b,scale,init,_,f,area=P.features(d,streams)
    del streams
    with np.load(OLD/"local_table.npz",allow_pickle=False) as q:
        ids=q["row"]
        coord=q["candidate"].reshape(-1,8,4)
        check(list(q["stems"])==d.stems and list(q["action"])==list(K.ACTION) and list(q["axis"])==["x","y"],
              "row/action order")
        check(np.array_equal(q["fold"],d.fo[ids]) and np.array_equal(q["W0"],b[ids]),"W0 anchors/folds")
    with np.load(PARENT,allow_pickle=False) as q:
        check(np.array_equal(q["stems"],d.stems) and np.array_equal(q["dims"],d.dim) and
              np.array_equal(q["cls"],d.cls) and np.array_equal(q["confidence"],d.s) and
              np.array_equal(q["boxes"],[r.ref.xywh for r in d.rows]),"full frozen 70k parent identity")
    ix=np.searchsorted(init,ids)
    check((np.diff(ids)>0).all() and np.array_equal(init[ix],ids) and len(b)==70000 and len(ids)==13071 and
          coord.shape==(13071,8,4) and f["G"].shape[1]==70 and np.isfinite(f["G"]).all() and
          (coord>=0).all() and (coord<=1).all() and (coord[:,:,2:]>coord[:,:,:2]).all(),"70k/13071 frame")
    before=b[ids]
    delta=(coord-before[:,None,:])/scale[ids,None,:]
    pattern=np.zeros((8,4))
    for a in range(2):
        for k in range(4):
            pattern[a*4+k,[a,a+2]]=K.STEPS[k]/80
    check(np.max(abs(delta-pattern[None]))<1e-10,"same eight motions")
    G=f["G"][ix];area=area[ix]
    del f
    gc.collect()
    return d,b,ids,coord,G,area

def manifest(d):
    ims=json.loads(B.read_text())["images"]
    check(len(ims)==700,"B images")
    rec={}
    for im in ims:
        name=Path(im["file_name"])
        check(name==Path(name.name) and name.stem not in rec,"noncanonical filenames")
        rgb,ir=(ROOT/"datasets"/"Train2000"/k/name for k in ("visible","infrared"))
        check(all(p.is_file() and os.access(p,os.R_OK) and p.resolve().parent==p.parent.resolve()
                  for p in (rgb,ir)),"inaccessible or out-of-scope pair",name)
        check(rgb.stat().st_ino!=ir.stat().st_ino or rgb.stat().st_dev!=ir.stat().st_dev,"modal aliases",name)
        rec[name.stem]=(rgb,ir,int(im["width"]),int(im["height"]))
    check(set(rec)==set(d.stems),"B coverage")
    check(np.array_equal(np.asarray([rec[s][2:] for s in d.stems]),d.dim),"coordinate dimensions")
    return rec

def bilinear(im,xx,yy):
    # Pixel centers at j+.5. Invalid coordinates are safely gathered then masked.
    xx=np.clip(xx-.5,0,im.shape[1]-1)
    yy=np.clip(yy-.5,0,im.shape[0]-1)
    x=xx.astype(np.int32);y=yy.astype(np.int32)
    xf=xx-x; yf=yy-y
    x1=np.minimum(x+1,im.shape[1]-1);y1=np.minimum(y+1,im.shape[0]-1)
    return ((im[y,x]*(1-xf)+im[y,x1]*xf)*(1-yf)+(im[y1,x]*(1-xf)+im[y1,x1]*xf)*yf)

def dimsgrid(before,after,w,h):
    normals=[];tang=[];valid=[]
    for a in range(8):
        axis=a//4;other=1-axis
        # Same original/candidate tangent stations.
        x0=before[:,other];x1=before[:,other+2]
        t=(x0[:,None]+(x1-x0)[:,None]*(np.arange(16)+.5)/16)*(h if axis==0 else w)
        n0=before[:,[axis,axis+2]]*(w if axis==0 else h)
        n1=after[:,a,[axis,axis+2]]*(w if axis==0 else h)
        n=np.stack([n0,n1],axis=2)[...,None,None]+np.array([-1.5,-.5,.5,1.5])
        u=t[:,None,None,:,None]
        x,y=(n,u) if axis==0 else (u,n)
        ok=((x>=.5)&(x<=w-.5)&(y>=.5)&(y<=h-.5)).all(axis=(2,4))
        normals.append(n);tang.append(u);valid.append(ok)
    return normals,tang,np.stack(valid,axis=1)

def support(im,n,u):
    out=[]
    for a,(p,t) in enumerate(zip(n,u)):
        xx,yy=(p,t) if a//4==0 else (t,p)
        g=bilinear(im,xx,yy)
        diff=np.abs(np.diff(g,axis=-1))
        v=diff[...,1]/(diff.sum(-1)+1/255)
        out.append(v[:,:,1]-v[:,:,0])
    return np.stack(out,axis=1)

def av(x,v):
    n=v.sum(-1)
    return np.divide((x*v).sum(-1),n,out=np.zeros_like(n,dtype=np.float64),where=n>0)

def stat(x,v,trip):
    z=np.lib.stride_tricks.sliding_window_view(x,3,axis=-1).mean(-1)
    have=trip.any(-1)
    largest=np.where(have,np.where(trip,z,-np.inf).max(-1),0.)
    smallest=np.where(have,np.where(trip,z,+np.inf).min(-1),0.)
    return np.stack([av(x,v),largest,smallest],axis=-1).reshape(len(x),8,6)

def imread(p,w,h,ir):
    data=p.read_bytes()
    hsh=hashlib.sha256(data).hexdigest()
    with Image.open(io.BytesIO(data)) as im:
        check(im.size==(w,h) and im.getexif().get(274,1)==1 and
              im.mode in (("RGB","L") if ir else ("RGB",)),"decoding or original axis",p)
        mode=im.mode
        a=np.asarray(im.convert("L") if ir else im,dtype=np.float32)
        if not ir:
            a=a.mean(-1)
    check(a.shape==(h,w),"decoded shape",p)
    return a*(1./255),hsh,mode,len(data)

def features(K,d,b,ids,coords,G,rec):
    Gbase=np.empty((len(ids),8,82),np.float64)
    Gbase[:,:,:70]=G[:,None,:]
    Gbase[:,:,70:78]=np.eye(8)[None]
    V=np.empty((len(ids),8,14),np.float64)
    imageid=d.im[ids]
    paths={}; pairbytes=0
    total=0; nonzero=0; all_three=0
    start=cpu()
    for j,s in enumerate(d.stems):
        lo,hi=np.searchsorted(imageid,[j,j+1])
        rows=slice(lo,hi)
        f0,f1,w,h=rec[s]
        x,xh,mode0,mx=imread(f0,w,h,False)
        y,yh,mode1,my=imread(f1,w,h,True)
        pairbytes+=mx+my
        paths[s]=dict(rgb_sha=xh,IR_sha=yh,width=w,height=h,modes=[mode0,mode1],leaf=f0.name)
        if hi>lo:
            n,u,v=dimsgrid(b[ids[rows]],coords[rows],w,h)
            r,k=support(x,n,u),support(y,n,u)
            trip=np.lib.stride_tricks.sliding_window_view(v,3,axis=-1).all(-1)
            Gbase[rows,:,78:]=np.concatenate([v.mean(-1),trip.any(-1)],axis=-1)
            V[rows]=np.concatenate([stat(r,v,trip),stat(k,v,trip),av(r*k,v)],axis=-1)
            total+=v.size;nonzero+=v.sum()
            all_three+=trip.any(-1).sum()
        del x,y
        if j==31:
            paid=cpu()-start; project=paid*700/32
            estimate=(project+510)*1.2+start+30
            rec0=dict(images=32,cpu_s=paid,project_image_cpu_s=project,expected_all_cpu_s=estimate,
                      assumption_non_image_s=510,cap_cpu_s=1200,
                      paired_shapes=True,total_valid_sites=int(nonzero),total_possible_sites=total,
                      admitted=bool(estimate<1200 and nonzero>0))
            K.emit("pilot.json",rec0)
            note("input-only pilot",rec0)
            check(rec0["admitted"],"frozen pilot budget/coverage stop")
        if (j+1)%140==0:
            note("inputs",j+1,"decoded paired bytes",pairbytes)
    check(len(paths)==700 and total==13071*8*2*16 and nonzero>0 and
          np.isfinite(V).all() and np.isfinite(Gbase).all(),"visual coverage")
    K.emit("image_identity.json",dict(paths=paths,read_compressed_bytes=pairbytes,sites=total,
                paired_valid_sites=nonzero,contiguous3_available=all_three,axis="original xy",
                feature_shape=V.shape))
    return Gbase,V

def label_identity(K,ids,d):
    with np.load(OLD/"local_table.npz",allow_pickle=False) as q:
        z=q["delta_tp_across_t"].reshape(-1,8)
        pass0=q["baseline_tp"]
    with np.load(R29/"opportunity.npz",allow_pickle=False) as q:
        check(np.array_equal(q["row"],ids) and np.array_equal(q["fold"],d.fo[ids]) and
              np.array_equal(z,q["z"]) and np.array_equal(pass0,q["hit"]),"R29 z/row identity")
    with np.load(R29/"bounds.npz",allow_pickle=False) as q:
        check(np.array_equal(q["row"],ids) and np.array_equal(z,q["action_changes"].sum(-1)),
              "R29 per-threshold label identity")
    check(z.shape==(13071,8) and abs(z).max()<=10,"labels")
    K.emit("identity.json",dict(protocol=SPEC,source=sha(Path(__file__)),inherited=SHA,
           evaluated_domain="B700",rows=70000,legal=len(ids),labels=z.size,
           libraries=threadpool_info(),stem_count=len(d.stems),scene_count=len(d.scene)))
    return z

def fit(K,d,ids,area,G,C,z):
    pr=np.full((4,len(ids),8),np.nan,np.float64)
    # RGB block contains six columns, IR six more, and joint product two.
    keep=(0,6,14,14)
    docs=[]
    for f in range(5):
        u=np.flatnonzero(d.fo[ids]!=f);v=np.flatnonzero(d.fo[ids]==f)
        group=lambda j:set(d.groups[d.stems[im]] for im in d.im[ids[j]])
        check(not group(u)&group(v),"scene leakage")
        perm,si,ss=K.P.per_donor(d,ids,u,area,f)
        check(sorted(perm)==list(range(len(u))),"visual permute not a bijection")
        for a,k in enumerate(M):
            st=cpu()
            if a==0:
                tr=G[u];te=G[v]
            else:
                row=u[perm] if a==3 else u
                tr=np.concatenate([G[u],C[row,:,:keep[a]]],axis=2)
                te=np.concatenate([G[v],C[v,:,:keep[a]]],axis=2)
            model=HistGradientBoostingRegressor(**SPEC_HGB)
            model.fit(tr.reshape(-1,tr.shape[-1]),z[u].ravel())
            pr[a,v]=model.predict(te.reshape(-1,te.shape[-1])).reshape(-1,8)
            docs.append(dict(fold=f,arm=k,train_rows=len(u),test_rows=len(v),columns=tr.shape[-1],
                singleton=si if k=="PERM" else 0,same_scene=ss if k=="PERM" else 0,elapsed_cpu_s=cpu()-st, model=SPEC_HGB))
            note("fit",k,f,"train",len(u)*8,"test",len(v)*8,"cpu_arm",round(cpu()-st,3))
    check(len(docs)==20 and np.isfinite(pr).all(),"20 finite OOF fits")
    K.emit("fit.json",docs)
    return pr

def decide(ids,im,y,force=None):
    a=np.argmax(y,axis=1)
    s=y[np.arange(len(y)),a]
    sel=[]
    for k in np.unique(im):
        j=np.flatnonzero(im==k)
        u=j[np.argmax(s[j])]
        if (s[u]>0) if force is None else (k in force):
            sel.append(u)
    row=np.array(sel,dtype=int)
    check(len(set(im[row]))==len(row),"one move/image")
    return row,a[row],s[row]

def risk(d,mp,b0):
    a=b0>=0;b=mp>=0
    x=~a&b;y=a&~b;z=a&b&(b0!=mp)
    def flag(ch):
        f=np.zeros((70000,10),bool)
        for j in range(10):
            sel=ch[:,j]>=0
            f[ch[sel,j],j]=True
        return f
    f0,f1=flag(b0),flag(mp)
    row_flip=np.any(f0!=f1,axis=1)
    scene=lambda st:d.groups[st]
    scenes=set(scene(d.stems[j]) for j in d.im[row_flip])
    gt_scene=np.array([scene(s) for s in d.stems for g in d.gt[s]])
    with np.errstate(invalid="ignore",divide="ignore"):
        p=y.sum(0)/a.sum(0)
        q=x.sum(0)/(~a).sum(0)
    return dict(rescued=x.sum(0),lost=y.sum(0),net=x.sum(0)-y.sum(0),GT_takeover=z.sum(0),
                original_hit=a.sum(0),rescue_rate=q,damage_rate=p,TP_bit_changed_scenes=len(scenes),
                GT_status_changed_scenes=len(set(gt_scene[(x|y).any(1)])),
                GT_status_or_takeover_scenes=len(set(gt_scene[(x|y|z).any(1)])))

def evaluate(K,d,b,ids,coords,pr):
    P=K.P
    gt,gclass,idx=K.gt_index(d)
    check(len(gt)==5296,"GT count")
    out={}; result={}; act={}; arrays={}; maps={}; envs={}
    def score(k,ix=None,av=None,sv=None):
        v=b.copy()
        r=ids[ix] if ix is not None else np.empty(0,dtype=int)
        if ix is not None:
            v[r]=coords[ix,av]
        tab,mp,e,a=P.score(d,v,gt,idx)
        arrays[k]=tab;maps[k]=mp;envs[k]=e
        act[k+"_row"]=r
        act[k+"_mode"]=np.asarray(av if av is not None else [])
        audit=dict(rows=len(r),images=len(set(d.im[r])),
                   scenes=len(set(d.groups[d.stems[i]] for i in d.im[r])),
                   prior_matched=int(d.m[r].sum()),proposal_positive=int(np.sum(sv>0)) if sv is not None else 0)
        if sv is not None:
            audit["choice_histogram"]=np.bincount(av,minlength=8)
        result[k]=dict(metrics=a,action=audit)
        note("formal",k,a["mAP12"]["point"],len(r))
        return set(d.im[r])
    score("W0")
    with np.load(OLD/"matches.npz",allow_pickle=False) as h:
        check(np.array_equal(maps["W0"],h["W0"]) and abs(result["W0"]["metrics"]["mAP12"]["point"]-43.301305651336754)<1e-8,
              "historical W0 formal parity")
    im=d.im[ids]
    vscope=score("V",*decide(ids,im,pr[2]))
    for a,k in enumerate(M):
        if k=="V":continue
        score(k,*decide(ids,im,pr[a]))
        check(score(k+"_EQ",*decide(ids,im,pr[a],force=vscope))==vscope,
              "equal number and identical images")
    masks=~np.isin(K.R.CLASSES,("ball","tricycle"))
    def summary(x):return dict(mAP12=P.paired_summary(x.mean((0,2))),mAP10=P.paired_summary(x[masks].mean((0,2))),
                               AP=P.paired_summary(x.mean(0)))
    for k in arrays:
        result[k]["vs_W0"]=summary(arrays[k]-arrays["W0"])
        result[k]["risk_vs_W0"]=risk(d,maps[k],maps["W0"])
        # AP effect and damage to the original good detections on moved seats, separately.
        h=maps["W0"];b0=np.isin(h,act[k+"_row"])&(h>=0)
        hazard=(b0&(maps[k]<0)).sum(0); base=b0.sum(0)
        result[k]["risk_original_edited_only"]=dict(damaged=hazard,original_good=base,
                   damage_rate=np.divide(hazard,base,where=base>0,out=np.full(10,np.nan)))
    compare={k:dict(effect=summary(arrays["V"]-arrays[k]),risk=risk(d,maps["V"],maps[k]))
             for k in ("W0","G","G_EQ","RGB","RGB_EQ","PERM","PERM_EQ")}
    m=compare["W0"]["effect"]
    p=m["AP"]["point"]
    h=compare["W0"]["risk"]["damage_rate"]
    gates=dict(point_mAP12=m["mAP12"]["point"]>=.10,ci_mAP12=m["mAP12"]["ci95"][0]>0,
               folds=int((m["mAP12"]["fold"]>0).sum())>=4,mAP10=m["mAP10"]["point"]>0,
               AP50_safe=p[0]>=-.10,AP95_safe=p[9]>=-.10,AP90_AP95_nonnegative=p[8]+p[9]>=0,
               damage90_safe=h[8]<=.05,damage95_safe=h[9]<=.05,
               geometry_scene_support=compare["G"]["risk"]["TP_bit_changed_scenes"]>=30)
    for k in ("G","G_EQ","PERM","PERM_EQ","RGB"):
        gates["lower_vs_"+k]=compare[k]["effect"]["mAP12"]["ci95"][0]>0
    gated=all(gates.values())
    out.update(protocol=SPEC,arms=result,comparisons=compare,gates=gates,
               passed=gated,verdict="independent_confirmation_only" if gated else "stop",
               domain="B700_only",gpu=0,phase_status="all formal arms completed",cpu_before_archive=cpu())
    np.savez_compressed(OUT/"AP.npz",**arrays)
    np.savez_compressed(OUT/"matches.npz",**maps)
    np.savez_compressed(OUT/"envelopes.npz",**envs)
    np.savez_compressed(OUT/"actions.npz",**act)
    safe_disk()
    K.emit("result.json",out)
    note("completion",out["verdict"])

def main():
    K=admit()
    d,b,ids,coords,G,area=domain(K)
    rec=manifest(d)
    base,C=features(K,d,b,ids,coords,G,rec)
    z=label_identity(K,ids,d)
    pr=fit(K,d,ids,area,base,C,z)
    np.savez_compressed(OUT/"OOF.npz",arms=M,stems=d.stems,rows=ids,fold=d.fo[ids],prediction=pr)
    np.savez_compressed(OUT/"feature.npz",rows=ids,public=base,local_visual=C)
    safe_disk()
    evaluate(K,d,b,ids,coords,pr)

if __name__=="__main__":
    with threadpool_limits(1):
        main()
