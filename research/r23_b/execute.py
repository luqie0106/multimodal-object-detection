"""R23-B bounded B700 execution, importing the verified R22/R21/R20 path."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = Path.cwd()
R22 = ROOT / 'runs/research/r22-kiro-20261215'
sys.path.insert(0, str(R22))
import r22 as R
from r9_cpu.util import arr, iou_matrix
from e05_competition_eval import score_competition, top_predictions, valid_box
A, C, T = R.A, R.C, R.T
ALPHA = .05/3
W0 = R22/'admission.json'
BASE = ROOT/'runs/research/r20-lgf-20261215a'
COLUMNS = ['mAP50-95'] + [f'AP{k}' for k in range(50,100,5)]

def summary(z, d):
    a = R.describe(z, d.scene)
    a['ci98_333'] = np.quantile(z[1:601],[ALPHA/2,1-ALPHA/2],axis=0).T
    return a

def gate(z):
    q = np.quantile(z[1:601,0],[ALPHA/2,1-ALPHA/2])
    return dict(gain=bool(z[0,0]>=.10),interval=bool(q[0]>0),AP50=bool(z[0,1]>=-.10))

def apmatrix(x,d,p,matched=None):
    out,h = R.measure(d,p)
    official=score_competition(d.gt,p)
    result=dict(ap=out[0],per_class_ap_pct=100*A.read_ap(official),per_class_tp=h,
                stats_vs_W0=summary(out-d.ref_ap,d))
    if matched is not None:
        change=np.zeros((12,10,3),int) # lost, gained, still TP but different GT
        for g in matched:
            if p[g.stem] is d.ref[g.stem]:
                continue
            base=g.base
            seq=np.array([i for i,_ in g.rows])
            b=p[g.stem]
            order=sorted(range(len(seq)), key=lambda j:-b[seq[j]].confidence)
            table = [g.table[k] if b[seq[k]].xywh == g.rows[k][1].xywh
                     else A.ovs(b[seq[k]].xyxy,g.truth) for k in order]
            v=np.empty_like(base)
            v[:,order]=np.stack([A.assign(table,t,len(g.truth)) for t in T])
            diff=base!=v
            change[g.cat,:,0]+=((base>=0)&(v<0)).sum(1)
            change[g.cat,:,1]+=((base<0)&(v>=0)).sum(1)
            change[g.cat,:,2]+=((base>=0)&(v>=0)&diff).sum(1)
        assert np.array_equal(change[:,:,1]-change[:,:,0],h-d.hit)
        result['tp_change_cols']=['lost','gained','same_row_new_GT']
        result['tp_changes']=change
    return out,result

def sorted_bank(d, f):
    return {stem: f(i,stem,v) for i,(stem,v) in enumerate(d.ref.items())}

def report_common(d):
    return dict(metrics=COLUMNS, classes=R.CLASSES, GT_by_class=d.nc, input_identity=d.info, scene_n=len(d.scene),
                design='00a54f057ed017d3b818ebad3c88e94c4b423adc', inference_alpha=ALPHA)

def witness(d, streams):
    zx=[]; xr=[]; total=np.zeros((3,2),int)
    for stem,bs in d.ref.items():
        c,xy,_=arr(bs)
        same=c[:,None]==c[None,:]
        m=iou_matrix(xy,xy)*same
        np.fill_diagonal(m,0.)
        z=np.zeros((len(bs),3,4)); raw=z.copy()
        for f,stream in enumerate(streams):
            ns=sorted(stream[stem],key=lambda b:-b.confidence)
            if not ns:continue
            k,y,p=arr(ns)
            u=iou_matrix(xy,y)*(c[:,None]==k[None,:])
            j=u.argmax(1)
            q=u[np.arange(len(bs)),j]
            ok=q>=.5
            ind=j[ok]; q=q[ok]
            shares=(np.bincount(ind,minlength=len(ns))[ind]>=2)
            rank=1/np.log2(ind+2.)
            z[ok,f]=np.column_stack([q,rank,q*rank,shares])
            raw[ok,f]=np.column_stack([q,p[ind],q*p[ind],shares])
            total[f]+=[len(ind),shares.sum()]
        extra=np.column_stack([(z[:,:,0]>0).sum(1),np.log(xy[:,2:]-xy[:,:2]),m.max(1)])
        def combine(a):
            return np.column_stack([a.sum(1), np.ptp(a,axis=1), np.sort(a,axis=1)[:,1,:], extra])
        zx.append(combine(z));xr.append(combine(raw))
    return np.vstack(zx),np.vstack(xr),total

def high_flips(d,y,after):
    # Counts per threshold across classes, using original fixed membership of high ranks.
    corrected=np.zeros(10,dtype=np.int64); damaged=corrected.copy()
    for ids in d.orders:
        n=(len(ids)+9)//10
        ids=ids[:n]
        new=np.argsort(-after[ids],kind='stable')
        newrank=np.empty(n,int);newrank[new]=np.arange(n)
        crossed=newrank[:,None]>newrank[None,:]
        for t in range(10):
            flag=y[ids,t]
            corrected[t]+=np.triu(crossed & (~flag[:,None]) & flag[None,:],1).sum()
            damaged[t]+=np.triu(crossed & flag[:,None] & (~flag[None,:]),1).sum()
    return dict(credited=corrected,damaged=damaged)

def a_stage(d,groups,streams):
    x,xraw,coverage=witness(d,streams)
    del streams
    y=np.zeros((len(d.rows),10),bool)
    for g in groups:y[100*d.index[g.stem]+np.array([i for i,_ in g.rows])]=(g.base>=0).T
    assert y.sum(0).tolist()==d.hit.sum(0).tolist() and np.isfinite(x).all() and np.isfinite(xraw).all()
    glog=np.log(d.s)
    scene=np.array([d.groups[s] for s in d.stems])[d.im]
    arms={}; aps={}; fit={'A':[],'A-raw':[]}; pairs=[]
    out={k:np.zeros(len(d.rows)) for k in fit}
    for f in range(5):
        train=d.fo!=f
        i=[];j=[];cross=0
        for ids in d.orders:
            ids=ids[train[ids]]
            for step in [1,8,64]:
                if len(ids)<=step:continue
                u,v=ids[:-step],ids[step:]
                ok=scene[u]!=scene[v];cross+=int(ok.sum());i.extend(u[ok]);j.extend(v[ok])
        i,j=np.array(i,int),np.array(j,int)
        wins=(y[i]&~y[j]).sum(1);losses=(~y[i]&y[j]).sum(1)
        informative=(wins+losses)>0
        i,j,wins,losses=[v[informative] for v in (i,j,wins,losses)]
        assert len(i)>0
        pairs.append(dict(fold=f,cross_scene=cross,nonflat=len(i),
                          informative_scenes=len(set(scene[i]) | set(scene[j])),weight=int((wins+losses).sum())))
        for k,z in [('A',x),('A-raw',xraw)]:
            mu=z[train].mean(0)
            # ptp rather than std!=0 avoids numerical phantom variation in constant columns.
            live=np.ptp(z[train],axis=0)>0
            spread=z[train][:,live].std(0)
            zz=(z[:,live]-mu[live])/spread
            dz=zz[i]-zz[j]
            norm=float((wins+losses).sum())
            off=glog[i]-glog[j]
            def objective(theta):
                h=off+dz@theta
                val=(wins@np.logaddexp(0.,-h)+losses@np.logaddexp(0.,h))/norm
                grad=dz.T@((wins+losses)*expit(h)-wins)/norm
                return val+.0005*(theta@theta),grad+.001*theta
            opt=minimize(objective,np.zeros(dz.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':100})
            assert np.isfinite(opt.x).all()
            residual=zz[~train]@opt.x
            out[k][~train]=residual
            fit[k].append(dict(fold=f,success=bool(opt.success),steps=int(opt.nit),coeff=opt.x,
                               columns=np.flatnonzero(live),grad_inf=float(abs(opt.jac).max()),
                               loss=float(opt.fun),zero_loss=float(objective(np.zeros(dz.shape[1]))[0]),
                               capped=int((abs(residual)>np.log(2)).sum())))
        R.info('A fitted fold',f,pairs[-1])
    _,arms['W0']=apmatrix('W0',d,d.ref)
    for k,res in out.items():
        s=expit(glog+np.clip(res,-np.log(2),np.log(2)))
        pred=sorted_bank(d,lambda i,stem,rows:[replace(b,confidence=float(v)) for b,v in zip(rows,s[i*100:(i+1)*100])])
        aps[k],arms[k]=apmatrix(k,d,pred,groups)
        arms[k]['high_rank_flips']=high_flips(d,y,s)
    delta=aps['A']-d.ref_ap
    con=aps['A']-aps['A-raw']
    flags=dict(**gate(delta),not_below_raw=bool(con[0,0]>=0),not_behind_old_by_010=bool(delta[0,0]>=.656330-.10),
               converged=all(v['success'] for row in fit.values() for v in row))
    np.savez_compressed(HERE/'A_oof.npz',W0=d.s,A=out['A'],A_raw=out['A-raw'],fold=d.fo)
    return dict(**report_common(d), arms=arms, A_vs_raw=summary(con,d), old_R22_point_pp=.656330,
                feature_columns=x.shape[1],witness_cols=['covered','shared'],witness=coverage,pairs=pairs,
                fit=fit,flags=flags,passed=all(flags.values()))

def b_stage(d,groups,multi):
    tab=A.Fold(d,groups)
    variants={k:d.ref.copy() for k in ('10','01','11')}
    bounds=[np.cumsum(g.base>=0,axis=1) for g in groups]
    menus=[]; checks={}; failures=Counter(); events=Counter(); positive=Counter()
    pos_class=Counter(); pos_fold=Counter(); vals=[]
    for gid,g in enumerate(groups):
        if len(g.rows)<2:continue
        j=len(g.rows)-1
        i=next((k for k,(r,_) in enumerate(g.rows[:-1])
                if (g.stem,r) in multi and np.unique(multi[g.stem,r].a[:,3]).size>=2),None)
        if i is None:continue
        ri,first=g.rows[i]; rj,last=g.rows[j]
        c=multi[g.stem,ri].a
        k=int(np.argmax(c[:,1]))
        other=np.flatnonzero(c[:,3]!=c[k,3])
        l=min(other,key=lambda u:R.iou(c[k,4:],c[u,4:]))
        a,b=C.box_at(first,c[k,4:]), C.box_at(last,c[l,4:])
        fixed={box.xyxy for z,box in g.rows if z!=ri}
        if (not valid_box(a) or not valid_box(b) or a.xyxy==b.xyxy
            or a.xyxy==first.xyxy or b.xyxy==first.xyxy or a.xyxy in fixed or b.xyxy in fixed):
            failures['duplicate_or_illegal']+=1
            continue
        states=[g.base]
        vv=[0.]
        for key,repl in [('10',[(i,ri,a)]),('01',[(j,rj,b)]),('11',[(i,ri,a),(j,rj,b)])]:
            bank=variants[key]
            if bank[g.stem] is d.ref[g.stem]:bank[g.stem]=bank[g.stem].copy()
            tbl=list(g.table)
            for k,row,new in repl:
                tbl[k]=A.ovs(new.xyxy,g.truth)
                assert bank[g.stem][row] == d.ref[g.stem][row]
                bank[g.stem][row]=new
            start=repl[0][0]
            bits=np.stack([A.assign(tbl,t,len(g.truth),start,g.base[h]) for h,t in enumerate(T)])
            states.append(bits)
            changes=[]
            for m0,m1 in zip(g.base,bits):
                p=np.flatnonzero((m0>=0)!=(m1>=0))
                changes.append((p,m1[p]>=0) if p.size else None)
            label,_=tab.label(groups,SimpleNamespace(group=gid,changes=changes))
            vv.append(A.SCALE*label.sum())
        masks=np.array(states)>=0
        bounds[gid]=np.cumsum(masks,axis=2).max(0)
        errno=1e-12
        _,d1,d2,d12=vv
        interaction=d12-d1-d2
        # Strict sign, because an exactly indifferent move follows 00/10/01/11 tie convention.
        iid=(1 if d1>errno else 0)+(2 if d2>errno else 0)
        regret=max(vv)-vv[iid]
        flag=np.any(masks[3].astype(np.int8)-masks[2]-masks[1]+masks[0]!=0)
        nonzero=abs(interaction)>errno
        if flag:events['matching_nonadditive']+=1
        if nonzero:events['AP_nonadditive']+=1
        if nonzero and not flag:events['AP_only']+=1
        if abs(d2)>errno and abs(d2+interaction)>errno and d2*(d2+interaction)<0:
            events['d2_strict_sign_flip']+=1
        if regret>errno:
            positive[d.groups[g.stem]]+=1;pos_class[R.CLASSES[g.cat]]+=1;pos_fold[d.fold[g.stem]]+=1
        cases=[('unchanged', np.array_equal(states[3], g.base)),
               ('TP_reassigned', bool(np.any((states[3]!=g.base)&masks[3]&masks[0]))),
               ('two_edits_change', bool(np.any(masks[1]!=masks[0]) and np.any(masks[2]!=masks[0])))]
        for tag,hit in cases:
            if hit and tag not in checks:
                checks[tag]=(gid,[(ri,a),(rj,b)],vv[3])
                break
        vals.append([d1,d2,d12,interaction,regret])
        menus.append(gid)
    unc={}
    for tag,(gid,repls,target) in checks.items():
        g=groups[gid]; z=tab.ref.copy();z[g.stem]=z[g.stem].copy()
        for row,box in repls:z[g.stem][row]=box
        delta=(A.read_ap(score_competition(d.gt,z))-tab.ap).sum()*A.SCALE
        unc[tag]=float(abs(delta-target))
        assert unc[tag]<1e-10,(tag,unc[tag])
    reach=A.upper_bound(d,groups,bounds,tab)
    holds=dict(upper_bound_at_least_010=reach['delta_pp']>=.10,
               at_least_30_positive_scenes=len(positive)>=30, multiple_positive_folds=len(pos_fold)>=2)
    _,ref=apmatrix('W0',d,d.ref)
    scored={'00':ref}
    for k,p in variants.items():
        _,scored[k]=apmatrix(k,d,p,groups)
    np.savez_compressed(HERE/'B_menu_values.npz',group_ids=np.array(menus),values=np.array(vals).reshape(-1,5))
    return dict(**report_common(d),arms=scored, menus=len(menus), failed=dict(failures), parity_error_pp=unc,
                relaxed_U4=reach, event_counts=dict(events), d2_strict_sign_flip_rate=(events['d2_strict_sign_flip']/len(menus) if menus else None),
                positive_regret_scenes=dict(positive),positive_regret_class=dict(pos_class),
                positive_regret_fold=dict(pos_fold), n_positive_scenes=len(positive),
                label_columns=['d1','d2','d12','I','regret'],
                label_quantiles=np.quantile(vals,[0,.01,.5,.99,1],axis=0) if len(vals) else [],
                flags=holds,passed=all(holds.values()))

def c_stage(d,groups):
    # Only 4 native std columns of the already identity-joined R22 bank.
    hist=R.read(R22/'admission.json')
    bank=np.load(R22/'features.npy',mmap_mode='r')
    assert bank.shape==(len(d.rows),25) and hist['identity']['paths']==d.info['paths']
    assert np.array_equal(bank[:,22].astype(np.float32),d.s.astype(np.float32))
    use=[];v=[];geo=[];ds=[];e=[]
    for k,r in enumerate(d.rows):
        a=r.a;f=a[:,3].astype(int); fam=np.unique(f)
        if 2 not in fam or len(fam)<2:continue
        keep=[np.flatnonzero(f==j)[np.argmax(a[f==j,1])] for j in fam]
        b=a[keep,4:]; old=np.array(r.ref.xyxy)
        w=old[2:]-old[:2]; mid=(b[:,:2]+b[:,2:])/2
        spread=np.ptp(b,axis=0)
        scale=(spread[:2]+spread[2:])/(2*w)
        # The first D match in ordered WBF is its highest s*w (stable ties).
        assert keep[-1]==int(np.flatnonzero(f==2)[0])
        p=np.array(bank[k,14:18],float)
        assert (p>=0).all() and np.isfinite(p).all()
        den=p[:2]+p[2:]
        z=np.divide(p[2:]-p[:2],den,out=np.zeros(2),where=den>0)
        use.append(k)
        ds.append(scale)
        v.append(scale*z)
        geo.append((mid[-1]-mid[:-1].mean(0))/w)
        e.append((np.array(r.gt).reshape(2,2).mean(0)-old.reshape(2,2).mean(0))/w if r.gt is not None else (np.nan,np.nan))
    ids=np.array(use)
    v,geo,ds,e=(np.array(y) for y in (v,geo,ds,e))
    ok=np.isfinite(e).all(1)
    assert np.array_equal(ok,np.array([d.rows[k].gt is not None for k in ids]))
    f=d.fo[ids];im=d.im[ids]
    coords=np.array([d.rows[k].ref.xyxy for k in ids])
    wh=coords[:,2:]-coords[:,:2]
    fits=[];oof={}; rejection={}; ev_energy=np.column_stack([(e*v).sum(1),(v*v).sum(1)])
    for name,obs in [('forward',v),('geometric',geo)]:
        step=np.zeros_like(obs)
        for j in range(5):
            train=(f!=j)&ok;test=f==j
            den=float(np.square(obs[train]).sum());num=float((e[train]*obs[train]).sum())
            beta=num/den if den>0 else 0.
            before=beta*obs[test]
            step[test]=np.clip(before,-ds[test]/4,ds[test]/4)
            fits.append(dict(arm=name,fold=j,beta=beta,ev_sum=num,v2_sum=den,
                             matched=int(train.sum()),capped=int((abs(before)>ds[test]/4).any(1).sum())))
        off=step*wh
        # Equal absolute displacement must be legal in both directions.
        outside=((coords[:,:2]-abs(off)<0) | (coords[:,2:]+abs(off)>1)).any(1)
        rejection[name]=int(outside.sum())
        step[outside]=0.
        oof[name]=step
    def means(val):
        # Each original row equally weighted; bootstrap repeats all rows of a scene together.
        z=np.bincount(im[ok],weights=val[ok],minlength=700)
        count=np.bincount(im[ok],minlength=700)
        return (d.W@z)/(d.W@count)
    base_loss=means(np.square(e).mean(1))
    f_loss=means(np.square(e-oof['forward']).mean(1))
    g_loss=means(np.square(e-oof['geometric']).mean(1))
    delta=base_loss-f_loss
    q=np.quantile(delta[1:601],[ALPHA/2,1-ALPHA/2])
    flags=dict(mse_lower_positive=bool(q[0]>0),mse_beats_geometry_point=bool(f_loss[0]<g_loss[0]))
    ev=means(ev_energy[:,0]/2); energy=means(ev_energy[:,1]/2)
    stat=lambda a:summary(a[:,None],d)
    out=dict(**report_common(d),eligible=len(ids),original_matched=int(ok.sum()), support_scenes=len({d.groups[d.rows[k].stem] for k in ids[ok]}),
             fits=fits,rejection=rejection,native_features_sha=C.sha(R22/'features.npy'),zero_direction_rows=int((v==0).all(1).sum()),
             ev=stat(ev),v2=stat(energy),mse_W0=stat(base_loss),mse_forward=stat(f_loss),mse_geometry=stat(g_loss),
             mse_reduction=stat(delta),mse_lead_over_geometry=stat(g_loss-f_loss),screen_flags=flags,
             ap_run=all(flags.values()), passed=False)
    if not out['ap_run']:
        return out
    arms={}; replay={}
    _,arms['W0']=apmatrix('W0',d,d.ref)
    w1=BASE/'results/D1_W1.npz'
    receipt=R.read(w1.with_suffix('.json'))
    assert C.sha(w1)==receipt['cache_sha']
    replay['W1']=d.predictions(np.load(w1)['coords'])
    shift={'forward':oof['forward'],'reverse':-oof['forward'],'geometric':oof['geometric']}
    for name,steps in shift.items():
        p=d.ref.copy()
        for j,k in enumerate(ids):
            r=d.rows[k]; move=steps[j]*wh[j]
            if not np.any(move):continue
            if p[r.stem] is d.ref[r.stem]:p[r.stem]=p[r.stem].copy()
            p[r.stem][r.row]=C.box_at(r.ref,coords[j]+np.tile(move,2))
        replay[name]=p
    aps={}
    for k,p in replay.items():
        aps[k],arms[k]=apmatrix(k,d,p,groups)
        if k!='W1':
            arms[k]['movement']={'nonzero': int((shift[k]!=0).any(1).sum()),
                                 'quantiles_normalized':np.quantile(np.linalg.norm(shift[k],axis=1),[0,.5,.95,1])}
    assert np.allclose(aps['W1'][0],receipt['ap'],atol=1e-8,rtol=0)
    delta=aps['forward']-d.ref_ap
    compare=aps['forward']-aps['geometric']
    checks=dict(**gate(delta),strict=bool(delta[0,-2:].sum()>0),
                beats_W1=bool(aps['forward'][0,0]>aps['W1'][0,0]),
                beats_reverse=bool(aps['forward'][0,0]>aps['reverse'][0,0]),
                geometry_lower_positive=bool(np.quantile(compare[1:601,0],ALPHA/2)>0))
    out.update(arms=arms,AP_forward_vs_geometry=summary(compare,d),AP_flags=checks,passed=all(checks.values()))
    return out

def run(stage):
    if stage=='A':
        # Retain the three already NMS-filtered source banks used by Domain, avoiding a second NMS.
        loaded=[]
        read=C.candidates
        def preserve(p,stems):
            a=read(p,stems);loaded.append(a);return a
        C.candidates=preserve
    d=R.initialize()
    if stage=='A':
        assert len(loaded)==3; C.candidates=read
    groups,multi=A.group_data(d)
    R.info('B700 ready',stage,len(groups))
    if stage=='A':out=a_stage(d,groups,loaded)
    elif stage=='B':out=b_stage(d,groups,multi)
    else:out=c_stage(d,groups)
    from os import environ
    out.update(source=environ['R23_SOURCE'],stage=stage,process_cpu_s=time.process_time(),process_wall_s=time.monotonic()-R.START)
    R.compact(HERE/f'{stage}.json',out)
    R.info('done',stage,out['passed'])

if __name__=='__main__':
    assert sys.argv[1] in 'ABC' and len(sys.argv[1])==1
    run(sys.argv[1])
