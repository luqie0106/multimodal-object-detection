"""PBJ-X0 three frozen scene-out counterfactual learners and exact E05."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import solve
from prep import ROOT,JOB,check,sha,read,write,load,dump,rois_module,NFEAT,STRIDE
from contract import overlap

ARMS=('GEOM','ROI','PBJ')
LAM=1e-2
K=16


def geo(a,b,wh):
    t=np.c_[wh,wh]
    pa,pb=a*t,b*t
    def f(z):
        wh=np.maximum(z[:,2:]-z[:,:2],1e-6)
        return np.c_[z,np.log1p(wh),np.log1p(wh.prod(1))]
    return f(pa),f(pb)


def features(data,vis):
    # No learned feature compression, no external examples, no heldout
    # normalization. Fixed pre-result Rademacher projection to equalize cost.
    p=np.random.default_rng(2026121701).choice([-1.,1.],(NFEAT,K)).astype(np.float32)/np.sqrt(NFEAT)
    n=len(data['pairs'])
    arr=np.empty((n,21,K+1),np.float32)
    for i in range(0,n,1024):
        j=slice(i,min(i+1024,n))
        r=np.asarray(vis[j],dtype=np.float32)
        check(np.isfinite(r).all(),'invalid sealed compact vectors')
        arr[j,:,0]=r[...,0]
        arr[j,:,1:]=r[...,1:] @ p
    a=np.asarray([v['a'] for v in data['pairs']])
    b=np.asarray([v['b'] for v in data['pairs']])
    d=np.asarray([data['dims'][data['stems'][v['image']]] for v in data['pairs']])
    size=np.c_[d,d]
    gA,gB=geo(a,b,d)
    cls=np.eye(12,dtype=np.float32)[[r['cls'] for r in data['pairs']]]
    inter=np.maximum(0.,np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2])).prod(1)
    ar=(a[:,2:]-a[:,:2]).prod(1);br=(b[:,2:]-b[:,:2]).prod(1)
    common=np.c_[cls,np.log1p(d),inter/(ar+br-inter),np.log1p(np.abs((a-b)*size)),
                 np.log1p([r['wbf_members'] for r in data['pairs']])]
    c,x,y=arr[:,0],arr[:,1],arr[:,2]
    def mass(v):return np.expm1(v[:,0:1])
    def roi(v):
        m=mass(c)+mass(v)
        return np.c_[np.log1p(m),(c[:,1:]*mass(c)+v[:,1:]*mass(v))/np.maximum(m,1e-8)]
    # Features are exclusively geometry and frozen visual evidence. Geometry
    # controls get the same abs-delta, class, counts, scales and directions.
    return (common, gA, gB,
            roi(x),roi(y),
            c, np.c_[x,arr[:,3:11].reshape(n,-1)], np.c_[y,arr[:,11:].reshape(n,-1)])


def ordered(common, a,b):
    d=a-b
    # Ordered signed differences and even context interactions give a true
    # common+exclusive+edge comparator, not just subtracting independent ROI heads.
    support=1./np.sqrt(1.+np.mean(d*d,axis=1,keepdims=True))
    return np.c_[common,a,b,d,d*support,np.abs(d),a*b]


def ridge_shape(train,test,y):
    # The exact same fixed scale and penalty per-example, for every fold/arm.
    # Neither normalization nor ridge fit receives the held-out scene rows.
    x=np.asarray(train,np.float64)
    q=np.asarray(test,np.float64)
    yy=np.asarray(y,np.float64)
    mu=x.mean(0)
    sd=x.std(0)
    sd=np.where(sd>=1e-6,sd,1.)
    x=(x-mu)/sd
    q=(q-mu)/sd
    ym=yy.mean(0)
    xx=x.T@x
    xx.flat[::xx.shape[0]+1]+=x.shape[0]*LAM
    coef=solve(xx,x.T@(yy-ym),assume_a='pos',check_finite=True)
    out=q@coef+ym
    check(np.isfinite(out).all(),'bad OOF prediction')
    return out


def oof(d, vis):
    c,ga,gb,ra,rb,vc,va,vb=features(d,vis)
    groups=np.asarray([d['folds'][d['stems'][v['image']]] for v in d['pairs']])
    yi=np.asarray(d['labels'],np.uint8)
    solo=np.asarray(d['single'],np.uint8)
    y=np.stack((yi[:,0],yi[:,1]),axis=1)
    result={}
    for arm in ARMS:
        if arm=='ROI':
            # Single-box quality baseline on the same available dense signal;
            # each member's separate same-seat E05 match indicator for each cut.
            a,b=np.c_[ga,ra,c[:,:12]],np.c_[gb,rb,c[:,:12]]
            t=solo
        else:
            if arm=='GEOM':
                a,b=ordered(c,ga,gb),ordered(c,gb,ga)
            else:
                def both(role,other,rg,og):
                    ro=ordered(c,rg,og)
                    edge=(role-other)
                    # Common-region channel projections modulate each of the
                    # 9 ordered foreground-supported region differences.
                    ce=np.tile(vc[:,1:],(1,9))
                    edge0=edge.reshape(len(role),9,17)[:,:,1:].reshape(len(role),-1)
                    return np.c_[ro,vc,role,other,edge,edge0*ce]
                a=both(va,vb,ga,gb)
                b=both(vb,va,gb,ga)
            t=y
        p=np.full((len(ga),2,10),np.nan,np.float64)
        for i in range(5):
            train=groups!=i; test=groups==i
            check(train.sum()+test.sum()==len(a) and test.any(),'registered five-fold OOF identity')
            x=np.r_[a[train],b[train]]
            yy=np.r_[t[train,0],t[train,1]]
            z=ridge_shape(x,np.r_[a[test],b[test]],yy)
            aa,bb = np.split(z,2)
            aa=aa.clip(0.,1.);bb=bb.clip(0.,1.)
            if arm=='ROI':
                aa,bb=aa*(1-bb),bb*(1-aa)
            p[test]=np.stack([aa,bb],axis=1)
            print(f'{arm} scene fold {i} heldout pairs {test.sum()}',flush=True)
        check(np.isfinite(p).all(), 'OOF coverage')
        # By construction swapping input order swaps both directional
        # predictions exactly; f(c,A,B)-f(c,B,A) is antisymmetric.
        result[arm]=p
    return result


def choose(p, data, include=None):
    q=p.mean(2)
    net=q[:,0]-q[:,1]
    z={}
    for s,ind in data['by_image'].items():
        if not ind or include is not None and s not in include: continue
        # Selection is invariant to external evaluation index/order, except
        # exact ties which preserve earliest original seat.
        i=min(ind,key=lambda j:(-net[j],-q[j,0],data['pairs'][j]['row']))
        if include is None and not (net[i]>0 and q[i,0]>q[i,1]):continue
        z[s]=i
    return z


def score_system(pred, data, Prepared, official, draws, foldmasks):
    stems,truth=data['stems'],data['truth']
    e=official(truth,pred)
    p=Prepared(pred,truth,stems)
    allcut=100*np.asarray(list(e['by_iou'].values()))
    observed = 100*p.evaluate(np.ones(len(stems),np.int64))
    err=float(abs(allcut-observed).max())
    check(err<1e-8,'interval scorer not equivalent to official E05')
    stats=dict(mAP50_95=100*e['mAP50-95'],
               AP={k:100*v for k,v in e['by_iou'].items()},
               per_class=multiply(e['per_class']), verified_max_error=err,
               folds_pp=[float(100*p.evaluate(d).mean()) for d in foldmasks])
    boot=np.asarray([100*p.evaluate(d) for d in draws])
    return stats,boot


def multiply(x):
    if isinstance(x,dict):return {k:multiply(v) for k,v in x.items()}
    return float(x)*100


def risk(base,new,d,actions,iou,thresholds):
    # Per image one class may change. Report exact set-level target gain/loss
    # and net same-object duplicate/background FP, not max-IoU recall claims.
    from prep import masks_core, maskset
    t=len(thresholds)
    dup=np.zeros(t,np.int64); bg=dup.copy();gain=dup.copy();loss=dup.copy()
    shift=[];other=np.zeros(t,np.int64)
    per_cls={str(k):{metric:np.zeros(t,np.int64) for metric in ['gain','loss','dup_fp_delta','background_fp_delta']} for k in range(12)}
    for s,i in actions.items():
        pair=d['pairs'][i]; cls=base[s][pair['row']].category
        check(cls==new[s][pair['row']].category,'frozen risk class')
        gt=[g for g in d['truth'][s] if g.category==cls]
        ref=[b for b in base[s] if b.category==cls]
        now=[b for b in new[s] if b.category==cls]
        z=[]
        for rows in (ref,now):
            im=np.asarray([[iou(b.xyxy,g.xyxy) for g in gt] for b in rows]).reshape(len(rows),len(gt))
            q=masks_core(im,np.argsort(-im,axis=1,kind='stable'),thresholds)
            eligible=im.max(1)[:,None]>=thresholds if gt else np.zeros((len(rows),t),bool)
            q0=(q<0).T
            z.append((maskset(q,len(gt)),np.sum(eligible&q0,axis=0),np.sum(~eligible&q0,axis=0),q))
        (old,d0,b0,r0),(cur,d1,b1,r1)=z
        gained=np.sum(cur&~old,axis=1);lost=np.sum(old&~cur,axis=1)
        check(np.array_equal(d['labels'][i],np.asarray([gained,lost])), 'risk ledger drift vs exact training labels')
        gain+=gained;loss+=lost;dup+=d1-d0;bg+=b1-b0
        other+=np.sum((r0!=r1)&(r0>=0)&(r1>=0),axis=1)
        for k,v in [('gain',gained),('loss',lost),('dup_fp_delta',d1-d0),('background_fp_delta',b1-b0)]:
            per_cls[str(cls)][k]+=v
        w,h=d['dims'][s]
        shift.append(np.abs((np.asarray(pair['a'])-pair['b'])*[w,h,w,h]).tolist())
    return dict(actions=len(actions),gain=gain.tolist(),loss=loss.tolist(),dup_fp_delta=dup.tolist(),
                background_fp_delta=bg.tolist(),positive_row_gt_switch=other.tolist(),
                max_edge_px_q50_q90_q99=np.percentile(np.max(shift,axis=1),[50,90,99]).tolist() if shift else [0]*3,
                by_class={k:{s:a.tolist() for s,a in v.items()} for k,v in per_cls.items()})


def main():
    c,nms,Box,ts,official,iou,top=rois_module()
    from dfine_bootstrap import Prepared
    vis_meta=read(JOB/'vision.json')
    check(vis_meta['sha256']==sha(JOB/'vision.npy') and vis_meta['geometry_sha']==sha(JOB/'extract-geometry.json'),
          'changed feature bank since sealed extraction')
    d=load('prep.pkl.gz')
    n=len(d['pairs'])
    vis=np.load(JOB/'vision.npy',mmap_mode='r',allow_pickle=False)
    check(vis.shape==(n,21,385) and vis.dtype==np.float16 and n==vis_meta['pairs'],
          'exact feature/candidate join')
    o=oof(d,vis)
    np.savez_compressed(JOB/'oof.npz',**{k:v.astype('float32') for k,v in o.items()})
    del vis
    moves={k:choose(o[k],d) for k in ARMS}
    same=set(moves['PBJ'])
    moves.update({k+'-EQ':choose(o[k],d,include=same) for k in ('GEOM','ROI')})
    check(all(set(moves[k])==same for k in ('GEOM-EQ','ROI-EQ')), 'invalid equal-action common-image comparison')
    moves['W0']={}
    pred={}; risks={}
    for k, ch in moves.items():
        b={s:list(p) for s,p in d['ref'].items()}
        for s,i in ch.items():
            p=d['pairs'][i];j=p['row'];alt=p['alt']
            check(alt.category==b[s][j].category and alt.confidence==b[s][j].confidence,'immutable category/score/seat')
            b[s][j]=alt
        check(all(v==top(v) for v in b.values()),'E05 sorting changed')
        pred[k]=b
        risks[k]=risk(d['ref'],b,d,ch,iou,np.asarray(ts))
    dump('predictions.pkl.gz',pred)
    write(JOB/'decision.json',dict(actions=moves,risk=risks))
    _,_,draws,masks=c.partition(d['stems'],d['truth'],'B')
    states={}; boots={}
    for k,b in pred.items():
        states[k],boots[k]=score_system(b,d,Prepared,official,draws,list(masks.values()))
        print('E05',k,states[k]['mAP50_95'],flush=True)
    comparisons={}
    for k,s in [('PBJ',v) for v in ('W0','GEOM','ROI','GEOM-EQ','ROI-EQ')]+[('ROI','W0'),('GEOM','W0')]:
        w=boots[k]-boots[s]
        x=w.mean(1)
        comparisons[k+'-'+s]=dict(delta_pp=states[k]['mAP50_95']-states[s]['mAP50_95'],
                ci95_pp=np.percentile(x,[2.5,97.5]).tolist(),
                threshold_ci95_pp=np.percentile(w,[2.5,97.5],axis=0).T.tolist(),
                folds_pp=(np.asarray(states[k]['folds_pp'])-states[s]['folds_pp']).tolist())
    np.savez_compressed(JOB/'paired.npz',**boots)
    main=comparisons['PBJ-W0']
    positives=all(comparisons['PBJ-'+v]['delta_pp']>0 for v in ('W0','GEOM','ROI'))
    verdict='CONFIRMED_POSITIVE_OBSERVATION' if positives and main['ci95_pp'][0]>0 else (
            'POSITIVE_NOT_POSITIVELY_CONFIRMED' if main['delta_pp']>0 else 'STOP')
    write(JOB/'report.json',dict(scope='B700 proxy only / not an independent or mature confirmation',
        venue='official competition E05', main='PBJ',tuning='none',verdict=verdict,
        fixed_readouts=states,comparisons=comparisons,risk=risks))


def synthetic():
    a=np.repeat(np.asarray([[.1,.2,.3,.5]]),20,axis=0)
    b=np.repeat(np.asarray([[.1,.21,.302,.51]]),20,axis=0)
    st=[str(i//2) for i in range(20)]
    rng=np.random.default_rng(387)
    xx=rng.normal(0,.05,(20,21,385)).astype(np.float16)
    xx[:,:,0]=2.
    d=dict(pairs=[dict(image=i,row=i%2,cls=i%12,a=aa,b=bb,wbf_members=3) for i,(aa,bb) in enumerate(zip(a,b))],
           stems=st,folds={s:int(s)%5 for s in st},by_image={s:[i for i,v in enumerate(st) if v==s] for s in st},
           dims={s:(100,200) for s in st},labels=rng.integers(0,2,(20,2,10)),single=rng.integers(0,2,(20,2,10)))
    ff=features(d,xx)
    check(ff[1].shape[0]==20 and ff[-1].shape==(20,153),'projected shared visual and scale alignment')
    p=oof(d,xx)
    aq=choose(p['PBJ'],d)
    check(set(choose(p['ROI'],d,set(aq)))==set(aq),'equal-action held scene fixture')
    check(all(q.shape==(20,2,10) for q in p.values()),'canonical OOF shape')
    print('PASS: all five scene folds, common visual input banks, equal actions and three head shapes')


if __name__=='__main__':
    synthetic() if sys.argv[1:]==['synthetic'] else main()
