"""B-only, S0 and Q-B are independent children of R20 W0. Run from MMD root."""
import sys, os
from pathlib import Path
from dataclasses import replace
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()/'runs/research/r22-kiro-20261215'))
import r22 as R
from e05_competition_eval import score_competition,top_predictions
A,C,T=R.A,R.C,R.T

def stats(v,d):
    z=R.describe(v,d.scene)
    z['ci97.5']=np.quantile(v[1:601],[.0125,.9875],axis=0).T
    return z

def assign(rows,truth):
    table=[A.ovs(b.xyxy,truth) for b in rows]
    return np.stack([A.assign(table,t,len(truth)) for t in T])

def events(groups,pred,ids):
    # Identity: originals 0..99, child parent-row +100. Track GT and detection separately.
    counts=np.zeros((12,10,8),int)
    for g in groups:
        s,c=g.stem,g.cat
        if not g.truth:continue
        new=[(idx,b) for idx,b in zip(ids[s],pred[s]) if b.category==c]
        after=assign([b for _,b in new],g.truth)
        before=[i for i,b in g.rows]
        for k,(a,b) in enumerate(zip(g.base,after)):
            x={i:j for i,j in zip(before,a) if j>=0}
            y={i:j for (i,_),j in zip(new,b) if j>=0}
            xg,yg=set(x.values()),set(y.values())
            counts[c,k]+=[len(yg-xg),len(xg-yg),len(x.keys()-ids[s]),
                         sum(x[i]!=y[i] for i in x.keys()&y.keys()),sum(i>=100 for i in y),
                         len(x.keys()-y.keys()),len(y.keys()-x.keys()),len(yg)]
    return counts

def score(d,groups,p,ids=None):
    v,hit=R.measure(d,p)
    by=100*A.read_ap(score_competition(d.gt,p))
    record=dict(ap=v[0],by_class=by,tp=hit,delta=stats(v-d.ref_ap,d))
    if p is d.ref:
        d.base_by=by
    else:
        if ids is None:ids=dict.fromkeys(d.stems,range(100))
        e=events(groups,p,ids)
        assert np.array_equal(e[:,:,7],hit) and np.array_equal(e[:,:,0]-e[:,:,1],hit-d.hit)
        effect=(by-d.base_by).mean(1)
        record.update(events=e,total_events=e.sum(0),class_delta=effect,
                      mean_excluding_best2=np.sort(effect)[:-2].mean(),worst_class=R.CLASSES[effect.argmin()],
                      smallest_GT_classes=[R.CLASSES[i] for i in np.flatnonzero(d.nc==d.nc.min())])
    R.info('AP',v[0].round(5))
    return v,record

def legal(b):
    return ((b[...,2:]>b[...,:2]).all(-1)&(b>=0).all(-1)&(b<=1).all(-1))

def menu(parent):
    x,y,w,h=parent.xywh
    a=np.tile(np.array([x,y,w,h],float),(8,1))
    a[:2,0]+=np.array([-.04,.04])*w
    a[2:4,1]+=np.array([-.04,.04])*h
    a[4:6,2]*=np.exp([-.08,.08])
    a[6:,3]*=np.exp([-.08,.08])
    xy=np.c_[a[:,:2]-a[:,2:]/2,a[:,:2]+a[:,2:]/2]
    return {int(i):replace(parent,xywh=tuple(a[i]),confidence=.03*parent.confidence)
            for i in np.flatnonzero(legal(xy)&(xy!=parent.xyxy).any(1))}

def s0(d,groups,result):
    rng=np.random.default_rng(20261215)
    seats={}; fixed={}; uniform={}; kept={}; ids={}; bags={}; coins={}
    sizes=Counter()
    for s,rows in d.ref.items():
        proposals=[]; seen=set()
        for j,b in enumerate(rows):
            c=b.category
            if c in seen:continue
            seen.add(c)
            actions=menu(b);sizes[len(actions)]+=1
            if not actions:continue
            bags[s,c]=actions
            coins[s,c]=int(rng.choice(list(actions)))
            proposals.append((j+100,next(iter(actions.values()))))
        top=sorted([*enumerate(rows),*proposals],key=lambda z:-z[1].confidence)[:100]
        ids[s]=[i for i,b in top]
        kept[s]=[b for i,b in top if i<100]
        fixed[s]=[b for i,b in top]
        uniform[s]=[b if i<100 else bags[s,b.category][coins[s,b.category]] for i,b in top]
        for i,b in top:
            if i>=100:seats[s,b.category]=i-100
    bound=[[] for _ in range(12)]
    support=[set() for _ in range(4)]
    cc=np.zeros((12,5),int)
    labels=[];parent=[];draw=[]
    for g in groups:
        s,c=g.stem,g.cat
        rows=[b for b in kept[s] if b.category==c]
        base=assign(rows,g.truth)
        if (s,c) in seats:
            actions=bags[s,c];j=seats[s,c]
            rows2=[b for b in fixed[s] if b.category==c]
            idx=rows2.index(next(iter(actions.values())))
            vals=np.full((8,2),-1,int)
            choices=[]
            for a,b in actions.items():
                rows2[idx]=b
                hit=assign(rows2,g.truth)>=0
                choices.append(hit.cumsum(1))
                diff=hit.sum(1)-(base>=0).sum(1)
                assert ((diff>=0)&(diff<=1)).all()
                best=max((A.iou(b.xyxy,gt) for gt in g.truth),default=0.)
                vals[a]=[diff.sum(),sum(best>=t for t in T)]
            pref=np.maximum.reduce(choices)
            y,z=vals.T
            yset,zset=(v==v.max() for v in (y,z))
            different=not np.array_equal(yset,zset)
            disjoint=not np.any(yset&zset)
            tests=[np.ptp(y[y>=0])>0,different,disjoint,different and not disjoint]
            for k,v in enumerate(tests):
                if v:support[k].add((d.groups[s],d.fold[s]))
            cc[c]+=[1,*tests]
            parent.append((d.index[s],j))
            labels.append(vals);draw.append(coins[s,c])
        else:
            pref=(base>=0).cumsum(1);rows2=rows
        du=np.diff(pref,axis=1,prepend=0)
        for i,b in enumerate(rows2):bound[c].append((b.confidence,d.index[s],du[:,i]))
    upper=np.zeros((len(d.W),12,10))
    for c,rs in enumerate(bound):
        rs.sort(key=lambda row:-row[0])
        images=np.array([r[1] for r in rs])
        bits=np.stack([r[2] for r in rs],axis=1)
        assert ((bits==0)|(bits==1)).all()
        upper[:,c]=R.paired(d.W,d.W@d.W_gt[:,c],images,np.nonzero(bits)[1],np.r_[0,bits.sum(1).cumsum()])
        for k in range(10):
            assert abs(100*A.ap_prefix(bits[k].cumsum(),int(d.nc[c]))-upper[0,c,k])<1e-9
    by=upper[0]
    scores=upper.mean(1)
    v=np.c_[scores.mean(1),scores]
    for arm,p,ii in [('K',kept,{s:[x for x in ids[s] if x<100] for s in d.stems}),
                     ('first',fixed,ids),('uniform',uniform,ids)]:
        w,result['arms'][arm]=score(d,groups,p,ii)
        if arm!='K':
            assert (by+1e-9>=result['arms'][arm]['by_class']).all()
            assert (v+1e-9>=w).all()
    folds=np.array([[sum(f!=i for _,f in ss) for ss in support] for i in range(5)])
    gains=(by-d.base_by).mean(1)
    gate=dict(vs_W0=bool(v[0,0]-d.ref_ap[0,0]>=.1),vs_uniform=bool(v[0,0]-w[0,0]>=.05),
              y=bool(folds[:,0].min()>=40),yz=bool(folds[:,1].min()>=20))
    result.update(menu_sizes=sizes,proposed=len(bags),admitted=len(seats),evicted=70000-sum(map(len,kept.values())),
            labels='y,z counts /10; -1=illegal',support_columns=['y_variable','argmax_different','disjoint','ties_only'],
            scenes=list(map(len,support)),training_scenes=folds,by_class_seats_support=cc,
            upper=dict(ap=v[0],by_class=by,class_delta=gains,mean_excluding_best2=np.sort(gains)[:-2].mean(),
                       delta=stats(v-d.ref_ap,d),vs_uniform=stats(v-w,d)),
            gate=gate,S1_review=all(gate.values()))
    np.savez(HERE/'menu.npz',parent=parent,labels=labels,uniform=draw,ids=list(ids.values()))
    np.savez(HERE/'parents.npz',stems=d.stems,dims=d.dim,boxes=[r.ref.xywh for r in d.rows],
             cls=d.cls,confidence=d.s)

def run(stage):
    assert stage in ('S0','QB')
    d=R.initialize()
    assert abs(d.ref_ap[0,0]-43.301306)<1e-6 and abs(d.ref_ap[0,1]-68.65236)<1e-5
    d.W_gt=np.array([np.bincount([b.category for b in d.gt[s]],minlength=12) for s in d.stems])
    groups,_=A.group_data(d)
    _,base=score(d,groups,d.ref)
    result=dict(stage=stage,code=os.environ['R24_SOURCE'],protocol='91ef8eaf3830b761fd7edce074b4c4efd366153f',
                assets=d.info,classes=R.CLASSES,thresholds=T,gt=d.nc,arms=dict(W0=base),
                ap_layout=['mAP50-95']+['AP%d'%x for x in range(50,100,5)],
                event_layout=['GT_gained','GT_lost','old_TP_truncated','kept_TP_rematched','child_TP','old_TP_lost','new_TP','total_TP'])
    (s0 if stage=='S0' else qb)(d,groups,result)
    R.compact(HERE/(stage+'.json'),result)
    print(result['gate'])
if __name__=="__main__":run(sys.argv[1])
