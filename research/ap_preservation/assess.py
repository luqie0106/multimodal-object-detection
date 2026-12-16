"""A4–A5. Labels are opened only in this separate process after all outputs seal."""
from collections import Counter
from dataclasses import replace
import pickle
from pathlib import Path
import numpy as np
import os
import sys
from decode import ROOT, RUN, OUT, SPEC, R20, C, Box, TS, write, note, cpu_total
from e05_competition_eval import CLASSES, score_competition, top_predictions
import w3_coverage_ablation as ledger
ledger.Counter = Counter   # same library import contract as S-PAIR
sys.path.insert(0,str(RUN/'r22-kiro-20261215'))
import r22 as R

MAIN=('W2src','W3src','M2','M3','Static3','One3')
ORDERING=('M2_empty','M3_empty','One3_empty')
STREAMS=('F','R','D')
OOF=('R22-R','split-h')
MODS=('M2','M3','One3')
KEEP=[i for i,k in enumerate(CLASSES) if k not in ('ball','tricycle')]
META=['mAP12']+[f'AP{i}' for i in range(50,100,5)]+['mAP10']
P=RUN/'r25-a-b1-20261215/B1_oof.npz'
GT=RUN/'c3r-20261214a/B.json'

def verified_domain():
    seal=C.read(OUT/'seal.json')
    assert seal['images']==700 and seal['sha']==C.sha(OUT/'sealed.pkl') and seal['code']==os.environ['FROZEN_SHA']
    assert C.sha(GT)=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
    assert C.sha(P)=='46d8f1f67705a364913e754efadc761948c7f705b4730233f61705e39068ad64'
    assert C.sha(Path(R.__file__))=='504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db'
    split=RUN/'c3r-20261214a/split.json'
    assert C.sha(split)=='d17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3'
    assert C.sha(C.SCENES)==C.read(split)['source']
    stems,gt,_=C.annotation('B')
    folds,groups,boot,masks=C.partition(stems,gt,'B')
    scenes=sorted(set(groups.values())); by_scene=np.asarray([groups[s] for s in stems])
    weights=np.vstack([np.ones(len(stems),int),boot,*masks.values(),*[by_scene!=g for g in scenes]])
    assert len(stems)==700 and weights.shape==(896,700)
    count=np.array([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
    assert count.sum()==5296
    with np.load(P,allow_pickle=False) as hist:
        assert stems==hist['stems'].tolist() and np.array_equal(hist['fold'],np.repeat([folds[s] for s in stems],100))
        oof={k:hist['scores'][:,j].reshape(700,100) for j,k in enumerate(hist['arms']) if k in OOF+('W0',)}
    write('evaluate_inputs.json',dict(domain='B',rows=int(count.sum()),classes=CLASSES,draws=600,
        seed=20261207,images=700,reuse={str(p):C.sha(p) for p in (GT,P,C.SCENES,split,Path(R.__file__),Path(ledger.__file__))}))
    return stems,gt,scenes,weights,count,oof

def as_box(x,v):
    return C.box_at(Box(int(x[0]),(),float(v)),x[1:5])

def overlap(x,y):
    # x=[class,4xyxy], y=[class,4xyxy]. Maximum IoU is not a TP.
    if len(x)==0 or len(y)==0:
        return np.zeros((len(x),len(y)))
    a=x[:,None,1:5]; b=y[None,:,1:5]
    wh=np.maximum(0,np.minimum(a[:,:,2:],b[:,:,2:])-np.maximum(a[:,:,:2],b[:,:,:2]))
    it=wh[:,:,0]*wh[:,:,1]
    union=np.prod(a[:,:,2:]-a[:,:,:2],axis=-1)+np.prod(b[:,:,2:]-b[:,:,:2],axis=-1)-it
    return (it/union)*(x[:,0:1]==y[None,:,0])

def sparse_coverage(q):
    i,j=np.where(q>=.5)
    return np.c_[i,j,np.searchsorted(TS,q[i,j],side='right')].astype(np.int16)

def make_frame(z,n,truth,info,pred,identity):
    Y,X=z['Y'],z['X']; raw=z['obs_left']; cluster=z['obs_cluster']
    W=[Box(int(b[0]),tuple(b[1:5]),b[5]) for b in z['W']]
    label='W%dsrc'%n
    pred[label]=W[:100]
    # Integer identity token = source index * 1000 + true native row.
    # Cluster identities are sorted origin tuples, not confidence ranks.
    assert (Y[:,7]<1000).all()
    tok=(Y[:,6]*1000+Y[:,7]).astype(np.int16)
    by_cluster=[[] for _ in W]
    by_x=[[] for _ in X]
    for i,(a,b) in enumerate(zip(raw,cluster)):
        by_cluster[b].append(int(tok[i]));by_x[a].append(int(tok[i]))
    identity[label]=[tuple(sorted(v)) for v in by_cluster[:100]]
    assert len(pred[label])==len(identity[label])
    if n==3:
        for m,s in enumerate(STREAMS):
            a=np.flatnonzero(Y[:,6]==m)
            y=a[np.argsort(-Y[a,5],kind='stable')[:100]]
            pred[s]=[as_box(Y[i],Y[i,5]) for i in y]
            identity[s]=[(int(tok[i]),) for i in y]
    def add(arm,sel,v):
        pred[arm]=[as_box(X[i],p) for i,p in zip(sel,v)]
        identity[arm]=[tuple(sorted(by_x[i])) for i in sel]
    for arm in (('M3','One3') if n==3 else ('M2',)):
        data=z[arm]
        add(arm,data['selected'],data['gain'])
        order=data['empty_order']
        add(arm+'_empty',order,z['first'][order])
    if n==3:
        order=z['Static3'][:100]
        add('Static3',order,z['first'][order])
    target=np.asarray([[g.category,*g.xyxy] for g in truth]).reshape(-1,5)
    # Match the official xyxy -> xywh -> xyxy conversion of original proposals.
    xy=np.array([[int(x[0]),*as_box(x,1.).xyxy] for x in X]).reshape(-1,5)
    wx=np.array([[b.category,*b.xyxy] for b in W]).reshape(-1,5)
    q=overlap(xy,target); wq=overlap(wx,target)
    def best(q):
        return q.max(axis=0,initial=0.)
    cov=lambda r:best(r)[:,None]>=TS
    event=dict(x_gt=sparse_coverage(q),cluster_gt=sparse_coverage(wq))
    if n==3:
        maximum=np.column_stack([best(q[raw[Y[:,6]==m]]) for m in range(3)])
        info['max_iou'].append(maximum)
        info['static_nms90'].append(cov(q[z['Static3']]))
        info['static_seats'].append(cov(q[z['Static3'][:100]]))
        info['static_before'].append(cov(q))
    # For a native covering observation, did its own cluster still cover?
    own=np.zeros((len(truth),10),bool)
    for j,k in zip(raw,cluster):
        mask=np.minimum(q[j],wq[k])
        if mask.max(initial=0.)>=.5:
            own|=mask[:,None]>=TS
    info[label+'_stage'].append(np.stack([cov(q),cov(wq),cov(wq[:100]),own]))
    for arm in (('M3','One3') if n==3 else ('M2',)):
        data=z[arm];chosen=data['selected']
        used=np.zeros(len(X),bool);used[chosen]=True
        unchosen=~used
        # Conditions are disjoint per raw proposal. GT-level classifications
        # prioritize unaffordable positive proposals over consumed support.
        why=np.stack([cov(q[chosen]),
                      cov(q[unchosen & (z['first']<=0)]),
                      cov(q[unchosen & (z['first']>0) & (data['last']<=0) & ~data['blocked']]),
                      cov(q[unchosen & (data['last']>0) & ~data['blocked']]),
                      cov(q[data['blocked']])])
        info[arm+'_stage'].append(why)
        # Track last positive-support candidate by closure prefix, then
        # terminal value and deterministic proposal order; keep all links.
        remaining=np.flatnonzero(unchosen)
        remaining=remaining[np.lexsort((remaining,-data['last'][remaining],-data['closure_rank'][remaining]))]
        end=np.full((len(truth),10),-1,np.int16)
        for j in remaining:
            if q[j].max(initial=0.)>=.5:
                valid=q[j,:,None]>=TS
                end[(end<0)&valid]=j
        event[arm+'_terminal_witness']=end
    return event

def summary(arr,scenes):
    v=np.asarray(arr)
    return dict(point=v[0],ci95=np.quantile(v[1:601],[.025,.975],axis=0).T,
       folds=v[601:606],positive=(v[601:606]>0).sum(axis=0),
       loo_extrema={name:[(str(scenes[i]),v[606+i,j]) for i in (np.argmin(v[606:,j]),np.argmax(v[606:,j]))]
                    for j,name in enumerate(META)})

def assess_arm(pred,gt,stems,weights,count,keys,ident,arm):
    # R20 ledger recomputes one-to-one assignments and checks every E05 cell.
    led=ledger.eval_exact(gt,pred)
    winners=np.full((len(keys),10),-1,np.int16)
    covers=np.zeros_like(winners,bool)
    rows=[]; image=[]; conf=[]; cls=[]
    for i,s in enumerate(stems):
        for j,b in enumerate(pred[s]):
            rows.append((s,j));image.append(i);conf.append(b.confidence);cls.append(b.category)
    image=np.asarray(image);cls=np.asarray(cls);conf=np.asarray(conf)
    position={row:i for i,row in enumerate(rows)}
    flags=np.zeros((10,len(rows)),bool)
    for t,thr in enumerate(TS):
        for g in led['coverage'][thr]:
            covers[keys[g],t]=True
        for g,j in led['winner'][thr].items():
            winners[keys[g],t]=j
            flags[t,position[g[0],j]]=True
    ap=np.empty((12,len(weights),10)); baseline=np.zeros((12,10,101))
    matches=np.zeros((12,10),int); false=np.zeros_like(matches)
    for c,name in enumerate(CLASSES):
        ix=np.flatnonzero(cls==c);ix=ix[np.argsort(-conf[ix],kind='stable')]
        f=flags[:,ix]
        matches[c]=f.sum(1);false[c]=len(ix)-matches[c]
        ap[c]=R.paired(weights,weights@count[:,c],image[ix],np.nonzero(f)[1],np.r_[0,matches[c].cumsum()])
        for t in range(10):
            v=np.flatnonzero(f[t]); prec=np.arange(1,len(v)+1)/(v+1)
            envelope=np.r_[np.maximum.accumulate(prec[::-1])[::-1],0.]
            baseline[c,t]=100*envelope[np.minimum(len(v),np.arange(101)*count[:,c].sum()//100)]
    official=np.array([list(led['metrics']['per_class'][c]['by_iou'].values()) for c in CLASSES])*100
    assert max(np.max(abs(ap[:,0]-official)),np.max(abs(baseline.mean(2)-official)))<1e-8
    metrics=np.c_[ap.mean((0,2)),ap.mean(0),ap[KEEP].mean((0,2))]
    note(arm,'mAP12',metrics[0,0],'rows',len(rows))
    return dict(ap=metrics,per_class=ap[:,0],winners=winners,covered=covers,env=baseline,
                tp=matches,fp=false,lengths=np.array([len(pred[s]) for s in stems],np.int16))

def run():
    stems,gt,scenes,weights,count,oof=verified_domain()
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))==1
    keys={(s,k):i for i,(s,k) in enumerate((s,k) for s in stems for k in range(len(gt[s])))}
    info={k:[] for k in ('max_iou','static_nms90','static_seats','static_before','W2src_stage','W3src_stage','M3_stage','M2_stage','One3_stage')}
    arms=MAIN+STREAMS+ORDERING+OOF
    pred={a:{} for a in arms}
    ident={a:{} for a in MAIN+STREAMS}
    with (OUT/'sealed.pkl').open('rb') as f,(OUT/'gt_edges.pkl').open('xb') as out:
        for i,s in enumerate(stems):
            name,frame=pickle.load(f);assert name==s
            proposals={};ids={};event={}
            for n in (3,2):
                event[n]=make_frame(frame[n],n,gt[s],info,proposals,ids)
            pickle.dump((s,event),out,protocol=5)
            assert out.tell()<int(.055*2**30)
            for a,rows in proposals.items():
                pred[a][s]=rows
                if a in ident:ident[a][s]=ids[a]
            ref=proposals['W3src']
            assert np.array_equal(oof['W0'][i],[b.confidence for b in ref])
            for a in OOF:
                pred[a][s]=top_predictions([replace(b,confidence=float(v)) for b,v in zip(ref,oof[a][i])])
        assert f.read(1)==b''
    for k,items in info.items():
        info[k]=np.concatenate(items,axis=1 if k.endswith('_stage') else 0)
    note('identity / flow precomputation complete')
    results={}
    for a in arms:
        results[a]=assess_arm(pred[a],gt,stems,weights,count,keys,ident,a)
    def ap(a): return results[a]['ap']
    def hit(a): return results[a]['winners']>=0
    def cov(a): return results[a]['covered']
    assert np.max(abs(ap('W3src')[1:601,:11]-np.load(R20/'results/D1_W0.npz')['draws']))<1e-8
    for a,v in dict(W3src=43.301305651336754,W2src=41.2784108223347,
                    **{'R22-R':43.957635,'split-h':44.312092}).items():
        assert abs(ap(a)[0,0]-v)<1e-6
    equal={}
    for n in (3,2):
        w='W%dsrc'%n;m='M%d'%n
        L={s:min(len(pred[w][s]),len(pred[m][s])) for s in stems}
        def cut(a):
            if all(len(pred[a][s])==L[s] for s in stems):return ap(a)
            u=assess_arm({s:pred[a][s][:L[s]] for s in stems},gt,stems,weights,count,keys,ident,a+'_equal')
            return u['ap']
        equal[w]=cut(w);equal[m]=cut(m)
    contrasts=dict(D=ap('M3')-ap('W3src'),G=ap('M3')-ap('M2'),
                   W_F=ap('W3src')-ap('W2src'),D_equal=equal['M3']-equal['W3src'],
                   M2_equal=equal['M2']-equal['W2src'])
    contrasts['J']=contrasts['G']-contrasts['W_F']
    for other in ('Static3','One3','R22-R','split-h'):
        contrasts['M3-'+other]=ap('M3')-ap(other)
    for a in MODS:
        contrasts[a+'-empty']=ap(a)-ap(a+'_empty')
    D=contrasts['D'];G=contrasts['G']
    gates=dict(D_point=D[0,0]>=.1,lower=np.quantile(D[1:601,0],.025)>0,
        folds=(D[601:606,0]>0).sum()>=4,mAP10=D[0,-1]>0,AP50=D[0,1]>=-.1,
        strict_sum=D[0,9:11].sum()>=0,equal=contrasts['D_equal'][0,0]>0,
        G=G[0,0]>0,over_static=contrasts['M3-Static3'][0,0]>0)
    report=dict(spec=SPEC,source=os.environ['FROZEN_SHA'],metrics=META,classes=CLASSES,thresholds=TS,
        inputs=['F','R','D'],stems=len(stems),scenes=len(scenes),gt=count.sum(0),draws=600,
        arms={a:dict(all=summary(r['ap'],scenes),class_by_t=r['per_class'],tp=r['tp'],fp=r['fp'],
                     rows=r['lengths'].sum(),empty_seats=int(70000-r['lengths'].sum())) for a,r in results.items()},
        contrasts={k:summary(v,scenes) for k,v in contrasts.items()},
        equal={k:v[0] for k,v in equal.items()},gates=gates,
        verdict='candidate_for_independent_audit_only' if all(gates.values()) else 'STOP')
    ledger_summary=classify(results,info,keys,ident,pred)
    jpass=np.quantile(contrasts['J'][1:601,0],.025)>0
    f_unique=(info['max_iou'][:,0,None]>=TS)&(info['max_iou'][:,1:].max(1)[:,None]<TS)
    net=(f_unique&hit('M3')).sum()-(f_unique&hit('W3src')).sum()
    report['interpretation']=dict(J_lower_positive=jpass,F_exclusive_net_over_W3src=net,
        improved_F_exclusive_supported=(jpass and net>0),M3_above_One3=contrasts['M3-One3'][0,0]>0,
        stronger_than_supervised_refs=all(contrasts['M3-'+a][0,0]>0 for a in OOF))
    need=sum(q.nbytes for r in results.values() for q in r.values())+sum(q.nbytes for q in info.values())
    assert sum(p.stat().st_size for p in OUT.iterdir())+need+40*2**20<int(.595*2**30)
    np.savez_compressed(OUT/'ledger.npz',stems=stems,scene_names=scenes,
        gt_key=np.array([(stems.index(s),k) for s,k in keys],np.int16),weights=weights,
        **info,**{a+'_'+k:v for a,r in results.items() for k,v in r.items()},
        **{'equal_'+k:v for k,v in equal.items()})
    write('ledger.json',ledger_summary)
    write('result.json',report)
    write('assets.json',{p.name:[p.stat().st_size,C.sha(p)] for p in sorted(OUT.iterdir())
                       if p.suffix in ('.pkl','.npz','.json','.py','.sh')})
    note('completed',report['verdict'],gates,'cpu_all',cpu_total())

def classify(r,info,keys,ident,pred):
    def hit(a):return r[a]['winners']>=0
    def cover(a):return r[a]['covered']
    def totals(x):return x.sum(axis=0)
    def fraction(mask,eligible):
        d=totals(eligible);num=totals(mask&eligible)
        return dict(n=num,denominator=d,rate=[k/n if n else None for k,n in zip(num,d)])
    def step(before,after):
        return dict(before=totals(before),after=totals(after),lost=totals(before&~after),
                    gained=totals(after&~before))
    pairs=[('M3','W3src'),('M2','W2src'),('M3','M2'),('W3src','W2src'),
           ('M3','Static3'),('M3','One3')]
    body=dict(thresholds=TS,classes=CLASSES,comparison={},old_flow={},new_flow={},unique={},static={})
    for new,old in pairs:
        a,b=hit(new),hit(old)
        common=a&b
        row_delta=np.zeros_like(common);xy_delta=np.zeros_like(common)
        for (s,_),i in keys.items():
            for k in np.flatnonzero(common[i]):
                j=r[new]['winners'][i,k];l=r[old]['winners'][i,k]
                row_delta[i,k]=ident[new][s][j]!=ident[old][s][l]
                xy_delta[i,k]=pred[new][s][j].xywh!=pred[old][s][l].xywh
        diff=r[new]['env']-r[old]['env']
        body['comparison'][new+'-'+old]=dict(old=totals(b),new=totals(a),net=totals(a)-totals(b),
            rescue=fraction(a,~b),damage=fraction(~a,b),common=totals(common),
            changed_origin=fraction(row_delta,common),changed_coord=fraction(xy_delta,common),
            precision_positive=np.maximum(diff,0.).mean(2),precision_negative=np.minimum(diff,0.).mean(2))
    for n in (3,2):
        w='W%dsrc'%n;m='M%d'%n
        initial,avg,top,own=info[w+'_stage']
        assert np.array_equal(top,cover(w))
        who=hit(w)
        assert np.all(~who|top)
        final=np.stack([initial&~avg&~top&~who,avg&~top&~who,top&~who])
        assert np.array_equal((final&initial).sum(0).astype(int), (initial&~who).astype(int))
        body['old_flow'][w]=dict(averaging=step(initial,avg),top100=step(avg,top),matching=step(top,who),
            covered_by_other_cluster_only=totals(initial&~own&avg),
            lost_own_then_other_final_hit=totals(initial&~own&who),
            WBF_created_hits_not_native_covered=totals(~initial&who),
            last_loss_native_only={k:totals(v&initial) for k,v in zip(('mean','top100','greedy'),final)})
    for m in MODS:
        w='W2src' if m=='M2' else 'W3src'
        initial=info[w+'_stage'][0]
        top,low,used,priced,blocked=info[m+'_stage']
        assert np.array_equal(top,cover(m))
        assert np.array_equal(top|low|used|priced|blocked,initial)
        missed=initial&~top
        assignments=dict(positive_no_seat=missed&priced,cluster_excluded=missed&~priced&blocked,
                         consumed=missed&~priced&~blocked&used,below_gate=missed&~priced&~blocked&~used&low)
        assert np.array_equal(sum(intmask.astype(int) for intmask in assignments.values()),missed.astype(int))
        body['new_flow'][m]=dict(selection=step(initial,top),matching=step(top,hit(m)),
                 missed_GT_last_state={k:totals(v) for k,v in assignments.items()},
                 WBF_only_created_coverage_lost=totals(cover(w)&~initial),
                 WBF_only_created_hits_lost=totals(hit(w)&~initial),
                 fixed_set_dynamic_vs_empty=step(hit(m+'_empty'),hit(m)))
    all0,supp,seats=(info[s] for s in ('static_before','static_nms90','static_seats'))
    assert np.array_equal(seats,cover('Static3'))
    body['static']=dict(nms90=step(all0,supp),top100=step(supp,seats),
        formal=step(seats,hit('Static3')),M3_covered_after_static_suppression_loss=totals(all0&~supp&cover('M3')),
        M3_hit_after_static_suppression_loss=totals(all0&~supp&hit('M3')))
    iou=info['max_iou']
    for slot,sid in enumerate(STREAMS):
        xy=iou[:,slot,None]>=TS
        others=np.delete(iou,slot,axis=1).max(1)[:,None]>=TS
        unique=xy&~others
        groups={'candidate_only_source':unique, 'also_native_TP':unique&hit(sid)}
        if sid=='F':
            groups.update(other_edge_but_W2_missed=xy&others&~hit('W2src'),
                          W2_already_hit=xy&hit('W2src'),no_native_edge=~xy&~others)
        out=body['unique'][sid]={}
        for label,mask in groups.items():
            out[label]={}
            for a in MAIN:
                own=np.zeros_like(mask);same=np.zeros_like(mask)
                for (s,_),i in keys.items():
                    for t in np.flatnonzero(mask[i]&hit(a)[i]):
                        j=r[a]['winners'][i,t];src=ident[a][s][j]
                        # Truly native: this output is the actual source row,
                        # not just a mixed WBF cluster containing that origin.
                        native=[u for u in src if u//1000==slot]
                        own[i,t]=bool(native) and (not a.startswith('W') or len(src)==1)
                        if own[i,t] and hit(sid)[i,t]:
                            k=r[sid]['winners'][i,t]
                            same[i,t]=ident[sid][s][k][0] in native
                out[label][a]=dict(any_hit=fraction(hit(a),mask),
                    native_origin_hit=fraction(own,mask),
                    exact_same_solo_winning_row=fraction(same,mask&hit(sid)))
    return body

if __name__=='__main__':
    run()
