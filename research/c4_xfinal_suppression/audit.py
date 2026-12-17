"""Subset-only diagnostic: recover actual first remover in pre-frozen greedy NMS90."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

ROOT = Path.cwd()
R = ROOT/'runs/research'
OLD = R/'native-precision-stream-20261217a'
H = R/'hierarchy-mature-20261217a'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={4}
CORE='e23d8e168d122901e8a9b69287ac21703bb459c1204d682e8a2d44585c3f9eef'
METRICS='a9f7afcfd1c1c5b43c08286a56f7b8fad21b4e198a60b3f181962b6842aa53e8'
AUDIT_IDX=(8,9)
AUDIT_T=(.90,.95)
POOLS=('P2E2','P13E2')
TARGETS=('C4','XFinal')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def frozen(path):
    assert sha(OLD/path)==seals[path],path
    return np.load(OLD/path,allow_pickle=False)

def nms_first(O, scored):
    from r9_cpu.util import iou_matrix
    kept=[]; first={}
    xy=np.asarray([b.xyxy for b in scored],dtype=float).reshape(-1,4)
    for cat in {b.category for b in scored}:
        ix=sorted([i for i,b in enumerate(scored) if b.category==cat],key=lambda i:-scored[i].confidence)
        m=iou_matrix(xy[ix],xy[ix])
        alive=np.ones(len(ix),bool)
        for i,v in enumerate(ix):
            if not alive[i]:continue
            kept.append(v)
            for j in np.flatnonzero(alive[i+1:] & (m[i,i+1:]>.9))+i+1:
                first[ix[j]]=(v,float(m[i,j]))
                alive[j]=False
    assert [scored[i] for i in kept]==O.nms(scored,.9)
    return kept,first

if __name__=='__main__':
    start=time.monotonic()
    assert sha(H/'core.py')==CORE and sha(OLD/'metrics.json')==METRICS
    meta=json.loads((OLD/'complete.json').read_text())
    assert meta['metrics']==METRICS and meta['state']=='COMPLETE'
    seals=meta['outputs']
    metrics=json.loads((OLD/'metrics.json').read_text())
    obj=frozen('gt_identity.npz')
    key=list(obj['key']); dims=obj['xyxy']; cats=obj['category']
    by_stem=defaultdict(list)
    for g,(s,j) in enumerate(key):
        assert int(j)==len(by_stem[s]);by_stem[s].append(g)
    slot={k:metrics['meta']['slots'].index(k) for k in TARGETS}
    raw=frozen('raw.npz'); native=raw['winners']
    case={}; stages={}; prior={}
    for name in POOLS:
        w=frozen(name+'-Flat.npz')
        t=frozen(name+'-trace.npz')
        allw,exp,nms_iou=(t[k] for k in ('all_wbf','expanded','nms'))
        win=w['winners'];cov=w['covered']
        prior[name]=(allw,exp,nms_iou,win,cov)
        for k in TARGETS:
            absent=(native[slot[k]]>=0)&(win<0)
            for ti,v in zip(AUDIT_IDX,AUDIT_T,strict=True):
                zz=metrics['pools'][name]['native_losses'][k]
                s1=absent[:,ti]&(allw<v)&(exp<v)
                s2=absent[:,ti]&(allw>=v)&(exp<v)
                s3=absent[:,ti]&(exp>=v)&(nms_iou<v)
                s4=absent[:,ti]&(nms_iou>=v)&~cov[:,ti]
                s5=absent[:,ti]&cov[:,ti]
                masks=dict(geometry_unreachable=s1,admission_pre200=s2,nms=s3,top100=s4,matching=s5)
                tag=(name,k,ti)
                vals=stages['/'.join(map(str,tag))]={code:int(z.sum()) for code,z in masks.items()}
                assert all(vals[code]==zz['loss_'+code][ti] for code in masks)
                kidx=slot[k];u=t['owner_iou'][kidx,:,ti];m=t['member_count'][kidx,:,ti]
                vals['geometry_n']=dict(owner_missing=int((s1&(u<0)).sum()),
                    owner_sub_threshold=int((s1&(u>=0)&(u<v)).sum()),
                    owner_sub_threshold_multimember=int((s1&(u>=0)&(u<v)&(m>1)).sum()))
                case[tag]=set(np.flatnonzero(s3|s4|s5))
    print('STAGES',json.dumps(stages),flush=True)
    sys.path.insert(0,str(H))
    import core as O
    from r9_cpu.util import iou_matrix
    assert O.labels==metrics['meta']['slots']
    results={}; ev=[]; ctrl=[]; totals=Counter()
    for name in POOLS:
        O.switch(name)
        allw,exp,nms_iou,win,cov=prior[name]
        missed=set.union(*(x for (n,k,ti),x in case.items() if n==name))
        selected=[s for s in O.stems if any(a in missed for a in by_stem[s])]
        results[name]=len(selected)
        for s in selected:
            ids=by_stem[s]
            gg=dims[ids];cc=cats[ids]
            def im(rows):
                if not rows:return np.empty((0,len(ids)))
                return iou_matrix(np.array([b.xyxy for b in rows]),gg)*(np.array([b.category for b in rows])[:,None]==cc)
            pp=[v[s] for _,v,_ in O.streams]
            wf,clusters=O.trace(pp,.75)
            pool,kinds=O.make_pool(wf,O.c4[s],O.best[s],sum(O.ww),O.cfg['best_weight'])
            credit=np.clip(O.heads[O.fold[s]].predict(O.pool_features(pool,pp[O.ix['R6']],pp[O.ix['R7']],kinds,'TransferExpanded')),.001,1.)
            scored=[replace(b,confidence=float(np.sqrt(b.confidence*u))) for b,u in zip(pool,credit)]
            keep,sup=nms_first(O,scored)
            final=O.submit([scored[i] for i in keep],0)
            assert final==O.refs[name][s],s
            id_for_box={id(b):i for i,b in enumerate(scored)}
            kept_seats={id_for_box[id(b)]:i for i,b in enumerate(final)}
            u=im(pool)
            c=im(wf)
            assert np.allclose(u.max(0,initial=0),exp[ids],rtol=0,atol=1e-12)
            assert np.allclose(c.max(0,initial=0),allw[ids],rtol=0,atol=1e-12)
            assert np.allclose(u[keep].max(0,initial=0),nms_iou[ids],rtol=0,atol=1e-12)
            final_truth={}
            for a,g in enumerate(ids):
                for ti in AUDIT_IDX:
                    if win[g,ti]>=0:
                        b=final[win[g,ti]]
                        final_truth[id_for_box[id(b)],ti]=int(g)
            fish={id(b):i for i,b in enumerate(wf)}
            qt=lambda b:(b.category,b.xywh)
            from_c4={qt(b) for b in O.c4[s] if O.valid_box(b) and b.confidence>O.CUTOFF}
            from_best={qt(b) for b in O.best[s] if O.valid_box(b) and b.confidence>O.CUTOFF}
            affiliations=[]
            obs_hit={k:{qt(b) for b in pp[slot[k]]} for k in TARGETS}
            r6,r7=(pp[O.ix[k]] for k in ('R6','R7'))
            def validate_feature(m):
                assert len(m)==len(pool)
                return m
            feat=validate_feature(O.pool_features(pool,r6,r7,kinds,'TransferExpanded'))
            for q,b in enumerate(pool):
                ci=fish.get(id(b))
                members=sorted(set(O.labels[int(v[3])] for v in clusters[ci])) if ci is not None else []
                affiliations.append(dict(kind=('WBF','C4','Best')[kinds[q]],members=members,
                  source_exact=[k for k in TARGETS if qt(b) in obs_hit[k]],
                  c4_bypass_exact=qt(b) in from_c4,best_bypass_exact=qt(b) in from_best))
            def side(i,j,ti):
                a=pool[i]
                return dict(i=i,cls=a.category,xywh=list(a.xywh),p=a.confidence,credit=float(credit[i]),
                    s0=scored[i].confidence,gt_iou=float(u[i,j]),seat=kept_seats.get(i),
                    formal_gt=final_truth.get((i,ti)),early_iou=float(feat[i,4]),
                    witness95_total=[float(feat[i,17]),float(feat[i,29])],witness95_fresh=[float(feat[i,18]),float(feat[i,30])],
                    **affiliations[i])
            for j,g in enumerate(ids):
                for ti,t in zip(AUDIT_IDX,AUDIT_T,strict=True):
                    for k in TARGETS:
                        if g not in case[name,k,ti]:continue
                        if nms_iou[g]>=t:
                            # Seat-cap or matching remain distinct, not suppression.
                            ev.append(dict(pool=name,key=k,ti=ti,stem=s,gt=int(g),cls=int(cc[j]),
                                           stage='top100' if not cov[g,ti] else 'matching',
                                           survivors=[side(i,j,ti) for i in keep if u[i,j]>=t]))
                            continue
                        hit=np.flatnonzero(u[:,j]>=t)
                        assert len(hit)>0 and all(int(i) in sup for i in hit)
                        pairs=[]
                        for i in hit:
                            v,z=sup[int(i)]
                            assert pool[v].category==pool[i].category==cc[j] and u[v,j]<t
                            pairs.append(dict(victim=side(int(i),j,ti),suppressor=side(v,j,ti),mutual=z,
                                sup_other_eligible_any=any(u[v,a]>=t for a in range(len(ids)) if a!=j)))
                        ev.append(dict(pool=name,key=k,ti=ti,stem=s,gt=int(g),cls=int(cc[j]),stage='nms',pairs=pairs))
            for i,(v,z) in sup.items():
                if kinds[i]!=1 and kinds[v]!=1 and 'C4' not in affiliations[i]['source_exact']+affiliations[v]['source_exact']:continue
                if z<=.9:raise AssertionError(z)
                for ti,t in zip(AUDIT_IDX,AUDIT_T,strict=True):
                    aa=set(np.flatnonzero(u[i]>=t));bb=set(np.flatnonzero(u[v]>=t))
                    typ=('both_overlap' if aa&bb else 'two_different_gt') if aa and bb else ('victim_only' if aa else ('suppressor_only' if bb else 'neither'))
                    key=(name,ti,'C4_victim' if affiliations[i]['c4_bypass_exact'] else 'other_victim')
                    totals[key+(typ,)]+=1
                    if credit[i]>credit[v]:
                        totals[key+(typ,'credit_flips',)]+=1
                    if kinds[i]==1 and kinds[v]==0 and 'C4' in affiliations[v]['members']:
                        totals[key+(typ,'same_c4_evidence',)]+=1
                        if credit[i]>credit[v]:
                            totals[key+(typ,'same_c4_and_credit_flips',)]+=1
                    if typ in ('victim_only','suppressor_only'):
                        jj=min(aa or bb)
                        ctrl.append(dict(pool=name,ti=ti,stem=s,mutual=z,typ=typ,
                            victim=side(i,jj,ti),suppressor=side(v,jj,ti)))
            if len(ev)%30==0:print('REPLAY',name,s,len(ev),flush=True)
            if time.process_time()>165:raise TimeoutError('subset I/O or replay exceeds working CPU allowance')
    for name in POOLS:
        for k in TARGETS:
            for ti in AUDIT_IDX:
                got=Counter(v['stage'] for v in ev if (v['pool'],v['key'],v['ti'])==(name,k,ti))
                expected=stages['/'.join(map(str,(name,k,ti)))]
                assert all(got[s]==expected[s] for s in ('nms','top100','matching')),(name,k,ti)
    out=dict(scope='Only C4/XFinal AP90/95 late-loss image union in each sealed mature pool. Conditional, not all pairs.',
        metrics_sha=METRICS,cpu_s=time.process_time(),wall_s=time.monotonic()-start,
        stages=stages,images=results,events=ev,control_rows=ctrl,control_counts={'/'.join(map(str,k)):v for k,v in totals.items()})
    with (Path(__file__).parent/'audit.json').open('x') as f:
        json.dump(out,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    print('AUDIT COMPLETE',results,len(ev),len(ctrl),flush=True)
