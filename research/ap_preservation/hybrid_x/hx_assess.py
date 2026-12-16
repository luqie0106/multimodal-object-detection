"""E05 evaluation of two sealed Hybrid X arms, using old exact paired arrays."""
from dataclasses import replace
from collections import Counter
import pickle
from pathlib import Path
import os
import sys
import numpy as np
from hx_decode import OLD,OUT,ROOT,RUN,C,Box,TS,SPEC,SOURCE_HASHES,ARMS,frames,write,cpu_total,note
sys.path.insert(0,str(OLD))
import assess as A

OLDER=('W3src','M3')
DYNAMICS=ARMS+OLDER

def rows(q):
    return [Box(int(x[0]),tuple(x[1:5]),float(x[5])) for x in q]

def retained_metrics(pred, gt_keys, winners, stems, max_rows, weights, counts):
    # Original per-image match decisions at prefix positions remain unchanged
    # when dropping that image's suffix. Do not rerun any old scorer/arm.
    im=[];sc=[];cls=[];tr=np.zeros((10,sum(max_rows)),bool)
    start=np.r_[0,np.cumsum(max_rows)]
    for k,s in enumerate(stems):
        for b in pred[s][:max_rows[k]]:
            im.append(k);sc.append(b.confidence);cls.append(b.category)
    for g,(image,_) in enumerate(gt_keys):
        for t,j in enumerate(winners[g]):
            if 0<=j<max_rows[image]:tr[t,start[image]+j]=True
    cls,im,sc=np.asarray(cls),np.asarray(im),np.asarray(sc)
    out=[]
    for c in range(12):
        ix=np.flatnonzero(cls==c); ix=ix[np.argsort(-sc[ix],kind='stable')]
        f=tr[:,ix]
        out.append(A.R.paired(weights,weights@counts[:,c],im[ix],np.nonzero(f)[1],np.r_[0,f.sum(1).cumsum()]))
    q=np.asarray(out)
    return np.c_[q.mean((0,2)),q.mean(0),q[A.KEEP].mean((0,2))]

def report_diag(pred,gt,stems,gtkeys,res,arm,max_native,wbfall,kinds):
    # Explicit E05 FP convention: duplicate-like FP has a same-class
    # qualifying GT edge but no formal match; not all real-world duplicates.
    matches=res['winners']
    dtype=np.int16
    valid=[];row_cat=[];row_conf=[];bykind=np.zeros((3,10),int)
    counts=np.r_[0,np.cumsum(res['lengths'])]
    true=np.zeros((counts[-1],10),bool)
    for i,(im,j) in enumerate(gtkeys):
        for t,r in enumerate(matches[i]):
            if r<0:continue
            true[counts[im]+r,t]=True
            if kinds:
                bykind[int(kinds[stems[im]][r])-1,t]+=1
    for s in stems:
        det=pred[s]
        target=np.array([[g.category,*g.xyxy] for g in gt[s]]).reshape(-1,5)
        b=np.array([[h.category,*h.xyxy] for h in det]).reshape(-1,5)
        max_iou=A.overlap(b,target).max(1,initial=0.)
        valid.extend(max_iou)
        row_cat.extend(b[:,0].astype(int))
        row_conf.extend([r.confidence for r in det])
    valid=np.asarray(valid)[:,None]>=TS
    any_fp=~true;dups=any_fp&valid
    cats=np.asarray(row_cat);score=np.asarray(row_conf)
    quart=np.zeros((4,12,10,3),int)
    tp_rank=np.zeros((12,10))
    for c in range(12):
        iu=np.flatnonzero(cats==c)
        rank=iu[np.argsort(-score[iu],kind='stable')]
        for j,ix in enumerate(np.array_split(rank,4)):
            quart[j,c]=np.array([true[ix].sum(0),any_fp[ix].sum(0),dups[ix].sum(0)]).T
        for t in range(10):
            tp=np.flatnonzero(true[rank,t])
            tp_rank[c,t]=np.median((1+tp)/max(1,len(rank))) if len(tp) else -1.
    assert np.array_equal(true.sum(0),res['tp'].sum(0))
    return dict(duplicate_FP=dups.sum(0),background_or_wrong_localization_FP=(any_fp&~valid).sum(0),
                rank_quartiles=quart, rank_quartile_fields=['TP','FP_total','sameclass_edge_unmatched_FP'],
                class_TP_median_fractional_rank_or_minus1=tp_rank,hit_by_kind=bykind.tolist() if kinds else None)

def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and os.sched_getaffinity(0)=={6}
    seal=C.read(OUT/'hx_seal.json')
    assert seal['images']==700 and seal['spec']==SPEC and seal['code']==os.environ['FROZEN_SHA'] and seal['sha']==C.sha(OUT/'hx_sealed.pkl')
    assert C.sha(OLD/'ledger.npz')==SOURCE_HASHES['ledger'] and C.sha(OLD/'result.json')==SOURCE_HASHES['result']
    assert C.sha(C.SPLITS['B'])=='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
    assert C.sha(Path(A.R.__file__))=='504c311eebdf382b5457b1387f3d33f57c569bb4062c7eee6789a03e2cd996db'
    stems,gt,_=C.annotation('B')
    pred={a:{} for a in DYNAMICS+('Hybrid_empty','W-only_empty')}
    kind={a:{} for a in ARMS}
    counts=np.array([np.bincount([b.category for b in gt[s]],minlength=12) for s in stems])
    assert counts.sum()==5296 and len(stems)==700
    keys={(s,k):j for j,(s,k) in enumerate((s,k) for s in stems for k in range(len(gt[s])))}
    with np.load(OLD/'ledger.npz',allow_pickle=False) as q:
        assert stems==q['stems'].tolist()
        w=q['weights'];scenes=q['scene_names'].tolist();idx=q['gt_key'];max_by=q['max_iou']
        assert idx.tolist()==[[stems.index(s),j] for s,j in keys] and w.shape==(896,700)
        wbfall=q['W3src_stage'][1].astype(bool)
        rr={k:{n:q[k+'_'+n] for n in ('ap','winners','covered','env','tp','fp','lengths','per_class')} for k in OLDER}
    with (OUT/'hx_sealed.pkl').open('rb') as f:
        for i,(s,old) in enumerate(frames()):
            name,new=pickle.load(f);assert s==name==stems[i]
            pred['W3src'][s]=rows(old['W'][:100])
            pred['M3'][s]=[A.as_box(old['X'][j],v) for j,v in zip(old['M3']['selected'],old['M3']['gain'])]
            assert all(len(pred[k][s])==rr[k]['lengths'][i] for k in OLDER)
            for arm in ARMS:
                h=new[arm];p=pred[arm][s]=rows(h['rows'])
                kind[arm][s]=h['kind']
                pred[arm+'_empty'][s]=[replace(p[j],confidence=float(h['empty_first'][j])) for j in h['empty_order']]
        assert f.read(1)==b''
    for k in (*ARMS,'Hybrid_empty','W-only_empty'):
        rr[k]=A.assess_arm(pred[k],gt,stems,w,counts,keys,None,k)
    for baseline in OLDER:
        q=C.read(OLD/'result.json')['arms'][baseline]['all']['point']
        assert np.max(np.abs(rr[baseline]['ap'][0]-q))<1e-9
    d=lambda k:rr[k]['ap']
    # Every bootstrap/fold/leave-one sample uses its own stronger legacy comparator.
    W=d('Hybrid')-d('W3src')
    DACT=d('Hybrid')[:,0]-np.maximum(d('W3src')[:,0],d('M3')[:,0])
    # Capacity comparison always cuts each image to the same shorter actual
    # list. The legacy-arm prefix uses frozen winners, not a six-arm replay.
    eq={}
    for a in OLDER:
        cut=np.minimum(rr['Hybrid']['lengths'],rr[a]['lengths'])
        for b in ('Hybrid',a):
            eq[a,b]=d(b) if np.array_equal(cut,rr[b]['lengths']) else retained_metrics(
                pred[b],idx,rr[b]['winners'],stems,cut,w,counts)
    ew=eq['W3src','Hybrid']-eq['W3src','W3src'];em=eq['M3','Hybrid']-eq['M3','M3']
    eqD=np.minimum(ew[:,0],em[:,0])
    gates=dict(D_point_ge_10=DACT[0]>=.10, D_ci_lower_gt0=np.quantile(DACT[1:601],.025)>0,
        D_4_folds=np.count_nonzero(DACT[601:606]>0)>=4, W_mAP10=W[0,-1]>0,
        W_AP50=W[0,1]>=-.10, W_AP90_AP95=W[0,9:11].sum()>=0, W_equal_lists=ew[0,0]>0)
    hit=lambda a:rr[a]['winners']>=0
    native=max_by.max(1)[:,None]>=TS
    native_ex=native&~wbfall
    mean_ex=wbfall&~native
    legacy_lost=hit('W3src')&~hit('M3')&mean_ex
    assert legacy_lost[:,9].sum()==32
    diag={k:report_diag(pred[k],gt,stems,idx,rr[k],k,max_by,wbfall,kind.get(k)) for k in DYNAMICS}
    def changes(new,old,eligible):
        a,b=hit(new),hit(old)
        rescued=(a&~b&eligible).sum(0);damaged=(b&~a&eligible).sum(0)
        return dict(support=eligible.sum(0),old=(eligible&b).sum(0),new=(eligible&a).sum(0),rescued=rescued,
                    damaged=damaged,net=rescued-damaged)
    contra={}
    for a,b in [('Hybrid','M3'),('Hybrid','W3src'),('Hybrid','W-only'),('W-only','W3src'),
                ('Hybrid','Hybrid_empty'),('W-only','W-only_empty')]:
        v=rr[a]['env']-rr[b]['env']
        contra[a+'-'+b]=dict(metrics=A.summary(d(a)-d(b),scenes),class_by_iou=rr[a]['per_class']-rr[b]['per_class'],
            precision_envelope_pos=np.maximum(v,0).mean(2),precision_envelope_neg=np.minimum(v,0).mean(2),
            all=changes(a,b,np.ones_like(native)),native_only=changes(a,b,native_ex),WBF_only=changes(a,b,mean_ex))
    tri=np.asarray([gt[stems[im]][j].category==11 for im,j in idx])
    got=legacy_lost & hit('Hybrid')
    lift_native=contra['Hybrid-W-only']['native_only']['net']
    lift_mean=contra['Hybrid-M3']['WBF_only']['net']
    # Supportive mechanism statement, not an alternative scientific gate.
    mechanism=dict(Hybrid_gt_W_only=d('Hybrid')[0,0]>d('W-only')[0,0],
        WBF_only_net_by_t=lift_mean,native_only_net_by_t=lift_native,
        both_strict_90_95_point_net_positive=lift_native[8:].sum()>0 and lift_mean[8:].sum()>0)
    dsummary=lambda v:dict(point=v[0],ci95=np.quantile(v[1:601],[.025,.975]),fold=v[601:606],
        fold_pos=int((v[601:606]>0).sum()),loo=[[scenes[np.argmin(v[606:])],v[606:].min()],
                                           [scenes[np.argmax(v[606:])],v[606:].max()]])
    report=dict(spec=SPEC,source=os.environ['FROZEN_SHA'],domain='B700',images=700,scenes=len(scenes),
        metrics=A.META,classes=A.CLASSES,weights_identity=SOURCE_HASHES['ledger'],
        arms={k:dict(AP=A.summary(v['ap'],scenes),class_AP=v['per_class'],tp=v['tp'],fp=v['fp'],
                  rows=v['lengths'].sum(),assigned_min=v['lengths'].min()) for k,v in rr.items()},
        contrasts=contra,D_star=dsummary(DACT),D_star_equal=dsummary(eqD),equal_against_W3src=dsummary(ew[:,0]),equal_against_M3=dsummary(em[:,0]),gates=gates,
        verdict='CANDIDATE_REVIEW_ONLY' if all(gates.values()) else 'STOP',
        guaranteed_zero_legacy_native_coverage=dict(TS=TS,available=legacy_lost.sum(0),Hybrid_recovered=got.sum(0),
            W_only_recovered=(legacy_lost&hit('W-only')).sum(0),AP95_tricycle_total=int((legacy_lost[:,9]&tri).sum()),
            AP95_tricycle_recovered=int((got[:,9]&tri).sum())),
        diagnostic=diag,mechanism=mechanism,seal=seal)
    np.savez_compressed(OUT/'hx_ledger.npz',gt_key=idx,stems=stems,baseline_WBF_only_loss=legacy_lost,
        new_Hybrid_wbf_only_recovered=got,native_only=native_ex,WBF_only=mean_ex,D_star=DACT,D_equal=eqD,
        **{k+'_'+x:y for k,v in rr.items() if k not in OLDER for x,y in v.items()})
    write('result.json',report)
    write('assets.json',{p.name:[p.stat().st_size,C.sha(p)] for p in sorted(OUT.iterdir())
                        if p.suffix in ('.json','.npz','.pkl','.py','.sh')})
    note('Hybrid verdict',report['verdict'],'D*',DACT[0],gates,'total cpu',cpu_total())

if __name__=='__main__':
    run()
