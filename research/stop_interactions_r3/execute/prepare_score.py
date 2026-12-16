"""Only scored after all four new lists seal; reuse frozen W/X0 and RF arrays."""
from pathlib import Path
from collections import Counter
import json
import os
import pickle
import numpy as np
from prepare_decode import (
    ROOT,RUN,OUT,HX,LEG,RF,REPAIR,SPEC,ARMS,HASH,C,TS,Box,verify,load_gzip,save,paths, note,cpu_total)
import assess as A
import hx_assess as H

STRICT=(5,8,9)
GT_SHA='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'

def matrix(m):
    # RF2 archived [macro12/10, resample row, mAP/ten IoU columns].
    assert m.shape==(2,896,11)
    return np.c_[m[0],m[1,:,0]]

def metric(ts):
    return [ts['mAP50-95'],*[v for k,v in sorted(ts['by_iou'].items())]]

def provenance(a,raw):
    if raw<0:return 0
    # Match scores/coordinates from multiple native origins never multiply
    # their vote. This only identifies the winning proposal's geometry.
    return sum(1<<i for i in set(int(a['Y'][j,6]) for j in np.flatnonzero(a['obs_left']==raw)))

def eval_conditions(p,equal,scenes):
    # Numeric metadata order: mAP12, AP50..95, mAP10.
    x=p['X01'];w=p['W01'];b=p['W0'];x0=p['X0'];x1=p['X1']
    a=w-b; k=x0-b;total=x-b;u=x-w;v=x-x0
    I=u-k
    I_alt=(x-x1)-(w-p['W1'])
    D=x-np.maximum.reduce([p[i] for i in ('W0','W1','W01','X0','X1','M01')])
    ds=lambda z:dict(point=float(z[0]),ci95=np.quantile(z[1:601],[.025,.975]),
        fold=z[601:606],fold_npos=int((z[601:606]>0).sum()),
        delete_one=[[scenes[np.argmin(z[606:])],z[606:].min()],[scenes[np.argmax(z[606:])],z[606:].max()]])
    common=lambda q:q[0]>=.10 and np.quantile(q[1:601],.025)>0 and (q[601:606]>0).sum()>=4
    strict=lambda q:q[0,9:11].sum()>=0
    risk=lambda q:q[0,1]>=-.10 and q[0,10]>=-.10 and strict(q)
    rmax=x-np.maximum(x0,x1);hd=x-np.maximum(w,p['M01'])
    g={
        'D':bool(common(D[:,0])), 'I':bool(common(I[:,0])),
        'RF_X01_vs_max_X0_X1_point':rmax[0,0]>=.10,
        'RF_four_folds':(rmax[601:606,0]>0).sum()>=4,
        'RF_mAP10':rmax[0,-1]>0,
        'RF_X0_lower':np.quantile((x-x0)[1:601,0],.025)>0,
        'RF_X1_lower':np.quantile((x-x1)[1:601,0],.025)>0,
        'RF_X0_risk':risk(x-x0), 'RF_X1_risk':risk(x-x1),
        'HX_X01_vs_max_W01_M01':common(hd[:,0]),
        'HX_W01_risk':u[0,1]>=-.10 and strict(u) and u[0,-1]>0,
        'HX_W0_risk':risk(total) and total[0,-1]>0,
        'HX_W01_equal':equal['W01'][0,0]>0, 'HX_W0_equal':equal['W0'][0,0]>0}
    out={k:A.summary(z,scenes) for k,z in dict(a=a,b=k,T=total,u=u,v=v,I=I,I_seed1=I_alt,
            D=D,RF_joint=rmax,HX_joint=hd,X01_minus_X1=x-x1,X01_minus_U01=x-p['U01']).items()}
    return dict(gates=g, D=ds(D[:,0]), I=ds(I[:,0]), contrasts=out,
        equal={k:A.summary(z,scenes) for k,z in equal.items()},all_AP_gates=all(g.values())),(I[:,0],D[:,0])

def affections(maxima,target):
    q=A.overlap(np.array(maxima,float).reshape(-1,5),target)
    return q.max(0,initial=0.)[:,None]>=TS
def native_coords(seq):
    return [[b[0],*Box(int(b[0]),tuple(b[1:5]),float(b[5])).xyxy] for b in seq]

def endpoint_old():
    verify(LEG/'ledger.npz',HASH['legacy_ledger']);verify(HX/'hx_ledger.npz',HASH['hx_ledger'])
    verify(REPAIR/'ap_arrays.npz',HASH['rf_arrays'])
    bank={}
    with np.load(LEG/'ledger.npz',allow_pickle=False) as f:
        w=f['weights'];scene=f['scene_names'].tolist();keys=f['gt_key']; names=f['stems'].tolist()
        for a,m in ('W0','W3src'),('M0','M3'):
            bank[a]={k:f[m+'_'+k] for k in ('ap','winners','covered','env','tp','fp','lengths','per_class')}
        bnative=f['max_iou'].max(1)[:,None]>=TS
        bmean=f['W3src_stage'][1].astype(bool)
    with np.load(HX/'hx_ledger.npz',allow_pickle=False) as f:
        assert np.array_equal(keys,f['gt_key']) and f['stems'].tolist()==names
        bank['X0']={k:f['Hybrid_'+k] for k in ('ap','winners','covered','env','tp','fp','lengths','per_class')}
    with np.load(REPAIR/'ap_arrays.npz',allow_pickle=False) as f:
        assert np.max(abs(matrix(f['P0'])-bank['W0']['ap']))<1e-8
        for a,k in ('W1','P1'),('W01','P01'):bank[a]={'ap':matrix(f[k])}
    return bank,w,scene,keys,names,bnative,bmean

def run():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and len(os.sched_getaffinity(0))==1
    s=C.read(OUT/'seal.json')
    assert s['images']==700 and s['source']==os.environ['FROZEN_SHA'] and s['spec']==SPEC
    f=OUT/'joint-sealed.pkl'; verify(f,s['sha'])
    verify(C.SPLITS['B'],GT_SHA)
    gt_names,gt,_=C.annotation('B')
    bank,w,scene,idx,names,bnative,bmean=endpoint_old()
    folds,groups,draw,masks=C.partition(names,gt,'B')
    assert len(names)==700 and len(scene)==290 and len(idx)==5296 and gt_names==names
    sig=np.asarray([groups[n] for n in names])
    assert np.array_equal(w,np.vstack([np.ones(700,int),draw,*masks.values(),*[sig!=q for q in scene]]))
    counts=np.array([np.bincount([b.category for b in gt[s]],minlength=12) for s in names])
    keys={(n,int(j)):i for i,(s,j) in enumerate(idx) for n in [names[s]]}
    assert list(keys)==[(s,j) for s in names for j in range(len(gt[s]))]
    preds=load_gzip('pred'); old=load_gzip('winner')
    report=C.read(REPAIR/'result.json')
    for k,n in ('W0','P0'),('W1','P1'),('W01','P01'):
        winners=np.full((len(keys),10),-1,np.int16);valid=np.zeros_like(winners,bool)
        for t,threshold in enumerate(TS):
            q=old[n][str(threshold)]
            for s,j,r in q['winner']:winners[keys[s,j],t]=r
            for s,j in q['coverage']:valid[keys[s,j],t]=True
        if k=='W0':
            assert np.array_equal(winners,bank[k]['winners'])
        else:
            bank[k].update(winners=winners,covered=valid,
                per_class=np.array([[report['all_ap'][n]['per_class'][c]['by_iou'][f'{t:.2f}']*100 for t in TS] for c in A.CLASSES]))
    del old
    P={k:{} for k in ('W0','W1','W01','X0',*ARMS)}
    for a,k in ('W0','P0'),('W1','P1'),('W01','P01'):
        P[a]={n:H.rows(preds[k][n]) for n in names};bank[a]['lengths']=np.array([len(P[a][n]) for n in names])
    del preds
    ncover=[];wcover=[];src={};witness={};line=[]
    with f.open('rb') as p,(HX/'hx_sealed.pkl').open('rb') as h:
        for n in names:
            n2,z=pickle.load(p);n3,hx=pickle.load(h);assert n==n2==n3
            for k,q in z['arms'].items():
                P[k][n]=H.rows(q['rows'])
            P['X0'][n]=H.rows(hx['Hybrid']['rows'])
            q=z['X01_candidates']; sel=z['arms']['X01']
            target=np.array([[g.category,*g.xyxy] for g in gt[n]]).reshape(-1,5)
            ncover.append(affections([[int(x[0]),*A.as_box(x,1.).xyxy] for x in q['X']],target))
            wcover.append(affections(native_coords(q['W']),target))
            src[n]=np.array([provenance(q,j) for j,_ in sel['key']],np.uint8)
            witness[n]=sel['key']
            pre=z['RF_merge']['merged']
            line.append(np.stack([affections(native_coords(z[k]),target) for k in ('R0','R1')]+
                        [affections(native_coords([item[0] for item in pre if predicate(item)]),target)
                         for predicate in (lambda v:True,lambda v:v[2],lambda v:v[3])]))
        assert p.read(1)==h.read(1)==b''
    for k in ARMS:
        bank[k]=A.assess_arm(P[k],gt,names,w,counts,keys,None,k)
    equal={}
    for a in ('W01','W0'):
        cut=np.minimum(bank['X01']['lengths'],bank[a]['lengths'])
        for k in (a,'X01'):
            b=bank[k]
            if np.array_equal(cut,b['lengths']):q=b['ap']
            else:q=H.retained_metrics(P[k],idx,b['winners'],names,cut,w,counts)
            equal[a]=q if k==a else q-equal[a]
    hist={k:v['ap'] for k,v in bank.items()}
    result,arrays=eval_conditions(hist,equal,scene)
    nz,wz=np.concatenate(ncover,axis=0),np.concatenate(wcover,axis=0)
    path=np.concatenate(line,axis=1)
    hit=lambda k:bank[k]['winners']>=0
    win_src=np.zeros((len(keys),10),np.uint8)
    for i,(im,j) in enumerate(idx):
        n=names[im]
        for t,k in enumerate(bank['X01']['winners'][i]):
            if k>=0:win_src[i,t]=src[n][k]
    wn,wo,xn,xo=(hit(k) for k in ('W01','W0','X01','X0'))
    na=nz&~wz; wa=wz&~nz
    n0=bnative&~bmean;w0=bmean&~bnative
    k=lambda x,y,n,m:(x&~y&n).sum(0)-(y&~x&m).sum(0)
    K=k(xn,wn,na,wa)-k(xo,wo,n0,w0)
    saved=wo&~wn&xn&na&(win_src>0)
    scenes_per=np.asarray([groups[names[i]] for i,j in idx]); focus=lambda u:u[:,STRICT]
    def events(m):
        v=focus(m).any(1)
        return dict(by_t=m.sum(0),strict_events=int(focus(m).sum()),strict_unique_GT=int(v.sum()),
                    strict_scenes=len(set(scenes_per[v])))
    coverage=dict(new_native_only=events(na),new_mean_only=events(wa), both=events(nz&wz),none=events(~nz&~wz),
        retained_top100=events(bank['X01']['covered']),formal=events(xn))
    transition=dict(restore_W0_after_W01=events(wo&~wn&xn),
        native_only_path_saved=events(saved),native_path_RF_source=events(saved&((win_src&2)>0)),
        native_path_F_or_D_only=events(saved&((win_src&2)==0)),
        reverse_loss_X01_damages_W01=events(wn&~xn),W0_preserved_in_W01_but_X01_lost=events(wo&wn&~xn),
        new_W01_and_held=events(~wo&wn&xn),only_joint_rescue=events(~wo&~wn&~xo&xn),
        both_singles_hit_joint_lost=events(xo&wn&~xn),
        restore_already_in_X0=events(wo&~wn&xn&xo),restore_not_in_X0=events(wo&~wn&xn&~xo))
    lead=wo&~wn
    stage=path
    coverage['W0_hit_W01_miss_stage_counts']={
        k:events(lead&a) for k,a in dict(before_RF_pair_union=stage[0]|stage[1],
             after_RF_pair_half_before_score_floor=stage[2],after_score_floor_before_NMS=stage[3],after_RF_NMS=stage[4],
             any_new_native=nz,any_new_mean=wz,W01_top100_covers=bank['W01']['covered']).items()}
    coverage['W0_hit_W01_miss_RF_loss_breakdown']={
        k:events(lead&a) for k,a in dict(
        RF_coord_or_pair_lost=(stage[0]|stage[1])&~stage[2],RF_floor_lost=stage[2]&~stage[3],RF_NMS_lost=stage[3]&~stage[4],
        native_edge_mean_gone=na,new_mean_not_in_W01_top100=wz&~bank['W01']['covered'],
        W01_top100_covered_but_formally_unmatched=bank['W01']['covered']).items()}
    mech_ok=bool(K[list(STRICT)].sum()>0 and focus(saved).any())
    parallel=(xn&na&~hit('U01')).sum(0)-(hit('U01')&na&~xn).sum(0)
    mean=(xn&wa&~hit('M01')).sum(0)-(hit('M01')&wa&~xn).sum(0)
    mech_union=bool(hist['X01'][0,0]>hist['U01'][0,0] and parallel[8:].sum()>0 and mean[8:].sum()>0)
    diff_cls=bank['X01']['per_class']-bank['W0']['per_class']
    best=[i for i in np.argsort(-diff_cls.mean(1),kind='stable') if diff_cls.mean(1)[i]>0][:2]
    diagnostics={}
    categories=np.array([gt[names[s]][j].category for s,j in idx])
    for k in ('W0','W01','X0','X1','X01','M01','U01'):
        a=bank[k]
        if 'tp' not in a:a['tp']=np.stack([hit(k)[categories==c].sum(0) for c in range(12)])
        diagnostics[k]=H.report_diag(P[k],gt,names,idx,a,k,None,None,None)
    envelope={}
    for a in ('W0','W01','X0','X1','M01','U01'):
        # W01 recovery doesn't archive full per-class P-R envelope. This is
        # rebuilt from its archived winner/score ordering, not rescored.
        ref=bank[a].get('env')
        if ref is None:
            ref=fixed_envelope(P[a],bank[a]['winners'],names,idx,counts)
        v=bank['X01']['env']-ref
        envelope[a]=dict(positive=np.maximum(v,0).mean(2),negative=np.minimum(v,0).mean(2))
    result.update(status='REVIEW_ONLY' if result['all_AP_gates'] and mech_ok else
                          ('ENDPOINT_ONLY_NO_MECHANISM_STOP' if result['all_AP_gates'] else 'STOP'),
                  source=os.environ['FROZEN_SHA'],spec=SPEC,scenes=290,GT=5296,rows={k:int(v['lengths'].sum()) for k,v in bank.items() if 'lengths'in v},
                  arms={k:dict(AP=A.summary(v['ap'],scene),per_class=v['per_class']) for k,v in bank.items()},
                  coverage=coverage,transition=transition,K_by_threshold=K,
                  K_strict_delta=int(K[list(STRICT)].sum()),direction=mech_ok,hybrid_union_mechanism=mech_union,
                  union_native_net=parallel,union_WBF_net=mean,diagnostic=diagnostics,envelope=envelope,
                  macro_drop2=dict(removed=[A.CLASSES[i] for i in best],
                        delta=float(np.delete(diff_cls,best,axis=0).mean()),against='W0',gate=False))
    save('result.json',result)
    np.savez_compressed(OUT/'joint-ledger.npz',GT_index=idx,stems=names,saved=saved,win_src=win_src,native=nz,mean=wz,
                       bank_path=path,W0_native=bnative,W0_mean=bmean,I=arrays[0],D=arrays[1],
                       **{k+'_win':v['winners'] for k,v in bank.items()},
                       **{k+'_AP':v['ap'] for k,v in bank.items()})
    save('assets.json',{f.name:[f.stat().st_size,C.sha(f)] for f in OUT.iterdir() if f.suffix in {'.pkl','.npz','.json','.py','.sh'}})
    note('R3 complete',result['status'],result['D']['point'],result['I']['point'],cpu_total())

def fixed_envelope(pred,matches,names,idx,counts):
    starts=np.r_[0,np.cumsum([len(pred[n]) for n in names])]
    cls=np.array([b.category for n in names for b in pred[n]])
    conf=np.array([b.confidence for n in names for b in pred[n]])
    flags=np.zeros((10,len(cls)),bool)
    for i,(im,_) in enumerate(idx):
        y=matches[i]
        for t,r in enumerate(y):
            if r>=0:flags[t,starts[im]+r]=True
    out=np.zeros((12,10,101))
    for c,n in enumerate(counts.sum(0)):
        ix=np.flatnonzero(cls==c);ix=ix[np.argsort(-conf[ix],kind='stable')]
        if not n:continue
        for t in range(10):
            pos=np.flatnonzero(flags[t,ix]);pr=np.arange(1,len(pos)+1)/(pos+1)
            env=np.r_[np.maximum.accumulate(pr[::-1])[::-1],0.]
            out[c,t]=100*env[np.minimum(len(pos),np.arange(101)*n//100)]
    return out

if __name__=='__main__':
    run()
