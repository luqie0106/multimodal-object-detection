"""Trace exact production WBF ownership then project only approved P2 MEDOID."""
import gzip, json, os, sys
from collections import Counter
from dataclasses import replace
from math import fsum

import numpy as np
import ensemble_boxes.ensemble_boxes_wbf as W
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

from sealed import (ROOT,RUN,SOURCE,LB,LB_S0,BASE_ZIP,LEFT,BANKS,ARM,RF_OLD,RF_OLD_CAND,CONTRACTS,sha,atomic,input_record,bank_path,check)
from regional import Member, valid, close_box, agreement, iou
sys.path.insert(0,str(ROOT))
from research.r45_production import produce as P
from research.r44_production.common import cases,RECIPE
from r38_round8_production_contracts import checked,read
from r38_r39_evaluate import unpack
from r9_cpu.d2_rt_duplicates_lib import nms
from r24_data import write_predictions
from e05_competition_eval import Box,valid_box
from research.r44_production import fusion as RF

plan=read(SOURCE/'anchor-plan.json')
case=cases(read(RECIPE))['V38']


def load_bank(folder,digest,stems):
 b=unpack(read(checked(folder/'candidates.json.gz',digest)))
 assert len(b)==1000 and set(b)==set(stems)
 return b


def shape(raw,stems):
 return {s:nms([p for p in raw[s] if p.confidence>=.001],.7) for s in stems}


def ingress():
 priorbase=ROOT/plan['historical_directory']
 full=ROOT/plan['full_directory']
 checked(priorbase/'run/frozen-plan.json',plan['historical_plan_sha256'])
 reg=read(checked(priorbase/'run/registry.json',plan['historical_registry_sha256']))
 prior=reg['P13+ECDet2'];head=prior['head']
 assert head['sha256']=='de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78'
 model=joblib.load(checked(ROOT/head['path'],head['sha256']))
 assert case['method']=='TransferExpanded' and model.n_features_in_==32
 assert case['c4_nms']==.7 and case['best_weight']==4
 fr={}
 for k in ('C4Full','RFFull'):
  q=full/k/'report.json';report=read(q)
  assert report['split']=='Test1000' and report['images']==1000 and report['exit_code']==0 and not report['labels_read']
  assert report['checkpoint_sha256']==plan['full_ema_checkpoint_sha256'][k] and report['ema_used']
  fr[k]=report
 stems,native,weights,base=P.load_base()
 extra,receipts=P.load_r45(ROOT/'runs/ops/r45-test1000-20261207/full-01',stems)
 assert list(weights)==prior['members']['base_weights'] and case['additions']==prior['members']['context_additions']
 assert len(weights)==20 and weights[14]==4 and all(x['candidate_sha256']==prior['r45_candidates'][n]['candidate_sha256']
                                for n,x in receipts.items())
 assert list(case['additions'])==['C3','Best','C4'] and list(case['additions'].values())==[4,4,4]
 job=prior['job'];assert job['version']=='V38' and not job['replace_c3'] and job['tau']==.001
 assert job['r45']==[['R45Final',4],['R45Best',4]] and job['family']==[['ECDet',2]]
 d=load_bank(full/'C4Full',fr['C4Full']['candidate_sha256'],stems)
 assert fr['RFFull']['checkpoint_sha256']==RF_OLD and fr['RFFull']['candidate_sha256']==RF_OLD_CAND
 assert fr['RFFull']['identity_sha256']==CONTRACTS['identity_sha']
 r=load_bank(full/'RFFull',RF_OLD_CAND,stems)
 swapped={s:[*base[s][:14],nms(r[s],.7),*base[s][15:]] for s in stems}
 assert all(len(v)==20 for v in swapped.values())
 P._S.update(native={**native,'C4':d},ww=weights,prepared=swapped,r45=extra,jobs={})
 ss=[*weights,*case['additions'].values(),4,4,2];assert len(ss)==26 and sum(ss)==46.5 and ss[22]==4 and ss[25]==2
 return stems,extra,model,job,head,ss,r


# Numeric slots are from the original 28 effective production streams, NOT 27-route H600.
TRAJ=('A','B2Long-full','A','B-old','B-old','A','R0-full','R1full','R1full','R1full','R1full',
      'B2Long-full','RT1400','DEIM-native','RFFull50','W/R29-Best87','R6','R7','XFinal','R34-Full100',
      'C3','Best79','C4Full120','R45','R45','IRX-Train1400-Real')
assert len(TRAJ)==26
SOURCE_HASHES=('7791aa219410ca3376f980691deb0ec8fd76989f85327f5c60e846d42517002e',
               '9f5d9b0ba0b1bdf2b6e4c9e129459058d404b34868b79b964ef1eafbbbfa887b')


def trace(per,weights,tau):
    assert tau==.001 and len(per)==len(weights)==28
    ww=np.asarray(weights,dtype=float)
    # Identical threshold, clamp, vendor neighbor match, reweight and unstable tie ordering
    # as production weighted_boxes_fusion; no reordered/rounded joins.
    corners=[[[min(max(v,0.),1.) for v in b.xyxy] for b in xs] for xs in per]
    labels=W.prefilter_boxes(corners,[[b.confidence for b in r] for r in per],
                             [[b.category for b in r] for r in per],ww,.001)
    clusters=[];joined=[]
    for ls in labels.values():
        m=[]; weighted=np.empty((0,8))
        for r in ls:
            j,_=W.find_matching_box_fast(weighted,r,.75)
            if j<0:m.append([r.copy()]);weighted=np.vstack((weighted,r.copy()))
            else:m[j].append(r);weighted[j]=W.get_weighted_box(m[j],'avg')
        for j,c in enumerate(m):weighted[j,1]=weighted[j,1]*min(len(ww),len(c))/ww.sum()
        clusters.extend(m);joined.extend(weighted)
    if not joined:return [],[]
    order=np.asarray(joined)[:,1].argsort()[::-1]
    boxes=[]
    for j in order:
        row=joined[j];x,y,X,Y=row[4:]
        boxes.append(Box(int(row[0]),((x+X)/2,(y+Y)/2,X-x,Y-y),min(float(row[1]),1.)))
    return boxes,[clusters[j] for j in order]


def capture(stem,key,ref_compare):
    """Execute the original predict path, observing WBF and ranked object identities."""
    old_f,old_m,old_r,old_n=P.fuse_tau,RF.make_pool,RF.rerank_pool,RF.nms
    snapshot={}
    def fuse(per,weights,tau):
        out,clusters=trace(per,weights,tau)
        if ref_compare:
            assert old_f(per,weights,tau)==out,('vendor WBF admission',stem)
        snapshot['clusters']={id(b):q for b,q in zip(out,clusters)}
        return out
    def pool(fused,*args):
        rows,kinds=old_m(fused,*args)
        assert len(rows)==len(kinds)
        links=[snapshot['clusters'][id(b)] if k==0 else None for b,k in zip(rows,kinds)]
        snapshot.update(pool=rows,links=links)
        return rows,kinds
    def tap_nms(ranked,tau):
        rows,links=snapshot['pool'],snapshot['links']
        assert tau==.9 and len(ranked)==len(rows),('official backend contract',stem)
        assert all((a.category,a.xywh)==(b.category,b.xywh) for a,b in zip(ranked,rows))
        snapshot['ranked']={id(b):q for b,q in zip(ranked,links)}
        assert len(snapshot['ranked'])==len(ranked),'ambiguous ranked object identity'
        return old_n(ranked,tau)
    def rerank(rows,*args):
        # No temporary patch outside the actual TransferExpanded downstream NMS.
        assert rows is snapshot['pool']
        RF.nms=tap_nms
        try:return old_r(rows,*args)
        finally:RF.nms=old_n
    P.fuse_tau,RF.make_pool,RF.rerank_pool=fuse,pool,rerank
    try:
        got,stock=P.predict((stem,key))
        assert got==stem
        return stock,[snapshot['ranked'][id(b)] for b in stock]
    finally:
        P.fuse_tau,RF.make_pool,RF.rerank_pool=old_f,old_m,old_r


def medoid(b,cluster):
    """Exactly the independent MEDOID branch of regional.proposals, no REGION/MEAN execution."""
    best={}
    for j,r in enumerate(cluster):
        slot=int(r[3])
        assert float(slot)==r[3] and int(r[0])==b.category and 0<=slot<28
        role=('L','B')[slot-26] if slot>=26 else 'old'
        trajectory=role if role!='old' else TRAJ[slot]
        m=Member(slot,j,trajectory,role,tuple(map(float,r[4:8])),float(r[1]))
        assert np.isfinite(m.mass) and m.mass>0
        k=(role,) if role!='old' else ('old',trajectory)
        if k not in best or (-m.mass,m.slot,m.ordinal)<(-best[k].mass,best[k].slot,best[k].ordinal):
            best[k]=m
    old=tuple(sorted((m for m in best.values() if m.role=='old'),key=lambda m:(m.slot,m.ordinal)))
    witness=tuple(best[k] for k in (('L',),('B',)) if k in best)
    if not witness:return b,None,'no_witness'
    if len(old)<2:return b,None,'old_trajectories_lt2'
    assert valid_box(b) and all(valid(tuple(map(float,r[4:8]))) for r in cluster)
    support=tuple(m.box for m in old)
    winner=max(old,key=lambda m:fsum(iou(m.box,x) for x in support))
    assert valid(winner.box)
    w=tuple(m.box for m in witness)
    before,after=agreement(b.xyxy,w),agreement(winner.box,w)
    if after<=before:return b,None,'witness_not_improved'
    if close_box(winner.box,b.xyxy):return b,None,'same_geometry'
    x,y,X,Y=winner.box
    new=replace(b,xywh=((x+X)*.5,(y+Y)*.5,X-x,Y-y))
    assert valid_box(new) and (new.category,new.confidence)==(b.category,b.confidence)
    return new,dict(medoid_member=[int(winner.slot),int(winner.ordinal)],trajectory=winner.trajectory,
                    old_representatives=[[int(m.slot),int(m.ordinal),m.trajectory] for m in old],
                    witnesses=[[int(m.slot),int(m.ordinal)] for m in witness],agreement=[int(before),int(after)]),'changed'


def treatment():
    stages=read(RUN/'anchor.json')
    assert stages['original_lb_final_txt_exact_images']==1000 and stages['lb_zip_sha']==BASE_ZIP
    for name,h in [('research/r45_production/produce.py',SOURCE_HASHES[0]),
                   ('research/r44_production/fusion.py',SOURCE_HASHES[1]),
                   ('mmd_r29_production_assets.json','b76825ae1f282ea675c5c4e5801b2c8bddb30aa319ec7f46b2fd4a982253b2d5'),
                   ('mmd_r34_production.json','f677f09b1b4fc3bb4ec74681e497e589a3a2a367fd6d9333ddf62380044afbb8')]:
        check(ROOT/name,h)
    stems,extra,model,job,head,ww,_=ingress()
    old=unpack(read(check(LB/'swin_s0.json.gz',LB_S0)))
    assert set(stems)==set(old) and sum(map(len,old.values()))==100000
    q=input_record(LEFT)
    irx=load_bank(ROOT/q['detector'],q['candidate_sha256'],stems)
    assert sum(map(len,irx.values()))==299997
    extra['IRX-real']=shape(irx,stems)
    del irx
    dose=[]
    for a in ('L','B'):
        extra['Swin-'+a]=shape(load_bank(bank_path(a),BANKS[a][1],stems),stems)
        dose.append(['Swin-'+a,2])
    adds=[*job['r45'],['IRX-real',2],*dose]
    recipe=read(LB/'fusion.json')
    assert ww+[2,2]==recipe['source_weights'] and len(ww)==len(TRAJ)==26 and sum(ww+[2,2])==50.5
    P._S['jobs'][ARM]=(case,adds,job['tau'],model)
    result={};delta={};counts=Counter();ref_rows=0
    for i,s in enumerate(stems,1):
        stock,lineage=capture(s,ARM,i<=32)
        if stock!=old[s]:
            j=next((j for j,(a,b) in enumerate(zip(stock,old[s])) if a!=b),min(len(stock),len(old[s])))
            raise ValueError(('original LB S0 mismatch',s,j,len(stock),len(old[s]),
                              repr(stock[j]) if j<len(stock) else None,repr(old[s][j]) if j<len(old[s]) else None))
        ref_rows+=len(stock)
        out=[];audit=[]
        for j,(b,cl) in enumerate(zip(stock,lineage)):
            if cl is None:
                out.append(b);counts['native_bypass_preserved']+=1;continue
            new,note,why=medoid(b,cl)
            out.append(new);counts[why]+=1
            if note:audit.append(dict(seat=j,**note))
        assert len(out)==len(stock) and all((p.category,p.confidence)==(q.category,q.confidence) for p,q in zip(out,stock))
        result[s]=out
        if audit:delta[s]=audit
        if i%250==0:print('LB_EXACT_S0_MEDOID',i,dict(counts),flush=True)
    assert counts['changed']>0,'No distinct frozen-coordinate change; no package'
    out=RUN/'p2_s0.json.gz';write_predictions(out,result)
    from audit_io import write_audit
    write_audit(RUN/'fixed-seat-audit.json.gz',delta)
    atomic(RUN/'fusion.json',dict(exit_code=0,images=1000,rows=ref_rows,lb_s0_sha=LB_S0,source_weights=ww+[2,2],
     sources=28,total_weight=50.5,realcredit_sha=head['sha256'],original_lb_s0_exact_images=1000,original_lb_s0_exact_rows=ref_rows,
     first_32_vendor_wbf_exact=True,prediction_sha256=sha(out),changed_s0_images=len(delta),selection=dict(counts),
     source_roles=dict(old=list(TRAJ),witness=['L','B']),audit_sha=sha(RUN/'fixed-seat-audit.json.gz')))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    with threadpool_limits(limits=1):treatment()
