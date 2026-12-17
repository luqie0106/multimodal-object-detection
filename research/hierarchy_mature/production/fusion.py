"""One frozen H4-X production replay over the verified 26-slot RealHS anchor."""
import collections,os,resource,sys
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

from sealed import (ROOT,RUN,SOURCE,LEFT,SLOT,RF_NEW,RF_OLD,RF_OLD_CAND,CONTRACTS,sha,atomic,input_record)
sys.path.insert(0,str(ROOT))
from research.r45_production import produce as P
from research.r44_production.common import cases,RECIPE
from r38_round8_production_contracts import checked,read
from r38_r39_evaluate import unpack
from r9_cpu.d2_rt_duplicates_lib import nms
from r24_data import write_predictions
from e05_competition_eval import valid_box
import numpy as np
from e05_competition_eval import Box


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
 return stems,extra,model,job,head,ss



from time import process_time
from collections import Counter
from hashlib import sha256
import pickle
from r29_astra_production import historical
from research.r44_production.fusion import make_pool,rerank_pool
from family import sources,inner,cross,decode_families
from sealed import LIM


def family_layout(ww):
    fm=read(SOURCE/'family-manifest.json')
    checked(ROOT/'docs/MMD_R14_assets.json',fm['r14_sha256'])
    model=read(checked(ROOT/'mmd_r34_production.json',fm['r34_sha256']))['model']
    assert model['name']=='R34-DEIMv2-DINOv3-X-Train2000-Final100-EMA'
    a,*_=historical()
    assert [v['id'] for v in a['members']]==fm['production_v12_ids']
    assert ['R6','R7','XFinal','R34',*case['additions'],'R45Final','R45Best','IRX-real']==fm['additional_slot_ids']
    groups=fm['families']
    assert sorted(j for g in groups.values() for j in g)==list(range(26)) and len(groups)==7
    mapping=np.array([next(i for i,g in enumerate(groups.values()) if j in g) for j in range(26)],dtype=np.int64)
    budget=np.bincount(mapping,weights=ww)
    assert budget.sum()==ww.sum()==46.5
    return mapping,budget,fm


def treatment():
    begin=process_time()
    a=read(RUN/'anchor.json')
    assert a['anchor_exact'] and a['anchor_sha256']==LEFT['zip_sha'] and a['images']==1000
    R=ROOT/'runs/research'
    checked(R/'ap-preservation-a-20261216a/decode.py','feb6d4d3e99fc09edd5342af2744eac5fd8a711c390e93fdf5e0fa16869b1d3c')
    checked(R/'r20-lgf-20261215a/src/clusters.py','8bdc5434914083740df6e766058772a17040cb89521f6e5103d5ab2c24e3005f')
    sys.path.insert(0,str(R/'ap-preservation-a-20261216a'))
    import decode
    decode.sparse(np.zeros((1,5)),np.zeros((1,8)),decode.TS)
    stems,extra,model,job,head,ww=ingress()
    ww=np.asarray(ww)
    mapping,budget,fm=family_layout(ww)
    q=input_record(LEFT)
    extra['IRX-real']=shape(load_bank(ROOT/q['detector'],q['candidate_sha256'],stems),stems)
    archive=unpack(read(checked(ROOT/q['s0'],q['s0_sha'])))
    assert set(archive)==set(stems)
    assert [*job['r45'],['IRX-real',2]]==[['R45Final',4],['R45Best',4],['IRX-real',2]]
    result={};counts=Counter()
    pil=set(sorted(stems,key=lambda s:sha256(s.encode()).digest())[:32])
    order=[s for s in stems if s in pil]+[s for s in stems if s not in pil]
    total=ww.sum()
    # Warm the existing family JIT so fixed overhead is measured once, not extrapolated.
    body=np.ones((1,8),float);body[0,3]=25.
    inner(body,mapping);cross(body,np.ones(1),total,len(ww))
    start=process_time()
    with (RUN/'lineage.pkl').open('xb') as f:
        for j,s in enumerate(order,1):
            n=P._S['native'];old=P._S['prepared'][s]
            pp=[*old,*[nms(n[k][s],case['c4_nms'] if k=='C4' else .7) for k in case['additions']],
                *[extra[k][s] for k in ('R45Final','R45Best','IRX-real')]]
            assert len(pp)==len(ww)==26
            c4=nms(n['C4'][s],.9);best=nms(n['Best'][s],.7)
            fused=P.fuse_tau(pp,ww,.001)
            original,kinds=make_pool(fused,c4,best,total,case['best_weight'])
            ref=rerank_pool(original,pp[16],pp[17],kinds,model,case['method'])
            assert ref==archive[s],('Production anchor S0 replay mismatch',s)
            raw,seq=sources(pp,ww)
            assert len(raw), ('Missing native rows',s)
            z,leaf_to_nodes,representative,leaf_counts=inner(raw,mapping)
            assert np.allclose(z[:,1].sum(),raw[:,1].sum(),rtol=1e-12,atol=1e-12)
            pre,m,ids=cross(z,leaf_counts,total,len(ww))
            (name,boxes,trace),=decode_families(z,budget,pre,m,ids,decode,total)
            assert name=='H4-X' and len(boxes)<=200
            pool,kinds=make_pool(boxes,c4,best,total,case['best_weight'])
            result[s]=rerank_pool(pool,pp[16],pp[17],kinds,model,case['method'])
            primary={id(b):i for i,b in enumerate(boxes)}
            ids_by_geometry={(b.category,b.xywh):primary[id(b)] if k==0 else -int(k)
                             for b,k in zip(pool,kinds)}
            lineage=[ids_by_geometry[(b.category,b.xywh)] for b in result[s]]
            pickle.dump((s,seq,leaf_to_nodes,representative,m,ids,trace,np.asarray(lineage,np.int16)),f,5)
            counts.update(native=len(raw),family_nodes=len(z),over_family_mass=int((z[:,1]>budget[z[:,3].astype(int)]).sum()),
                          eligible_cross_p200=len(pre),decoder_outputs=len(boxes),final_rows=len(lineage),
                          changed_s0_images=int(result[s]!=ref),
                          selected_c4=lineage.count(-1),selected_best=lineage.count(-2))
            if j==32:
                forecast=1.2*(process_time()-start)*968/32
                # Existing exact-cache SAM full-prompt receipt ≤7 min incl. CPU. Preserve
                # 8 minutes of hard CPU headroom for it and downstream verification.
                projected=process_time()-begin+forecast+480
                atomic(RUN/'cpu_admission.json',dict(pilot_images=j,projected_remaining_fusion_cpu_s=forecast,
                        projected_total_cpu_s=projected,pass_gate=projected<LIM['cpu_s']))
                assert projected<LIM['cpu_s'],'32-image CPU forecast exceeds hard envelope'
            if j%100==0:print('DECODER',name,j,flush=True)
    assert len(result)==1000 and counts['changed_s0_images']>0
    weights=ww.tolist()
    atomic(RUN/'anchor_fusion.json',dict(original_s0_exact_images=1000,old_s0_sha=q['s0_sha'],weights=weights,
           anchor_sha=q['zip_sha'],head=head,source_slots=26,total=46.5,exit_code=0))
    out=RUN/'decoder_s0.json.gz';write_predictions(out,{s:result[s] for s in stems})
    atomic(RUN/'fusion.json',dict(original_s0_exact_images=1000,source_slots=26,total_weight=46.5,
        source_weights=weights,families=fm['families'],family_weight=budget.tolist(),
        head_sha=head['sha256'],arm='H4-X',cap=200,graphs=70,counts=dict(counts),lineage_sha256=sha(RUN/'lineage.pkl'),
        images=1000,rows=sum(map(len,result.values())),prediction_sha256=sha(out),exit_code=0))


if __name__=='__main__':
    assert os.environ['CUDA_VISIBLE_DEVICES']==''
    with threadpool_limits(limits=1):treatment()
