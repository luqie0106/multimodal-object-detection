"""Exact RealHS anchor replay then one isolated 1280-clock substitution for the XFinal ×4 slot."""
import collections,os,resource,sys
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

from sealed import (ROOT,RUN,SOURCE,LEFT,SLOT,ARM,RF_OLD,RF_OLD_CAND,CONTRACTS,sha,atomic,input_record)
sys.path.insert(0,str(ROOT))
from research.r45_production import produce as P
from research.r44_production.common import cases,RECIPE
from r38_round8_production_contracts import checked,read
from r38_r39_evaluate import unpack
from r9_cpu.d2_rt_duplicates_lib import nms
from r24_data import write_predictions
from e05_competition_eval import valid_box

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
 assert len(weights)==20 and weights[14]==4 and weights[18]==4 and all(x['candidate_sha256']==prior['r45_candidates'][n]['candidate_sha256']
                                for n,x in receipts.items())
 assert list(case['additions'])==['C3','Best','C4'] and list(case['additions'].values())==[4,4,4]
 job=prior['job'];assert job['version']=='V38' and not job['replace_c3'] and job['tau']==.001
 assert job['r45']==[['R45Final',4],['R45Best',4]] and job['family']==[['ECDet',2]]
 d=load_bank(full/'C4Full',fr['C4Full']['candidate_sha256'],stems)
 assert fr['RFFull']['checkpoint_sha256']==RF_OLD and fr['RFFull']['candidate_sha256']==RF_OLD_CAND
 assert fr['RFFull']['identity_sha256']==CONTRACTS['identity_sha']
 xr=read(ROOT/'mmd_r34_production.json')['cached_sources']['XFinal']
 assert xr['sha256']=='4d3cb4ff6660f218a73ea85d5460ad5f5e618bf447abe16aae44d7e7fcf0384b'
 checked(ROOT/xr['path'],xr['sha256'])
 r=load_bank(full/'RFFull',RF_OLD_CAND,stems)
 swapped={s:[*base[s][:14],nms(r[s],.7),*base[s][15:]] for s in stems}
 assert all(len(v)==20 for v in swapped.values())
 P._S.update(native={**native,'C4':d},ww=weights,prepared=swapped,r45=extra,jobs={})
 ss=[*weights,*case['additions'].values(),4,4,2];assert len(ss)==26 and sum(ss)==46.5 and ss[22]==4 and ss[25]==2
 return stems,extra,model,job,head,ss,r


def anchor():
 h=read(RUN/'anchor.json');assert h['anchor_exact'] and h['anchor_sha256']==LEFT['zip_sha'] and h['images']==1000
 stems,extra,model,job,head,ww,r=ingress()
 q=input_record(LEFT)
 b=load_bank(ROOT/q['detector'],q['candidate_sha256'],stems)
 assert sum(map(len,b.values()))==299997
 extra['IRX-real']=shape(b,stems)
 archive=unpack(read(checked(ROOT/q['s0'],q['s0_sha'])))
 assert set(archive)==set(stems)
 aa=[*job['r45'],['IRX-real',2]]
 P._S['jobs']['anchor']=(case,aa,job['tau'],model)
 for j,s in enumerate(stems,1):
  assert P.predict((s,'anchor'))[1]==archive[s],('Original S0 exact row field or order mismatch',s)
  if j%250==0: print('ANCHOR_S0_EXACT',j,flush=True)
 atomic(RUN/'anchor_fusion.json',dict(original_s0_exact_images=1000,old_s0_sha=q['s0_sha'],weights=ww,
        anchor_sha=q['zip_sha'],head=head,source_slots=26,slot_index=18,slot='XFinal',old_rf_checkpoint=RF_OLD,old_rf_candidates=RF_OLD_CAND,irx_slot_index=25,total=46.5,exit_code=0))


def treatment():
 proof=read(RUN/'anchor_fusion.json')
 assert proof['original_s0_exact_images']==1000 and proof['anchor_sha']==LEFT['zip_sha']
 assert proof['old_s0_sha']==LEFT['s0_sha'] and read(RUN/'anchor.json')['anchor_exact']
 stems,extra,model,job,head,ww,r=ingress()
 assert proof['weights']==ww and proof['head']==head
 old=unpack(read(checked(ROOT/LEFT['s0'],LEFT['s0_sha'])))
 q=read(RUN/'native/report.json')
 assert q['identity_sha256']==CONTRACTS['identity_sha'] and q['arm']==ARM and q['images']==1000 and q['labels_read'] is False
 pin=read(SOURCE/'detector.json')
 assert q['checkpoint_sha256']==pin['checkpoint'] and q['views']==['native_rgb1280'] and q['dimensions_sha256']==CONTRACTS['dimensions_sha']
 irx=load_bank(ROOT/LEFT['detector'],LEFT['candidate_sha256'],stems)
 extra['IRX-real']=shape(irx,stems)
 del irx
 new=shape(load_bank(RUN/'native',q['candidate_sha256'],stems),stems)
 for s,v in P._S['prepared'].items():
  assert len(v)==20 and ww[18]==4
  v[18]=new[s]
 aa=[*job['r45'],['IRX-real',2]]
 P._S['jobs']['treatment']=(case,aa,job['tau'],model)
 result={}
 for j,s in enumerate(stems,1):
  st,rows=P.predict((s,'treatment'))
  assert st==s
  result[s]=rows
  if j%250==0:print('XFINAL1280_FUSED',j,flush=True)
 assert len(result)==1000 and all(len(r)<=100 and all(map(valid_box,r)) for r in result.values())
 changes=sum(result[s]!=old[s] for s in stems)
 assert changes
 out=RUN/'x1280_s0.json.gz';write_predictions(out,result)
 atomic(RUN/'fusion.json',dict(original_s0_exact_images=1000,arm=ARM,images=1000,rows=sum(map(len,result.values())),
   reference_slots=26,source_count=26,source_weights=ww,total_weight=46.5,
   changed_s0_images=changes,new_source=SLOT,slot_index=18,slot_weight=4,head_sha=head['sha256'],
   native_C3_preserved=True,native_Best79_preserved=True,native_C4_preserved=True,irx_slot_preserved=True,rf_slot_preserved=True,
   raw_candidate_sha256=q['candidate_sha256'],prediction_sha256=sha(out),exit_code=0))

if __name__=='__main__':
 assert os.environ['CUDA_VISIBLE_DEVICES']==''
 with threadpool_limits(limits=1):{'anchor':anchor,'treatment':treatment}[sys.argv[1]]()
