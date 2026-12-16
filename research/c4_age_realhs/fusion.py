"""P13-swap3 Real anchor and synchronous C4 weight-4 source and native bypass change."""
import collections,os,resource,sys
from pathlib import Path

import joblib
from threadpoolctl import threadpool_limits

from sealed import (ROOT,RUN,SOURCE,LEFT,SLOT,E100,E120,BETA,sha,atomic,input_record)
sys.path.insert(0,str(ROOT))
from research.r45_production import produce as P
from research.r44_production.common import cases,RECIPE
from r38_round8_production_contracts import checked,read
from r38_r39_evaluate import unpack
from r9_cpu.d2_rt_duplicates_lib import nms
from r24_data import write_predictions
from e05_competition_eval import Box,valid_box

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
 r=load_bank(full/'RFFull',fr['RFFull']['candidate_sha256'],stems)
 swapped={s:[*base[s][:14],nms(r[s],.7),*base[s][15:]] for s in stems}
 assert all(len(v)==20 for v in swapped.values())
 P._S.update(native={**native,'C4':d},ww=weights,prepared=swapped,r45=extra,jobs={})
 ss=[*weights,*case['additions'].values(),4,4,2];assert len(ss)==26 and sum(ss)==46.5 and ss[22]==4 and ss[25]==2
 return stems,extra,model,job,head,ss


def anchor():
 h=read(RUN/'anchor.json');assert h['anchor_exact'] and h['anchor_sha256']==LEFT['zip_sha'] and h['images']==1000
 stems,extra,model,job,head,ww=ingress()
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
        anchor_sha=q['zip_sha'],head=head,source_slots=26,slot_index=22,slot='C4Full',old_c4_checkpoint=plan['full_ema_checkpoint_sha256']['C4Full'],irx_slot_index=25,total=46.5,exit_code=0))


def treatment():
 proof=read(RUN/'anchor_fusion.json')
 assert proof['original_s0_exact_images']==1000 and proof['anchor_sha']==LEFT['zip_sha']
 assert proof['old_s0_sha']==LEFT['s0_sha'] and proof['slot_index']==22 and read(RUN/'anchor.json')['anchor_exact']
 rep=read(RUN/'age_export.json'); plan_age=read(RUN/'age_preflight.json')
 assert rep['checkpoint_sha256']==[E100,E120] and rep['beta']==BETA
 assert rep['images']==1000 and rep['forward_calls']==1000 and rep['exit_code']==0
 assert rep['labels_read'] is False and rep['bn_recalibration'] is False and rep['detector_training'] is False
 assert rep['preflight_sha']==sha(RUN/'age_preflight.json')
 assert read(RUN/'age_export_admission.json')['passed']
 stems,extra,model,job,head,ww=ingress()
 assert proof['weights']==ww and proof['head']==head and set(stems)==set(plan_age['images'])
 old=unpack(read(checked(ROOT/LEFT['s0'],LEFT['s0_sha'])))
 age=load_bank(RUN,rep['candidate_sha256'],stems)
 assert sum(map(len,age.values()))==rep['rows'] and all(len(r)<=300 and all(map(valid_box,r)) for r in age.values())
 old_irx=input_record(LEFT)
 irx=load_bank(ROOT/old_irx['detector'],old_irx['candidate_sha256'],stems)
 assert sum(map(len,irx.values()))==299997
 extra['IRX-real']=shape(irx,stems)
 del irx
 # This is the single array the original production predict() uses for BOTH
 # C4's weight-4 WBF slot (class NMS70) and C4's native bypass (class NMS90).
 P._S['native']['C4']=age
 assert P._S['native']['C4'] is age and case['c4_nms']==.7
 aa=[*job['r45'],['IRX-real',2]]
 P._S['jobs'][SLOT]=(case,aa,job['tau'],model)
 counts=collections.Counter()
 result={}
 for j,s in enumerate(stems,1):
  st,row=P.predict((s,SLOT))
  assert st==s
  counts['final_s0_images_changed']+=int(row!=old[s])
  result[s]=row
  if j%250==0: print('AGE_TREATMENT_FUSED',j,flush=True)
 assert len(result)==1000 and all(len(r)<=100 and all(map(valid_box,r)) for r in result.values())
 assert counts['final_s0_images_changed']>0
 out=RUN/'age_production_s0.json.gz';write_predictions(out,result)
 atomic(RUN/'fusion.json',dict(original_s0_exact_images=1000,rows=sum(map(len,result.values())),images=1000,
       old_source='C4Full120',old_c4_checkpoint=proof['old_c4_checkpoint'],new_source='C4-AGE_train1400',
       direct_slot_index=22,direct_slot_weight=4,direct_c4_nms=.7,native_c4_nms=.9,native_c4_weight_numerator=4,
       same_candidate_bank_for_direct_and_side=True,source_count=26,total_weight=46.5,
       source_weights=ww,native_Best79_preserved=True,irx_slot_preserved=True,head_sha=head['sha256'],
       native_input_sha=rep['candidate_sha256'],production_counts=dict(counts),
       prediction_sha256=sha(out),exit_code=0,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))


if __name__=='__main__':
 assert os.environ['CUDA_VISIBLE_DEVICES']==''
 with threadpool_limits(limits=1):{'anchor':anchor,'treatment':treatment}[sys.argv[1]]()
