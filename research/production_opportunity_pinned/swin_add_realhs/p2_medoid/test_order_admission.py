"""Native shape replay; all process claims/receipts are pure or temporary fixtures."""
import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from order_admission import (E7_PLAN,E7_L,R16,E7_HOLD,FIX_SCOPE,authority,validate_order,running_state,
                             canonical,R16_COMPLETED,R16_FALSE_OBSERVATION,R16_NATIVE_DRAINED)

FIRST='p2-medoid-lb-realhs-20261218a'
FIRST_RECOVERY=FIRST+'-after-b-release'
FAILED=FIRST+'-after-json-recovery'
ID=FIRST+'-after-e7-order-repair'
FAILED_SHA='30dc2028dc7ab45292efc6cd7f6e4b82304c3de7d417fe333076266d530b564d'
AUTH='Sentinel_'+'a'*32
AUTH_SHA='a'*64
TOKEN='b'*32
PID=42


def ticket():
    return dict(scope=FIX_SCOPE,new_owner_approval=AUTH,e7_production_plan_sha256=E7_PLAN,
                failed_dispatch_complete_sha256=FAILED_SHA,logical_slot=168,attempt_ordinal=5)


def row(ident,status='done',**kw):
    return dict(spec=dict(id=ident),status=status,**kw)


def fixture():
    q=[row('old-'+str(i)) for i in range(1,176)]
    q[166]=row(FIRST)
    q[170]=row(FIRST_RECOVERY,'failed',exit_code=1,logical_slot=167,attempt_ordinal=1,recovery_of=FIRST)
    q[171]=row(E7_L,'failed',logical_slot=168,attempt_ordinal=1,release_proof={'safe':True})
    q[168]=row(R16,'done',logical_slot=168,attempt_ordinal=3,e7_owner_plan=E7_PLAN,release_proof={'safe':True})
    q[169]=row('old-c4','queued')
    q[172]=row('old-crop','queued')
    r2=row(FAILED,'failed',logical_slot=168,attempt_ordinal=2,exit_code=1,task_outcome='ENGINEERING_FAILURE',
           e7_owner_plan=E7_PLAN,release_proof={'safe':True},formal_terminal=dict(kind='fresh',sha256=FAILED_SHA))
    # Reproduce original first failure: queue had legally promoted the old
    # unclaimed row to 168/2; its old local gate forbade *any* logical key.
    assert not all(k not in r2 for k in ('recovery_of','logical_slot','attempt_ordinal'))
    q[173]=r2
    q[174]=row('old-B','queued')
    q.append(row(E7_HOLD,'done',logical_slot=168,attempt_ordinal=4,e7_owner_plan=E7_PLAN,release_proof={'safe':True},
                  formal_terminal={'kind':'fresh'}))
    spec=dict(id=ID,authorization=AUTH,gpu=False)
    q.append(dict(spec=spec,status='running',logical_slot=168,attempt_ordinal=5,
                  medoid_order_authority_sha256=AUTH_SHA,recovers_medoid_dispatch_id=FAILED,e7_owner_plan=E7_PLAN,
                  pid=PID,run_token=TOKEN))
    s=dict(paused=False,pause_policy={'manual':False,'system':None},tasks=q,release_fence=dict(id=ID,gpu=False,pgid=PID,token=TOKEN))
    return s,spec


def validate(s,spec,t,*,tok=TOKEN,pid=PID):
    return validate_order(s,spec,t,AUTH_SHA,tok,pid,ident=ID,old_id=FIRST,r1_id=FIRST_RECOVERY,
                          failed_id=FAILED,failed_digest=FAILED_SHA)


def rejected(fn,needle):
    try:fn()
    except ValueError as ex:assert needle in str(ex),(needle,str(ex))
    else:raise AssertionError('incorrect admission: '+needle)


def main():
    s,spec=fixture();t=ticket()
    assert validate(s,spec,t)['rank']==[168,5]
    # Reconstruct the exact passive native observer reprobe and show the
    # archival interrupted row remains unchanged; stale/mutated observations
    # cannot stand in for this one integration exception.
    z=copy.deepcopy(s)
    gpu={'devices_mib':{'GPU-a22b79e3-50e7-83ef-d560-d4635084a652':12},'compute_apps':[]}
    before={'safe':False,'new_or_changed_populated_services':{'tx-monitor.service':['d571ea95bb2243f1b65aa18967200a51',
           '/user.slice/user-1000.slice/user@1000.service/app.slice/tx-monitor.service','938534','0']},
           'proved_cuda_hidden_cpu_tails':{},'gpu':gpu}
    recovered={'safe':True,'new_or_changed_populated_services':{},'proved_cuda_hidden_cpu_tails':{},'gpu':gpu}
    assert canonical(before)==R16_FALSE_OBSERVATION and canonical(recovered)==R16_NATIVE_DRAINED
    z['tasks'][168].update(status='interrupted',task_outcome='RESOURCE_RELEASE_UNVERIFIED',exit_code=0,
          formal_terminal={'kind':'fresh','sha256':R16_COMPLETED},release_proof=before)
    z['last_recovered_release']=recovered
    assert validate(z,spec,t)['r16_retrospective_native_drain']
    z['last_recovered_release']={}
    rejected(lambda:validate(z,spec,t),'unreleased E7 predecessor')

    rejected(lambda:validate(s,spec,tok='different',t=t),'token and PID')
    rejected(lambda:validate(s,spec,t,pid=500),'token and PID')
    rejected(lambda:validate(s,spec,dict(t,logical_slot=169)),'explicitly authorized E7 logical slot')
    rejected(lambda:authority(dict(t,new_owner_approval='Sentinel_ae641c65b6408191987b8fbfe8dcc89b'),FAILED_SHA),'fresh explicit')
    for field,value,needle in (
        ('e7_owner_plan','fake','specifically admitted'),
        ('medoid_order_authority_sha256','missing','specifically admitted'),
        ('attempt_ordinal',6,'specifically admitted'),
        ('recovers_medoid_dispatch_id',FIRST,'specifically admitted')):
        z=copy.deepcopy(s);z['tasks'][-1][field]=value
        rejected(lambda:validate(z,spec,t),needle)
    z=copy.deepcopy(s);z['tasks'][173]['release_proof']['safe']=False
    rejected(lambda:validate(z,spec,t),'last reviewed early order failure')
    z=copy.deepcopy(s);z['tasks'][168]['status']='queued'
    rejected(lambda:validate(z,spec,t),'unreleased E7 predecessor')
    z=copy.deepcopy(s);z['tasks'][175]['formal_terminal']['kind']='stale'
    rejected(lambda:validate(z,spec,t),'actual administrative hold')
    z=copy.deepcopy(s);z['tasks'][169]['logical_slot']=162
    z['tasks'][169]['attempt_ordinal']=9
    rejected(lambda:validate(z,spec,t),'unfinished predecessor')
    z=copy.deepcopy(s);z['tasks'][-1]['recovery_of']=FAILED
    rejected(lambda:validate(z,spec,t),'specifically admitted')
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/'state.json'
        empty=copy.deepcopy(s);empty['tasks'][-1]['pid']=None;empty['release_fence']['pgid']=None
        path.write_text(json.dumps(empty))
        def worker_commits(_):path.write_text(json.dumps(s))
        with patch.dict(os.environ,{'MMD_QUEUE_RUN_TOKEN':TOKEN}),patch('order_admission.os.getpid',return_value=PID),patch('order_admission.time.sleep',side_effect=worker_commits):
            final,token=running_state(path,ID)
            assert final==s and token==TOKEN
    print('PASS: reproduce loose old E7 incompatibility; permit only the newly authorized bound row and native PID fence; refuse stale releases, wrong scope, pending work and prior approvals')


if __name__=='__main__':main()
