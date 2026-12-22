"""CPU-only end-to-end fixture. Real deployed R5 append CLI, private state, synthetic terminals.

No live queue state (including its copy) is touched, and no worker, CUDA, model, or evaluator runs.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from admission import checked_read,digest,enroll,put
from autoplan import derive
from flow import next_action
from test_decision import fixture,B
from upstream import CONTRACT,SOFT_WINDOW,GROUPS

D=Path(sys.argv[1])
SOURCE=sys.argv[2]
STEP=sys.argv[3]
S=D/'native'/'state.json'
POL=D/'plan-immutable.json'
Q=[sys.executable,SOURCE,'--root',str(S.parent)]

def qread():return json.loads(S.read_text())

def spec_file(task, extra=None):
    f=D/(task+'.json')
    spec=dict(id=task,directory=str(D/task/'work'),cwd=str(D),gpu=True,authorized=True,
              terminal_receipt=str(D/task/'gpu.json'),
              stages=[dict(name='native-dont-execute',argv=['/bin/false'])])
    f.parent.mkdir(exist_ok=True)
    if extra:spec.update(extra)
    put(f,spec)
    return f,spec,digest(checked_read(f))

def synthetic_upstream():
    D.mkdir(mode=0o700,exist_ok=True)
    S.parent.mkdir(mode=0o700); put(S,dict(paused=False,tasks=[]))
    refs={}
    for g,arms in GROUPS.items():
        refs[g]={'arms':{}}
        for arm in arms:
            family='n1-freeanchor' if g.startswith('N1') else 'n2'
            task='fixture-priority-'+g+'-'+arm
            sf,sp,sh=spec_file(task)
            subprocess.run([*Q,'add',str(sf)],check=True,stdout=subprocess.DEVNULL)
            (D/task).mkdir()
            native=Path(sp['terminal_receipt'])
            put(native,dict(outcome='COMPLETE',native_export_sha256='a1'*32))
            q=qread()
            q['tasks'][-1].update(status='done',stage=1,exit_code=0,task_outcome='COMPLETED',pid=None,
                       formal_terminal=dict(kind='fresh',path=str(native),sha256=digest(checked_read(native))),
                       release_proof=dict(safe=True,kernel_gpu_lock=dict(safe=True,kernel_reacquired_after_prior_handle_closed=True)))
            put(S,q)
            before=D/task/'before-labels.json'
            put(before,dict(fixture='official format',inputs_blind=True,queue_terminal_sha256=digest(checked_read(native)),pin='a1'*32))
            asset={}
            for n in ('P13E2-scores.npz','P2E2-scores.npz'):
                k=D/task/n; k.write_bytes(('SYNTHETIC '+n).encode()); asset[n]=digest(checked_read(k))
            score=D/task/'complete.json'
            put(score,dict(outcome='COMPLETE_NIGHT_H600_E05_EXACT_ARM',arm=arm,family=family,gpu=False,
                     h600_gt=4028,h600_images=600,official_12class=True,added_stream_weight=2,
                     queue_terminal_sha256=digest(checked_read(native)),export_sha256='a1'*32,
                     seal=digest(checked_read(before)),score_assets=asset,results=dict(P13E2={},P2E2={},native_single={})))
            refs[g]['arms'][arm]=dict(spec_path=str(sf),spec_sha256=sh,task_id=task,family=family,score_path=str(score))
    put(POL,dict(schema='N3_R5_UPSTREAM_ARTIFACT_POLICY_V1',contract_commit=CONTRACT,schedule_authority=SOFT_WINDOW,groups=refs))
    return refs

def launch(k,cut=False):
    D.joinpath('automation').mkdir(exist_ok=True)
    p,sp,h=spec_file(k)
    nominated=dict(schema='N3_R5_GROUP_ADMISSION_V1',status='ADMITTED_R5',
                   task_id=k,prepared_spec_path=str(p),prepared_spec_sha256=h,
                   fixture_only=True)
    return enroll(state_path=S,spec_path=p,spec_sha=h,state_dir=D/'automation',verified=nominated,
                  native_q=Q,check_priority=lambda _:None,after_add_hook=(lambda:os._exit(77)) if cut else None)

def prepared():
    z=derive(qread(),json.loads(POL.read_text()),{})
    return {k:v['status'] for k,v in z.items()}

def score_matrix(state):
    a=dict(state,a_gpu='COMPLETE_VERIFIED',a_score='COMPLETE_VERIFIED')
    c=a|{'analysis_receipt':fixture(0,-.002)}
    assert next_action(c)=='CLOSE_A_SKIP_B_SCIENCE'
    assert next_action(a)=='WAIT_RESULTS'
    assert next_action(a|{'analysis_receipt':fixture(0,0,0,1)})=='WAIT_ATTRIBUTION'
    assert next_action(a|{'analysis_receipt':fixture(.01,0),'budget_b':dict(B,remaining_seconds=1)})=='WAIT_WHOLE_GROUP_BUDGET'
    assert next_action(a|{'analysis_receipt':fixture(0,0,1),'b_smoke':'COMPLETE_VERIFIED'})=='NOMINATE_B_GPU'

def main():
    if STEP=='initialize':
        refs=synthetic_upstream()
        hold=Path(refs['N2b']['arms']['T']['score_path'])
        saved=hold.with_name('restored-later.json')
        hold.rename(saved)
        state=dict(a_smoke='COMPLETE_VERIFIED',production_due=False,no_native_fence=True,
                   cpu_admission_a=True,cpu_admission_b=True,cpu_resources=True,budget_a=B,budget_b=B)
        assert next_action(state|{'upstream':prepared()})=='WAIT_PRIORITY_PLAN'
        saved.rename(hold)
        # No upstream status was entered or changed. Restored authentic-schema artifact alone closes the plan.
        ready=prepared()
        assert all(x=='SCORED_COMPLETE' for x in ready.values())
        state['upstream']=ready
        assert next_action(state)=='NOMINATE_A_GPU'
        assert launch('fixture-n3-a')=='ACCEPTED_NATIVE'
        score_matrix(state)
        put(D/'matrix-ready.json',state)
        print('upstream auto-compute + native A append + exact O/C branch matrix passed')
    elif STEP=='cut':
        assert D.joinpath('matrix-ready.json').exists()
        launch('fixture-n3-b',cut=True)
        raise AssertionError('cut failed')
    elif STEP=='recover':
        assert launch('fixture-n3-b')=='ADOPTED_EXISTING'
        assert launch('fixture-n3-b')=='ADOPTED_EXISTING'
        q=qread()
        assert sum(r['spec']['id']=='fixture-n3-b' for r in q['tasks'])==1
        state=json.loads((D/'matrix-ready.json').read_text())
        assert next_action(dict(state,b_gpu='COMPLETE_VERIFIED',b_score='COMPLETE_VERIFIED'))=='CLOSE_COMPLETE'
        print('real service restart adopted one native B row; synthetic CPU closure reached')
    else:
        raise ValueError('unknown test step')
main()
