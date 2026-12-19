#!/usr/bin/env python3
"""Read actual 198/specs/native; mutate virtual successor rows and scratch files only."""
import copy, tempfile, importlib.util, json, time
from pathlib import Path
path=Path.home()/'projects/mmd/runs/ops/training-queue/day-approved-follow-20261219a/follow.py'
spec=importlib.util.spec_from_file_location('noqueue_dry_only',path);f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
n=f.native(); state=f.Q/'state.json'; base=f.doc(f.pin(state,f.STATE));g=copy.deepcopy(base['tasks'][197]['release_proof'])
checks=[]
def test(k,fn):
    fn();checks.append(k)
def bad(k,fn):
    try:fn()
    except (ValueError, KeyError):checks.append(k);return
    raise AssertionError(k)
with tempfile.TemporaryDirectory(prefix='approved-chain-cold-') as t:
    f.H2=Path(t); n.write(f.H2/'native-queue-before.json',base)
    def material(id,name,label='COMPLETE',code=0,hold=False,prev=None,rank=None):
        p=f.H2/(name+'.json')
        row=dict(spec=dict(id=id,terminal_receipt=str(p),directory=str(p.parent),
            stages=[{'name':'approved','argv':['true']}]),status='done' if not code else 'failed',
            attempt_start_ns=time.time_ns(),logical_slot=168,attempt_ordinal=rank,
            pid=None,release_proof=copy.deepcopy(g),exit_code=code,run_token='f'*32)
        obj=dict(outcome=label,exit_code=code)
        if prev:obj.update(preceding=prev['spec']['id'],preceding_formal_terminal=prev['formal_terminal'])
        if name!='missing_launch':
            n.write(p,obj)
        else:
            n.write(p.parent/f"approved.attempt-{row['attempt_start_ns']}.json",
                    dict(run_token=row['run_token'],exit_code=code,argv=['true']))
        value,terminal=n.outcome.fresh(row['spec'],row['attempt_start_ns'],None)
        row.update(formal_terminal=terminal,task_outcome=n.outcome.assess(value,code))
        return row
    def scenario(i,fail=False,missing=False):
        b=copy.deepcopy(base)
        for j in range(i+1):
            a='astra-h2x-step52-e10-20261219a' if not j else f.STAGES[j-1][0]
            h='h2x-step52-e10-post-gpu-manual-hold-20261219a' if not j else f.hname(j-1)
            pred=material(a,'missing_launch' if (j==i and missing) else f'sub-{j}',
                         'ENGINEERING_STOP' if j==i and fail else 'COMPLETE',
                         1 if j==i and fail else 0,rank=29+2*j)
            gate=material(h,f'hold-{j}',prev=pred,rank=30+2*j)
            b['tasks'] += [pred,gate]
        return b
    for i in range(3):
        for failure,missing in ((False,False),(True,False),(True,True)):
            def go():
                b=scenario(i,failure,missing); w,p,h=f.route(i,b,n)
                assert len(w['tasks'])==202+2*i and w['tasks'][:len(b['tasks'])]==b['tasks']
                assert n.eligible(w)[0]['spec']['id']==f.STAGES[i][0]
                assert n.find(w,f.OLD_B)==n.find(base,f.OLD_B) and n.find(w,f.OLD_L)==n.find(base,f.OLD_L)
                assert p['outcome']==('ENGINEERING_FAILURE' if failure else 'COMPLETED')
            test(f'case{i}-order-transport-{failure}-missing-{missing}',go)
    def mut(k,v):
        b=scenario(0);b[k]=v;return f.route(0,b,n)
    bad('system pause rejects',lambda:mut('pause_policy',{'manual':True,'system':'alloc'}))
    bad('resource fence rejects',lambda:mut('release_fence',{'gpu':True}))
    bad('unauthorized running rejects',lambda:mut('paused',False))
    def see_live():
        b=scenario(0);b['tasks'][-2]['release_proof']['gpu']['compute_apps']=[['GPU-test',123]]
        return f.route(0,b,n)
    bad('actual still-owned receipt rejected',see_live)
    def stale():
        b=scenario(0);t=b['tasks'][-2]['formal_terminal'];p=Path(t['path']); n.write(p,{'outcome':'COMPLETE','unexpected':True})
        return f.route(0,b,n)
    bad('changed terminal rejected',stale)
    def wrong_state():
        b=scenario(0);n.find(b,f.OLD_B)['status']='failed';return f.route(0,b,n)
    bad('old B mark failed rejected',wrong_state)
    assert f.sha(state)==f.STATE
print(json.dumps({'outcome':'FROZEN_NATIVE_ROUTE_COLD_FIXTURE_NOT_DEPLOYMENT_OR_GPU','real_prior_queue':f.STATE,
    'native_code_hashes':f.PINS,'source_sha':f.sha(path),'no_queue_write':True,'checks':checks},indent=2))
