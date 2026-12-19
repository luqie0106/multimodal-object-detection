"""Synthetic queue/receipt contract; never import actual production models or touch a live queue."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run

def deny(function, expected=AssertionError):
    try:function()
    except expected:return
    raise AssertionError('unsafe transition was admitted')


def test_release():
    b={'spec':{'id':run.B_ID},'status':'skipped','pid':None,'exit_code':1,'failed_stage':run.B_FAILED_STAGE}
    invalid_before={**b,'status':'failed'}
    authority={'owner_message':run.B_SKIP_OWNER,'fit_release_sha256':run.B_RELEASE_SHA,'failure':invalid_before}
    fit=dict(outcome='ENGINEERING_OR_RESOURCE_STOP',exit_code=1,epoch=20,gpu_released=True,
             gpu_after={'apps':[]},milestone_sha256=None,forward=None)
    proof=run.validate_b_release(b,fit,authority)
    assert proof['status']=='skipped_runnable_position_only' and proof['has_e20_asset'] is False
    for row in ({**b,'status':'running'}, {**b,'pid':123}, {**b,'exit_code':0},
                {**b,'spec':{'id':'not-the-owner-acknowledged-B'}}):
        deny(lambda:run.validate_b_release(row,fit,authority))
    for wrong in ({**fit,'gpu_released':False}, {**fit,'gpu_after':{'apps':[2]}},
                  {**fit,'milestone_sha256':'appeared'}, {**fit,'forward':'appeared'}):
        deny(lambda:run.validate_b_release(b,wrong,authority))
    deny(lambda:run.validate_b_release(b,fit,{**authority,'owner_message':'different'}))

    with TemporaryDirectory() as temp:
        lock=Path(temp)/'shared-test.lock';lock.touch()
        files={'fit-release.json':fit,
               'fifo-failure-preserved-before-owner-skip.json':authority}
        inactive='MainPID=0\nActiveState=inactive\n'
        live='MainPID=511\nActiveState=active\n'
        with patch.object(run,'LOCK',lock), patch.object(run,'check',side_effect=lambda x,_:x):
            with patch.object(run,'read',side_effect=lambda x:files[x.name]):
                with patch.object(run.sp,'check_output',return_value=inactive):
                    assert run.confirm_b_release(b)==proof
                    with patch.object(run.fcntl,'flock',side_effect=BlockingIOError('fixture GPU lock')):
                        deny(lambda:run.confirm_b_release(b),BlockingIOError)
                with patch.object(run.sp,'check_output',side_effect=[inactive,live]):
                    deny(lambda:run.confirm_b_release(b))

    old={'spec':{'id':run.ORIGINAL_ID},'status':'done','exit_code':0}
    spec={'id':run.ID,'binding':'exact-spec'}
    ours={'spec':spec,'status':'running','recovery_of':run.ORIGINAL_ID,'logical_slot':167,'attempt_ordinal':1}
    follower={'spec':{'id':'next-task-168'},'status':'failed'}
    follower_retry={'spec':{'id':'next-task-168-R1'},'status':'queued',
                    'recovery_of':'next-task-168','logical_slot':168,'attempt_ordinal':1}
    after_169={'spec':{'id':'next-task-169'},'status':'queued'}
    after_170={'spec':{'id':'next-task-170'},'status':'queued'}
    head=[{'spec':{'id':f'historical_{i}'},'status':'done'} for i in range(165)]
    fence=dict(approval=run.APPROVAL,order_reservation_verified=True,after_b_formal_queue_id=run.B_ID,
               recovers_exact_id=run.ORIGINAL_ID,recovery_owner=run.RECOVERY_OWNER,logical_slot=167,attempt_ordinal=1)
    run_gate=lambda rows:run.precedents(head+rows,fence,spec,release_check=lambda z:run.validate_b_release(z,fit,authority))
    proof1=run_gate([b,old,follower,after_169,after_170,follower_retry,ours])
    assert proof1['predecessor_release']==proof and proof1['physical_index']==172 and proof1['logical_slot']==167
    deny(lambda:run_gate([old,b,follower,after_169,ours]))
    deny(lambda:run_gate([b,old,follower,{**ours,'spec':{'id':run.ID}}]))
    deny(lambda:run_gate([b,old,follower,ours,{**after_169,'status':'running'}]))
    deny(lambda:run_gate([b,old,{**follower,'status':'running'},ours]))
    deny(lambda:run_gate([b,old,follower,{**ours,'logical_slot':170}]))
    deny(lambda:run_gate([b,old,follower,{**ours,'recovery_of':'different'}]))
    deny(lambda:run_gate([b,old,follower,{**ours,'attempt_ordinal':2}]))
    deny(lambda:run_gate([{**b,'status':'queued'},old,follower,ours]))

    assert run.terminal_exit({'outcome':'COMPLETE','exit_code':0,'accounting_complete':True})==0
    for d in (dict(outcome='ENGINEERING_STOP',exit_code=1,accounting_complete=True),
              dict(outcome='ENGINEERING_STOP',exit_code=0,accounting_complete=True),
              dict(outcome='COMPLETE',exit_code=0,accounting_complete=False),
              dict(outcome='RESOURCE_STOP',exit_code=70,accounting_complete=True)):
        assert run.terminal_exit(d)==1
    print("PASS: named released skipped B only; validates unresolved/foreign/active reject; actual failures stay nonzero")

if __name__=='__main__':test_release()
