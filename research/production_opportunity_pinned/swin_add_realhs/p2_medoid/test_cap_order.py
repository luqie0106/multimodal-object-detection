"""A fixture for the real native ordering format, not an actual GPU or FIFO launch."""
import copy
from cap_order import (validate_cap_order, SCOPE, NEW_APPROVAL, E7_PLAN, PRIOR_ID,
                       PRIOR_HASHES, PREDECESSOR_WINDOW, C4_ID)

ID='p2-medoid-lb-realhs-20261218a-after-sam-cap-recovery'
H='c'*64
S=dict(id=ID,authorization=NEW_APPROVAL,gpu=False)
T=dict(scope=SCOPE,new_owner_approval=NEW_APPROVAL,historical_explicit_production_owner_approval='Sentinel_54ebf6c2abb48191bde0ebb992a572d5',
       previous_terminal_sha256=PRIOR_HASHES['complete.json'],e7_production_plan_sha256=E7_PLAN,
       gpu_total_s=900,logical_slot=168,attempt_ordinal=13)
def test():
    rows=[dict(spec=dict(id=str(i)),status='done') for i in range(1,184)]
    rows[169].update(spec=dict(id=C4_ID),status='queued')
    rows[174].update(spec=dict(id='astra-codetr-b50-e20-rolling-20261219a'),status='queued')
    for i,name,j in PREDECESSOR_WINDOW:
        extra=dict(status='done',exit_code=0,formal_terminal=dict(kind='fresh'))
        if i==177:
            extra.update(status='failed',exit_code=1,task_outcome='ENGINEERING_FAILURE',
                         formal_terminal=dict(kind='fresh',sha256=PRIOR_HASHES['complete.json']))
        rows[i-1].update(spec=dict(id=name),logical_slot=168,attempt_ordinal=j,release_proof=dict(safe=True),**extra)
    rows.append(dict(spec=S,status='running',pid=100,run_token='t',logical_slot=168,attempt_ordinal=13,
                     medoid_cap_authority_sha256=H,e7_owner_plan=E7_PLAN,recovers_medoid_dispatch_id=PRIOR_ID))
    q=dict(tasks=rows,paused=False,pause_policy=dict(system=None),release_fence=dict(id=ID,token='t',gpu=False,pgid=100))
    assert validate_cap_order(q,S,T,H,'t',100)['rank']==[168,13]
    for pos,key,val in [(177,'release_proof',dict(safe=False)),(180,'status','running'),(182,'status','queued'),
                        (184,'pid',101),(184,'medoid_cap_authority_sha256','bad'),(175,'status','failed'),
                        (178,'formal_terminal',dict(kind='stale'))]:
        changed=copy.deepcopy(q)
        changed['tasks'][pos-1][key]=val
        try:validate_cap_order(changed,S,T,H,'t',100)
        except ValueError:pass
        else:raise AssertionError(('failed open',pos,key))
    later=copy.deepcopy(q)
    later['tasks'][-1]['attempt_ordinal']=15
    t=dict(T,attempt_ordinal=15)
    try:validate_cap_order(later,S,t,H,'t',100)
    except ValueError:pass
    else:raise AssertionError('accepted rank 15 with unexecuted C4')
    later['tasks'][169].update(status='done',logical_slot=168,attempt_ordinal=13,release_proof=dict(safe=True))
    assert validate_cap_order(later,S,t,H,'t',100)['rank']==[168,15]
    print('CAP_ORDER PASS incl 8 fail-closed fixtures')
if __name__=='__main__':test()
