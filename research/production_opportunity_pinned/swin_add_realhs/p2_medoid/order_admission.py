"""Purposefully narrow new Medoid dispatch authority. Never edits FIFO or starts work."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time

E7_PLAN='a1ce71d61c5a4f57b98289ba486e64cdd10c7ee1109c0dd46109002f748499e7'
E7_L='astra-codino-l-e24-continue-20261218a-order-r1'
E7_HOLD='e7-priority-production-manual-hold-20261219a'
R16='r16-lb-realhs-20261218a'
R16_COMPLETED='d9a6ff24e93fdfe0c7a957346725c7c0100d96359c5e524637e99d1b6667d54d'
R16_SYSTEMD='8d8d1c2a15d7151a1a40318605d69a5ddc54de91ace024ba22deaae78aac2d49'
R16_FALSE_OBSERVATION='fbed85807bde661a1b1c56bb5e8bdf69a03a9e49d59440ec00fa72fd6884d9dd'
R16_NATIVE_DRAINED='e3baf686799196eeebf09f4cc8cda09d4bdff1ae37458a1d112fe538d88154b1'
FIX_SCOPE='ONE_EXPLICIT_MEDOID_R3_E7_LOGICAL_ORDER_REPAIR'
FORBIDDEN_PAST={
 'Sentinel_54ebf6c2abb48191bde0ebb992a572d5', # baseline authorization before known failures
 'Sentinel_2c1ad6a8b63081918d6d3309501a269e', # earlier skipped #166 adaptation
 'Sentinel_47898b6db79c8191aedd2854f9e226e9', # earlier integer JSON recovery
 'Sentinel_a7afd230bc088191aec7b4c6220ae4ea', # first E8/E7 prefix request
 'Sentinel_bdab2ecef9708191bbb35d6c3a712ad2', # E7 stop, not rerun
 'Sentinel_fac5fdf260d481919f3226718f0dd5a9', # monitor existing cycle
 'Sentinel_ae641c65b6408191987b8fbfe8dcc89b', # code repair and audit only
}
HARD_STAMP=('scope','new_owner_approval','e7_production_plan_sha256','failed_dispatch_complete_sha256','logical_slot','attempt_ordinal')
TERMINAL=('done','failed','skipped','cancelled','blocked','interrupted')


def req(ok,message):
    if not ok:raise ValueError(message)


def authority(value,failed_digest):
    req(set(value)==set(HARD_STAMP),'new operator-pinned authority schema')
    req(value['scope']==FIX_SCOPE and value['e7_production_plan_sha256']==E7_PLAN
        and value['failed_dispatch_complete_sha256']==failed_digest,'must bind exact original E7 authorization and actual last failure')
    x=value['new_owner_approval']
    req(isinstance(x,str) and re.fullmatch('Sentinel_[0-9a-f]{32}',x) and x not in FORBIDDEN_PAST,
        'fresh explicit approval for this distinct attempt, not old recovery/monitoring')
    j=value['attempt_ordinal']
    req(type(value['logical_slot']) is int and value['logical_slot']==168 and type(j) is int and j>=5,
        'expected explicitly authorized E7 logical slot, later than closed first production prefix')
    return value


def logical_keys(q):
    return [(r.get('logical_slot',i),r.get('attempt_ordinal',0)) for i,r in enumerate(q,1)]


def canonical(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def r16_exact_independent_release(row,state):
    """Original probe kept false; native established the later real drain."""
    a=row.get('release_proof',{});later=state.get('last_recovered_release',{})
    term=row.get('formal_terminal',{})
    return (row['status']=='interrupted' and row.get('task_outcome')=='RESOURCE_RELEASE_UNVERIFIED'
            and row.get('exit_code')==0 and a.get('safe') is False
            and canonical(a)==R16_FALSE_OBSERVATION and later.get('safe') is True
            and canonical(later)==R16_NATIVE_DRAINED and term.get('kind')=='fresh'
            and term.get('sha256')==R16_COMPLETED)


def validate_order(state, own_spec, ticket, ticket_sha, env_token, dispatch_pid,
                   *,ident, old_id, r1_id, failed_id, failed_digest):
    """Read-only actual worker logic; allow this *new* distinct row exactly once."""
    t=authority(ticket,failed_digest)
    req(state.get('paused') is False and state.get('pause_policy',{}).get('system') is None,
        'native FIFO is still owner/system paused')
    rows=state['tasks'];ids=[r['spec']['id'] for r in rows];keys=logical_keys(rows)
    req(len(set(ids))==len(ids) and len(set(keys))==len(keys),'duplicate FIFO identity or effective key')
    req(ids[166]==old_id and ids[170]==r1_id and ids[173]==failed_id,'preserve all original Medoid positions')
    req([r['spec']['id'] for r in rows if r['status']=='running']==[ident],'must be the sole genuinely running new row')
    req(ids.index(ident)>=176,'new retry must be physically appended after preserved production hold')
    own=rows[ids.index(ident)]
    f=state.get('release_fence') or {}
    req(own['spec']==own_spec and own_spec['id']==ident and own_spec['authorization']==t['new_owner_approval'],
        'new native row does not match the reviewed spec/authority')
    req(own.get('logical_slot')==t['logical_slot'] and own.get('attempt_ordinal')==t['attempt_ordinal']
        and own.get('medoid_order_authority_sha256')==ticket_sha and own.get('e7_owner_plan')==E7_PLAN
        and own.get('recovers_medoid_dispatch_id')==failed_id and 'recovery_of' not in own,
        'current row is not the specifically admitted post-prefix E7 recovery')
    req(bool(env_token) and env_token==own.get('run_token')==f.get('token')
        and f.get('id')==ident and f.get('gpu') is False and own.get('pid')==f.get('pgid')==dispatch_pid,
        'native launched-process token and PID fence do not match')
    p=rows[170];failed=rows[173]
    req(p['status'] in ('failed','skipped') and p.get('exit_code')==1 and
        (p.get('logical_slot'),p.get('attempt_ordinal'),p.get('recovery_of'))==(167,1,old_id),
        'first historical failed recovery changed')
    req((failed.get('logical_slot'),failed.get('attempt_ordinal'),failed.get('e7_owner_plan'))==(168,2,E7_PLAN)
        and failed['status']=='failed' and failed.get('exit_code')==1 and failed.get('task_outcome')=='ENGINEERING_FAILURE'
        and failed.get('release_proof',{}).get('safe') is True and failed.get('formal_terminal',{}).get('kind')=='fresh'
        and failed['formal_terminal']['sha256']==failed_digest,'last reviewed early order failure was not actually terminal and drained')
    bounds=(E7_L,failed_id,R16,E7_HOLD)
    for name,j in zip(bounds,(1,2,3,4)):
        req(name in ids,'missing actual approved E7 prefix dependency '+name)
        r=rows[ids.index(name)]
        req((r.get('logical_slot'),r.get('attempt_ordinal'))==(168,j) and r['status'] in TERMINAL
            and r.get('pid') is None and (r.get('release_proof',{}).get('safe') is True
             or (name==R16 and r16_exact_independent_release(r,state))), 'unreleased E7 predecessor '+name)
        req(name not in (R16,E7_HOLD) or r.get('e7_owner_plan')==E7_PLAN,'earlier production prefix has wrong authorization metadata')
        req(name!=E7_HOLD or (r['status']=='done' and r.get('formal_terminal',{}).get('kind')=='fresh'),
            'did not reach the actual administrative hold')
    view=[r for _,r in sorted(zip(keys,rows),key=lambda pair:pair[0])]
    earlier=view[:view.index(own)]
    req(all(r['status'] in TERMINAL for r in earlier),'effective native order still has an unfinished predecessor')
    return dict(e7_approval_plan_sha256=E7_PLAN,operator_authority_sha256=ticket_sha,rank=[t['logical_slot'],t['attempt_ordinal']],
                physical_index=ids.index(ident)+1,previous_failed_dispatch=failed_id,verified_actual_native_fence=True,
                r16_retrospective_native_drain=r16_exact_independent_release(rows[ids.index(R16)],state))


def running_state(path, ident, *, timeout=1.5):
    """Original worker records PID after Popen; wait for its one legitimate race."""
    run_token=os.environ.get('MMD_QUEUE_RUN_TOKEN')
    req(bool(run_token),'no native workflow launch token')
    limit=time.monotonic()+timeout
    while True:
        state=json.loads(path.read_bytes())
        rows=[x for x in state['tasks'] if x['spec']['id']==ident and x['status']=='running']
        req(len(rows)==1 and rows[0].get('run_token')==run_token,'operator cannot run recovery outside exact queued claim')
        f=state.get('release_fence') or {}
        req(f.get('id')==ident and f.get('token')==run_token,'missing own native active fence')
        if rows[0].get('pid')==f.get('pgid')==os.getpid():
            return state,run_token
        req(rows[0].get('pid') is None and f.get('pgid') is None and time.monotonic()<limit,
            'native launch PID not verified')
        time.sleep(.025)
