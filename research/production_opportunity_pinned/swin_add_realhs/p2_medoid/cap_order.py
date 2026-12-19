"""Read-only admission for one exact Medoid GPU budget extension after the short lane."""
from pathlib import Path

from cap_recovery import PRIOR_ID, NEW_APPROVAL, PRIOR_HASHES, CAP, check_prior
from order_admission import E7_PLAN, canonical, logical_keys, req, TERMINAL
from sealed import ROOT, read, check

SCOPE='ONE_MEDOID_R4_SAM_CAP_RESUME'
AFTER_MEDOID_HOLD='e7-approved-batch-hold-after-medoid-20261219a'
PREDECESSOR_WINDOW=((177,PRIOR_ID,5),(178,AFTER_MEDOID_HOLD,6),
                    (173,'clean1400-crop-verifier-20261219a',7),(179,'e7-visual-short-batch-owner-hold-20261219a-section-1',8),
                    (180,'clean1400-edge320-20261219a',9),(181,'e7-visual-short-batch-owner-hold-20261219a-section-2',10),
                    (182,'clean1400-image-presence-20261219a',11),(183,'e7-visual-short-batch-owner-hold-20261219a-section-3',12))
EXPANSION=900
CONTROL='control.lock'
C4_ID='c4-e25-e50-history-20261218a'
RELEASE_R16=ROOT/'runs/ops/training-queue/e7-r16-monitor-guard-20261219a/r16-release-proof.json'
RELEASE_R16_SHA='649e335f528497285368a8f46f01eafcdd94423e7d87dbbf148de490c376189e'
TERMINAL_SHORT={'done','failed','skipped','cancelled','interrupted'}
TICKET_KEYS=('scope','new_owner_approval','historical_explicit_production_owner_approval','previous_terminal_sha256',
             'e7_production_plan_sha256','gpu_total_s','logical_slot','attempt_ordinal')


def authority(t):
    req(set(t)==set(TICKET_KEYS),'extension authority schema')
    req(t==dict(scope=SCOPE,new_owner_approval=NEW_APPROVAL,historical_explicit_production_owner_approval='Sentinel_54ebf6c2abb48191bde0ebb992a572d5',
                previous_terminal_sha256=PRIOR_HASHES['complete.json'],e7_production_plan_sha256=E7_PLAN,
                gpu_total_s=EXPANSION,logical_slot=168,attempt_ordinal=t.get('attempt_ordinal'))
        and type(t['attempt_ordinal']) is int and t['attempt_ordinal'] in (13,15),'exact E7 approved capacity-only same-job recovery')
    return t


def validate_cap_order(q,spec,t,h,token,pid):
    t=authority(t);ident=spec['id']
    req(q.get('paused') is False and q.get('pause_policy',{}).get('system') is None,
        'worker was not explicitly activated for the authorised bounded prefix')
    rows=q['tasks'];ids=[r['spec']['id'] for r in rows];keys=logical_keys(rows)
    req(len(set(ids))==len(ids) and len(set(keys))==len(keys),'duplicate FIFO identity or rank')
    req(ids.count(ident)==1 and ids.index(ident)>=183 and spec['authorization']==NEW_APPROVAL,
        'this exact recovery must be appended after preserved history')
    f=q.get('release_fence') or {}; own=rows[ids.index(ident)]
    req([r['spec']['id'] for r in rows if r['status']=='running']==[ident],
        'a different task is still running')
    req(own['spec']==spec and (own.get('logical_slot'),own.get('attempt_ordinal'))==(168,t['attempt_ordinal'])
        and own.get('medoid_cap_authority_sha256')==h and own.get('e7_owner_plan')==E7_PLAN
        and own.get('recovers_medoid_dispatch_id')==PRIOR_ID and 'recovery_of' not in own,
        'not the sole reviewed scoped-cap dispatch')
    req(bool(token) and token==own.get('run_token')==f.get('token') and f.get('id')==ident and f.get('gpu') is False
        and own.get('pid')==f.get('pgid')==pid,'unverified native dispatcher fence')
    for physical,name,rank in PREDECESSOR_WINDOW:
        r=rows[physical-1];valid=r.get('formal_terminal',{})
        req(r['spec']['id']==name and (r.get('logical_slot'),r.get('attempt_ordinal'))==(168,rank),
            'preserved short/production history differs at #'+str(physical))
        req(r['status'] in TERMINAL_SHORT and r.get('pid') is None and r.get('release_proof',{}).get('safe') is True,
            'short/production predecessor not safely released: '+name)
        if name==PRIOR_ID:
            req(r['status']=='failed' and r.get('exit_code')==1 and r.get('task_outcome')=='ENGINEERING_FAILURE'
                and valid.get('kind')=='fresh' and valid.get('sha256')==PRIOR_HASHES['complete.json'],
                'old capacity stop is not the verified #177 historical terminal')
        if 'hold' in name:
            req(r['status']=='done' and r.get('exit_code')==0 and valid.get('kind')=='fresh',
                'original approved administrative hold did not execute')
    if t['attempt_ordinal']==15:
        r=rows[169]
        req(r['spec']['id']==C4_ID and keys[169]==(168,13) and r['status'] in TERMINAL_SHORT
            and r.get('pid') is None and r.get('release_proof',{}).get('safe') is True,'rank15 requires real C4 terminal/release')
    view=[r for _,r in sorted(zip(keys,rows),key=lambda x:x[0])]
    req(all(r['status'] in TERMINAL for r in view[:view.index(own)]),'active or queued predecessor')
    req(rows[174]['spec']['id']=='astra-codetr-b50-e20-rolling-20261219a'
        and keys[174]>(168,t['attempt_ordinal']) and rows[174]['status']=='queued',
        'old long B must not be selected or released in this scoped batch')
    return dict(verified_actual_native_fence=True,rank=list(keys[ids.index(ident)]),physical_index=ids.index(ident)+1,
                previous_failed_dispatch=PRIOR_ID,previous_terminal_sha256=PRIOR_HASHES['complete.json'],
                operator_authority_sha256=h,remaining_gpu_s=CAP)
