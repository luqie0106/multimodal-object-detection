"""Task-only first-update priority boundary on the existing native R5 append lock."""
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

from admission import checked_read, put

TERMINAL={'done','failed','interrupted','cancelled','skipped','blocked'}


def holding_record(q,r):
    ident=r['spec']['id']
    x=q.get('task_holds',{}).get(ident)
    if not x:
        return False
    canon=json.dumps(r,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
    return bool(x.get('scope')=='PARK_EXISTING_UNSTARTED_ROW' and r.get('status')=='queued'
                and r.get('stage')==0 and not r.get('pid') and not r.get('started') and not r.get('resume')
                and hashlib.sha256(canon).hexdigest()==x.get('record_sha256')
                and re.fullmatch(r'Sentinel_[0-9a-f]{32}',x.get('authorization','')))


def pending_high_priority(q, task_id):
    rows=q['tasks']
    parked={r['spec']['id'] for r in rows if holding_record(q,r)}
    changed=True
    while changed:
        prev=len(parked)
        for r in rows:
            s=r['spec']
            refs=set(s.get('after',()))|{a['task_id'] for a in s.get('requires_artifacts',())}
            if refs & parked and r['status'] not in TERMINAL:
                parked.add(s['id'])
        changed=len(parked)>prev
    return [r['spec']['id'] for r in rows if r['spec']['id'] not in (parked|{task_id})
            and r['status'] not in TERMINAL and r['spec'].get('gpu',True) is not False]


def check_initial(queue_root, task_id, attempt_token, zero_paths, decision_path):
    """Call once immediately before first real optimizer.step of an unupdated formal attempt.

    The outer runner already checks native GPU custody; this function binds it to
    the active R5 task row and its release fence. It never elects a peer or edits R5.
    The native append serialization boundary is the committed decision file.
    """
    root=Path(queue_root)
    proof_path=Path(decision_path)
    if not re.fullmatch(r'[a-f0-9]{32}',attempt_token):
        raise ValueError('wrong native R5 token ABI')
    if not zero_paths:
        raise ValueError('no proven zero-update footprint set')
    with (root/'control.lock').open('rb') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        raw=checked_read(root/'state.json')
        q=json.loads(raw)
        fence=q.get('release_fence') or {}
        own=[r for r in q['tasks'] if r['spec']['id']==task_id]
        if (len(own)!=1 or own[0].get('status')!='running' or own[0].get('run_token')!=attempt_token or
            own[0].get('pid')!=os.getpid() or fence.get('id')!=task_id or fence.get('token')!=attempt_token or
            fence.get('pgid')!=os.getpid() or fence.get('gpu') is not True):
            raise ValueError('R5 attempt/fence identity changed at first-update boundary')
        if proof_path.exists() or any(os.path.lexists(p) for p in zero_paths):
            raise ValueError('zero-update boundary not new or already committed')
        pending=pending_high_priority(q,task_id)
        if q.get('paused'):
            pending=['native_queue_pause',*pending]
        proof=dict(schema='N3_R5_FIRST_UPDATE_BOUNDARY_V1',task_id=task_id,run_token=attempt_token,
                   prior_successful_updates=0,runner_pid=os.getpid(),
                   before_native_state_sha256=hashlib.sha256(raw).hexdigest(),
                   priority_pending=pending,decision='DEFER' if pending else 'START')
        put(proof_path,proof)
        return proof
