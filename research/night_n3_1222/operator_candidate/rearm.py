"""Verify explicit priority defer; never turns generic failure into a new run."""
from pathlib import Path
import re

from admission import checked_read,digest,pin
from decision import parse

NATIVE_GPU_LOCK='/home/luqie/projects/mmd/runs/ops/mmd-next-stage-20261209.gpu.lock'


def verify_zero_defer(q, row, group_id, lane_base, phase):
    s=row['spec']; t=s['id']
    ix=re.fullmatch(re.escape(lane_base)+r'(?:-r([0-9]{2}))?',t)
    if ix is None or phase not in ('a','b') or group_id!='dot-night-1222-n3-reppoints-'+phase:
        raise ValueError('dispatch group mismatch')
    if q.get('release_fence') or q.get('paused'):
        raise ValueError('native fence/pause not cleared')
    if (row.get('status')!='failed' or row.get('task_outcome')!='ENGINEERING_FAILURE'
        or row.get('exit_code')!=76 or row.get('stage')!=0 or row.get('pid') or row.get('resume')):
        raise ValueError('not an explicit zero-update native defer')
    p=row.get('release_proof') or {}
    lock=p.get('kernel_gpu_lock') or {}
    if (p.get('safe') is not True or lock.get('safe') is not True
        or lock.get('kernel_reacquired_after_prior_handle_closed') is not True):
        raise ValueError('native did not safely release the original GPU lease')
    directory=Path(s['directory']); attempt=directory.parent
    if directory.name!='train' or attempt.name!='attempt-r'+(ix.group(1) or '00'):
        raise ValueError('attempt path does not correspond to exact dispatch index')
    zero_paths=(directory/'fit-rolling.json',attempt/'first-update-committed.json',attempt/'steps.jsonl')
    if any(x.exists() or x.is_symlink() for x in zero_paths):
        raise ValueError('zero-update filesystem evidence not proven')
    m=row.get('formal_terminal') or {}
    tp=Path(s['terminal_receipt'])
    if str(tp)!=m.get('path') or m.get('kind')!='fresh' or not tp.is_absolute():
        raise ValueError('native terminal not fresh and exact')
    x=pin(tp,m['sha256'])
    token=row.get('run_token')
    if (x.get('outcome')!='ENGINEERING_STOP' or x.get('reason')!='N3_ZERO_UPDATE_PRIORITY_DEFER'
        or x.get('task_id')!=t or x.get('native_task_id')!=t or x.get('group_id')!=group_id or x.get('phase')!=phase
        or x.get('run_token')!=token or type(x.get('actual_successful_updates')) is not int
        or x['actual_successful_updates']!=0 or x.get('no_native_export') is not True):
        raise ValueError('not exact defer/no export')
    bpath=attempt/'first-update-boundary.json'
    b=pin(bpath,x['priority_decision_sha256'])
    if (b.get('schema')!='N3_R5_FIRST_UPDATE_BOUNDARY_V1' or b.get('task_id')!=t
        or b.get('run_token')!=token or type(b.get('prior_successful_updates')) is not int
        or b['prior_successful_updates']!=0 or b.get('decision')!='DEFER'
        or not isinstance(b.get('priority_pending'),list) or not b['priority_pending']):
        raise ValueError('actual before-first-update defer not established')
    stages=s['stages']
    r=parse(checked_read(directory/(stages[0]['name']+'.result.json')))
    if r.get('run_token')!=token or r.get('exit_code')!=76:
        raise ValueError('native failed stage journal does not certify deferral')
    return dict(previous_dispatch_id=t,previous_native_terminal_sha256=m['sha256'],
                previous_first_boundary_sha256=x['priority_decision_sha256'],
                production_blocker_ids=b['priority_pending'])


def next_dispatch(q, group_id, lane_base, phase, specs_by_id):
    """Choose native row identity or return a fail-closed WAIT/HOLD; does not enqueue."""
    from priority import pending_high_priority
    rx=re.compile(re.escape(lane_base)+r'(?:-r([0-9]{2}))?\Z')
    attempts=[]
    for r in q['tasks']:
        task_id=r['spec']['id']
        m=rx.fullmatch(task_id)
        if not m:continue
        index=int(m.group(1) or '0')
        canonical=lane_base if index==0 else lane_base+f'-r{index:02d}'
        if task_id!=canonical or not (m.group(1) is None or index>0):
            raise ValueError('noncanonical dispatch index')
        if r['spec']!=specs_by_id.get(task_id):
            raise ValueError('native same ID not the known pinned spec')
        attempts.append((index,r))
    if [i for i,r in attempts]!=list(range(len(attempts))):
        raise ValueError('duplicate, skipped, or reordered dispatch identity')
    if not attempts:
        if q.get('release_fence') or q.get('paused') or pending_high_priority(q,lane_base):
            return {'status':'WAIT_PRIORITY'}
        return {'status':'NOMINATE_INITIAL','task_id':lane_base,'attempt_index':0}
    index,latest=attempts[-1]; tid=latest['spec']['id']
    if any(r.get('status')=='done' and r.get('task_outcome')=='COMPLETED' for _,r in attempts[:-1]):
        raise ValueError('another attempt followed a successful group')
    if latest.get('status') in ('queued','running'):
        return {'status':'ADOPT_ACTIVE','task_id':tid,'attempt_index':index}
    if latest.get('status')=='done' and latest.get('task_outcome')=='COMPLETED':
        return {'status':'VERIFY_COMPLETED_NO_RETRAIN','task_id':tid,'attempt_index':index}
    if q.get('release_fence') or q.get('paused') or pending_high_priority(q,tid):
        return {'status':'WAIT_PRIORITY'}
    try:
        prior=verify_zero_defer(q,latest,group_id,lane_base,phase)
    except (OSError,ValueError,TypeError,KeyError):
        return {'status':'HOLD_UNPROVEN_DEFER','task_id':tid,'attempt_index':index}
    next_index=index+1
    if next_index>99:
        return {'status':'HOLD_DISPATCH_INDEX_EXHAUSTED'}
    return dict(status='NOMINATE_REARM',task_id=lane_base+f'-r{next_index:02d}',attempt_index=next_index,**prior)
