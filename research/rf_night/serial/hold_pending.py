"""Park the two only authorized pending long trains in the original FIFO state.

The legacy worker is untouched: it only reads state['tasks'], while the
whole queued records remain unchanged in state['task_holds']. Neither this
command nor reboot grants authority to release the hold.
"""
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

TARGETS=('rf2-full-after-irx-deferred-20261216a','ecdet-dense-a700-20261216a')
REASON='Sentinel_e370b046b054819190bfbfef18fabd51'
DIRECT='irx-realpair-hs-deferred-20261216a'
ROOT=Path.home()/'projects/mmd'
LEGACY=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'

def sig(row):
    return hashlib.sha256(json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def park(q, stamp):
    before=q['tasks']; active=[t for t in before if t['status']=='running']
    assert not q['paused'] and len(active)==1, 'Need a unique claimed task to avoid legacy idle claim race'
    assert active[0]['spec']['id']==DIRECT and (active[0].get('pid') or 0)>0, 'IRX is not the specifically observed claimed wrapper'
    ids=[t['spec']['id'] for t in before]
    assert len(ids)==len(set(ids)) and set(TARGETS)<=set(ids), 'Pending target identity'
    prior=q.get('task_holds',{})
    assert isinstance(prior,dict) and not set(TARGETS)&prior.keys()
    indexes=[ids.index(i) for i in TARGETS]
    assert ids.index(DIRECT)<min(indexes) and indexes==sorted(indexes)
    slots={}
    for k in indexes:
        row=before[k];ident=ids[k]
        assert row['status']=='queued' and row['stage']==0 and row['spec']['authorized'] is True
        assert not row.get('resume') and not row.get('pid') and not row.get('started')
        slots[ident]=dict(record=row,record_sha256=sig(row),index=k,previous=ids[k-1],
                          next=ids[k+1] if k+1<len(ids) else None,held_utc=stamp,authorization=REASON,
                          release_only_on_explicit_owner='今日收工')
    q['task_holds']=prior|slots
    q['tasks']=[t for t in before if t['spec']['id'] not in TARGETS]
    return dict(held={k:{v:d[v] for v in ('record_sha256','index','previous','next','held_utc','authorization','release_only_on_explicit_owner')} for k,d in slots.items()},
                still_runnable=[(t['spec']['id'],t['status'],t.get('pid')) for t in q['tasks'] if t['status'] not in ('done','skipped','cancelled')],
                legacy_worker_changed=False,paused=q['paused'])

def reservations(q):
    """Non-executable stubs preserve legacy add's ID/directory uniqueness."""
    slots=q['task_holds']; before=q['tasks']
    active=[t for t in before if t['status']=='running']
    assert not q['paused'] and len(active)==1 and active[0]['spec']['id']==DIRECT
    assert (active[0].get('pid') or 0)>0
    new=[]
    for ident in TARGETS:
        x=slots[ident];r=x['record']
        assert sig(r)==x['record_sha256'] and x['authorization']==REASON
        assert r['status']=='queued' and r['stage']==0 and r['spec']['id']==ident
        assert all(v['spec']['id']!=ident and v['spec']['directory']!=r['spec']['directory'] for v in before)
        stub=dict(spec=dict(id=ident,directory=r['spec']['directory'],authorized=False),
                  status='cancelled',stage=0,reservation='task-hold-id-folder-only',
                  runnable=False,record_sha256=x['record_sha256'],actual_status='held')
        new.append((x['index'],stub))
    rebuilt=before.copy()
    for idx,stub in sorted(new):rebuilt.insert(idx,stub)
    q['tasks']=rebuilt
    return dict(reservations=[v['spec']['id'] for i,v in sorted(new)],
                originals_preserved=True, runnable_argv=False,paused=q['paused'])

if __name__=='__main__':
    assert sys.argv[1:] in ([],['--reserve-held-ids'])
    mod=importlib.util.spec_from_file_location('legacy_fifo',LEGACY)
    legacy=importlib.util.module_from_spec(mod);mod.loader.exec_module(legacy)
    root=Path(legacy.DEFAULT)
    assert root==ROOT/'runs/ops/training-queue'
    receipt=root/'rf2-irx-serial-20261216a'/('long-train-reservations.json' if sys.argv[1:] else 'long-trains-held.json')
    assert not receipt.exists()
    with legacy.state(root) as q:
        info=reservations(q) if sys.argv[1:] else park(q,datetime.now(timezone.utc).isoformat())
    check=json.loads((root/'state.json').read_text())
    assert all(sig(check['task_holds'][k]['record'])==check['task_holds'][k]['record_sha256'] for k in TARGETS)
    if sys.argv[1:]:
        assert all(next(t for t in check['tasks'] if t['spec']['id']==k)['runnable'] is False for k in TARGETS)
    else:
        assert all(k not in [t['spec']['id'] for t in check['tasks']] for k in TARGETS)
    legacy.write(receipt,info)
    print(json.dumps(info,indent=2,ensure_ascii=False))
