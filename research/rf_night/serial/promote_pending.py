"""Operator-only atomic promotion of already-authorized unclaimed FIFO entries."""
import importlib.util
import json
from pathlib import Path
import sys

PAIR={"irx-realpair-hs-deferred-20261216a","hse-original-anchor-deferred-20261216a","rf2-full-after-irx-deferred-20261216a","rf-phase-p0-20261216a"}

def promote(q, candidate, before):
    tasks=q['tasks']
    ident=lambda t:t['spec']['id']
    running=[i for i,t in enumerate(tasks) if t['status']=='running']
    # Legacy worker has a two-lock selection/claim window if there is no
    # running item. Do not mutate a queued order in that window. With a claimed
    # running item it cannot inspect the next selection until state is released.
    if len(running)!=1:raise ValueError('No unique claimed running job; pending claim race')
    by={ident(t):i for i,t in enumerate(tasks)}
    i,j=by[candidate],by[before]
    if not running[0]<j<i:raise ValueError('Not a promotion within the waiting tail')
    for t in tasks[j:i+1]:
        if (t['status']!='queued' or t['stage']!=0 or t.get('resume') or
            t['spec'].get('authorized') is not True or ident(t) in PAIR or
            any(x in t['spec'] for x in ('depends_on','dependencies','after'))):
            raise ValueError('Crossing an unapproved, already claimed, resumed or dependency-protected task')
    prev=[ident(t) for t in tasks[j:i+1]]
    tasks.insert(j,tasks.pop(i))
    return dict(running=ident(tasks[running[0]]),old=prev,new=[ident(t) for t in tasks[j:i+1]])

if __name__=='__main__':
    assert len(sys.argv)==3,'Usage: promote_pending.py CANDIDATE BEFORE (unclaimed jobs only)'
    root=Path.home()/'projects/mmd'
    path=root/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
    spec=importlib.util.spec_from_file_location('legacy_fifo',path)
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    with legacy.state(Path(legacy.DEFAULT)) as queue:
        verdict=promote(queue,*sys.argv[1:])
    print(json.dumps(verdict,indent=2))
