"""Fail-closed host commitment of the actual serial GPU owner, no queue writes."""
import fcntl
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import os
import time

G=1<<30
BOLD='astra-codetr-b50-e20-20261218a'
BNEW='astra-codetr-b50-e20-rolling-20261219a'
LID='astra-codino-l-e24-continue-20261218a-order-r1'
LBASE='astra-codino-l-e24-continue-20261218a'
WATCHER3='mmd-astra-l-e10-boundary-stop-20261219a-v3.service'
WATCHER3_SHA='790d71306c192599d95f22cc389fd4360ab18e10743d2a221cb28a5d1cbecca8'
RELEASE='d37a6d94042fe36ed4f20e60e9e5cf29888ab1c2c7817206ff0d8a56fc293799'
INFRA={'mmd-training-queue.service','mmd-cpu-sidecar-guard-20261217a.service',
       'mmd-astra-l-e10-boundary-stop-20261219a-v2.service','mmd-astra-l-e10-boundary-stop-20261219a.service',WATCHER3}
PERMITTED={
    BOLD:r'mmd-astra-codetr-b50-e20-(fit|export)\.service',
    BNEW:r'mmd-b-e20-roll-20261219-(fit|forward|prior|milestone|native-score)\.service',
    **{i:rf'mmd-{i}-e[0-9]{{1,2}}-(a[0-9]+-[a-f0-9]{{12}}|publish|export)\.service' for i in (LBASE,LID)},
}


def view(s):
    running=[r for r in s['tasks'] if r['status']=='running']
    if len(running)>1:
        raise ValueError('ambiguous actual FIFO owner')
    r=running[0] if running else None
    f=s.get('release_fence')
    if r:
        k=r['spec']['id']
        if (not f or f.get('id')!=k or f.get('token')!=r.get('run_token') or not r.get('run_token')
            or not isinstance(r.get('pid'),int) or r['pid']<2 or f.get('pgid')!=r['pid']):
            raise ValueError('current FIFO dispatch not yet bound to one worker invocation')
        return k,r['spec'].get('gpu') is True,r['run_token'],r['stage']
    if f:
        raise ValueError('unresolved shared queue resource release')
    if not s['paused'] and any(t['status']=='queued' for t in s['tasks']):
        raise ValueError('undispatched queue work can become active during CPU admission')
    return None,False,None,None


def reserve_tail(owner,units,peers,apps,lease_held,unit_info,pid_cgroup):
    k,gpu,_,_=owner
    active=set(units)
    ws={n for n in active if n.startswith('mmd-') and n not in INFRA and n not in peers}
    if ws and (k not in PERMITTED or any(not re.fullmatch(PERMITTED[k],n) for n in ws)):
        raise ValueError('active workload has no trusted current FIFO/service attribution: '+str(sorted(ws)))
    if gpu and (not ws or not lease_held):
        raise ValueError('GPU dispatch starting or changing stages without bound live service')
    if lease_held and not gpu:
        raise ValueError('non-FIFO or unknown active GPU lease')
    cgroups={}; rows={}
    for unit in sorted(ws):
        inv,cg,pid,_=units[unit]
        if not re.fullmatch('[a-f0-9]{32}',inv) or not cg or not pid.isdigit() or int(pid)<2:
            raise ValueError('systemd has not materialized actual cgroup and invocation')
        live=unit_info(unit,inv,cg,int(pid))
        if live['cap']<=0 or live['resident']<0 or (cg in cgroups and cgroups[cg]!=live):
            raise ValueError('invalid or inconsistent live commitment')
        cgroups[cg]=live
        rows[unit]=dict(invocation=inv,cgroup=cg,resident=live['resident'],cap=live['cap'])
    for _,p in apps:
        group=pid_cgroup(p)
        if not any(group==cg or group.startswith(cg+'/') for cg in cgroups):
            raise ValueError('actual GPU PID is outside attributed cgroup')
    return sum(max(0,d['cap']-d['resident']) for d in cgroups.values()),rows


def current(root,guard,h):
    state=root/'runs/ops/training-queue/state.json'
    read=lambda p:json.loads(p.read_bytes())
    owner=view(read(state))
    path=root/'runs/ops/training-queue/deploy-fault-isolation-20261219/release.py'
    if sha256(path.read_bytes()).hexdigest()!=RELEASE:
        raise ValueError('runtime release inventory changed; requires review')
    src=importlib.util.spec_from_file_location('pinned_fifo_release',path)
    r=importlib.util.module_from_spec(src);src.loader.exec_module(r)
    with (root/'runs/ops/mmd-next-stage-20261209.gpu.lock').open('rb') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:held=True
        else:
            held=False;fcntl.flock(lock,fcntl.LOCK_UN)
    peers=read(guard/'state.json')['units']
    if set(h['jobs'])!=set(peers):
        raise ValueError('CPU reservations changed while collecting real host state')
    def cg_of(pid):
        return next(x[3:] for x in (Path('/proc')/str(pid)/'cgroup').read_text().splitlines() if x.startswith('0::'))
    def observed(unit,inv,cg,pid):
        x=dict(s.split('=',1) for s in r.command('systemctl','--user','show',unit,
              '--property=ControlGroup,InvocationID,MainPID,ActiveState').splitlines())
        if (x['ControlGroup'],x['InvocationID'],x['MainPID'],x['ActiveState'])!=(cg,inv,str(pid),'active') or cg_of(pid)!=cg:
            raise ValueError('live owner/cgroup changed during host probe')
        p=Path('/sys/fs/cgroup')/cg.lstrip('/')
        return dict(cap=int((p/'memory.max').read_text()),resident=int((p/'memory.current').read_text()))
    snapshot=r.units()
    gpu,units=reserve_tail(owner,snapshot,peers,r.gpu_snapshot()['compute_apps'],held,observed,cg_of)
    if WATCHER3 in snapshot and WATCHER3 not in peers:
        inv,cg,pid,_=snapshot[WATCHER3]
        monitor=root/'runs/ops/training-queue/l-e10-boundary-stop-20261219a-v3/e10_boundary_watch_v3.py'
        if sha256(monitor.read_bytes()).hexdigest()!=WATCHER3_SHA or int(pid)<2:
            raise ValueError('unverified current queue boundary-watcher')
        proc=Path('/proc')/pid
        if os.fsencode(monitor) not in (proc/'cmdline').read_bytes().split(b'\0') or b'CUDA_VISIBLE_DEVICES=' not in (proc/'environ').read_bytes().split(b'\0'):
            raise ValueError('queue boundary-watcher identity changed')
        actual=observed(WATCHER3,inv,cg,int(pid))
        if actual['cap']>256*(1<<20):
            raise ValueError('queue boundary-watcher memory envelope changed')
        gpu+=max(0,actual['cap']-actual['resident'])
        units[WATCHER3]=dict(invocation=inv,cgroup=cg,**actual)

    if view(read(state))!=owner:
        raise ValueError('FIFO switched owner while sampling')
    now=time.time()
    tail=0
    for n,p in peers.items():
        job=h['jobs'][n]
        if job.get('ActiveState') in ('active','activating'):
            if 'memory' not in job:
                raise ValueError('active CPU reservation not yet verifiable')
            if job.get('cuda_hidden') is not True or job['ControlGroup'] in {v['cgroup'] for v in units.values()}:
                raise ValueError('shared CPU reservation has unresolved CUDA/cgroup identity')
            tail+=max(0,p['memory_ceiling']-job['memory'])
        elif now-p['reserved_at']<120:
            tail+=p['memory_ceiling']
    return dict(task_id=owner[0],stage=owner[3],gpu_committed_remainder=gpu,peer_committed_remainder=tail,
                attributed_units=units)
