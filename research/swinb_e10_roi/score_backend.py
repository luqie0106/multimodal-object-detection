"""One reviewed score-only runtime boundary, using the already real E05 importer."""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time
from bridge import E10_SHA,digest,require

ROOT=Path.home()/'projects/mmd'
RUN=ROOT/'runs/research'
E4=RUN/'e4-independent-set-20261219a-r2/source'
E4_MODULES={'e4_assets.py':'4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff',
            'run_e4.py':'6d7e7ecac60810522002686570825e44965b96cb8447665f2362073a3bca1ac1'}
LOCK=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'
Q=ROOT/'runs/ops/training-queue/state.json'
LIMITS={'B_HYBRID':(1800,2400,4<<30,1<<30),'FROZEN_ROI_VISUAL_BC':(2100,2640,4<<30,1<<30)}

def read(f):
    return json.loads(Path(f).read_bytes())

def trusted(p,h):
    p=Path(p)
    require(len(h)==64 and digest(p)==h,'unsealed stage input '+str(p))
    return p

def approval(path,pin,phase):
    p=read(trusted(path,pin))
    auth=p['authorization']
    require(len(auth)==41 and auth.startswith('Sentinel_') and p['phase']==phase and
            p['endpoint']==E10_SHA and p['score_only'] is True and p['resources']==list(LIMITS[phase]),
            'No executable CPU research without a separately reviewed new permit')
    require(p['core'] in ((6,) if phase=='B_HYBRID' else (5,6)) and os.sched_getaffinity(0)=={p['core']} and
            os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.environ.get('INVOCATION_ID') and
            Path.cwd()==ROOT and resource.getrlimit(resource.RLIMIT_CPU)[0]<=LIMITS[phase][0],
            'actual guarded systemd CPU-only stage')
    here=Path(__file__).resolve().parent
    files=p['reviewed_source_sha256']
    needed={'bridge.py','score_backend.py','entry.py','historical.py'}
    needed.update({'pool_replay.py'} if phase=='B_HYBRID' else {'visual_replay.py','visual_scores.py','visual.py'})
    require(set(files)==needed,'guarded scorer source allowlist')
    for n,h in files.items():trusted(here/n,h)
    return p

def released(p,bank):
    outer=read(trusted(p['native_gpu_terminal'],p['native_gpu_terminal_sha256']))
    # Outer release is independently pinned and names this exact inner sealed bank.
    # Do not synthesize this receipt; native future GPU launcher must actually produce it.
    inner=trusted(bank/'sealed-h600.json',p['bank_sha256'])
    t=read(Q)
    found=[r for r in t['tasks'] if r['spec']['id']==p['gpu_task_id'] and r['spec']['authorization']==p['authorization']]
    require(len(found)==1 and found[0]['status']=='done' and found[0]['spec']['terminal_receipt']==p['native_gpu_terminal']
         and outer['outcome']=='COMPLETE' and outer['native_status']==0 and outer['safe_release'] is True and
         outer['gpu_bank_sha256']==p['bank_sha256'] and (outer['service']['ActiveState'],outer['service']['MainPID'],
         outer['service']['ControlPID'])==('inactive','0','0'),'authentic discharged GPU stage required')
    require(not t.get('release_fence') and not any(r['status']=='running' for r in t['tasks']),
            'CPU sidecar cannot seize an active compute window')
    b=read(inner)
    require(b['scope']==p['phase'] and b['endpoint']==E10_SHA and b['images']==600 and
         b['h600_labels_read'] is False and b['test1000'] is False and len(b['sha256_by_stem'])==600,
         'wrong actual frozen candidate bank')
    return b

def metered(out,phase):
    C,W,M,D=LIMITS[phase]
    cg=next(s.split('::',1)[1] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/cg.lstrip('/')
    require(int((cg/'memory.max').read_text())==M and (cg/'memory.swap.max').read_text().strip()=='0',
            'requires real RAM/no-swap cgroup')
    start=time.monotonic()
    def meter():
        q=read(Q)
        require(not q.get('release_fence') and not any(r['status']=='running' for r in q['tasks']),
                'new compute fence, yield CPU stage only')
        t=dict(z.split() for z in (cg/'cpu.stat').read_text().splitlines())
        z=dict(cpu=int(t['usage_usec'])/1e6,wall=time.monotonic()-start,
            memory=int((cg/'memory.peak').read_text()),swap=int((cg/'memory.swap.peak').read_text()),
            disk=sum(f.stat().st_size for f in out.iterdir() if f.is_file()) if out.exists() else 0)
        require(z['cpu']+3<C and z['wall']+5<W and z['memory']<=M and not z['swap'] and z['disk']<=D,
                'real CPU / wall / memory / swap / disk bound')
        return z
    return meter

def backend():
    # The previously independently reviewed exact TX E4 E05 import, not an
    # approximate scorer or WBF loader. Do not import candidate payloads here.
    for n,h in E4_MODULES.items():trusted(E4/n,h)
    sys.path[:0]=[str(E4),str(ROOT)]
    import e4_assets as A
    import run_e4 as legacy
    require(Path(A.__file__).resolve()==E4/'e4_assets.py' and Path(legacy.__file__).resolve()==E4/'run_e4.py',
            'no substituted evaluator closure')
    for k in ('e05_competition_eval.py','postproc_eval.py','r38_r39_evaluate.py'):
        trusted(ROOT/k,legacy.PINS[ROOT/k])
    for k in ('assess.py','decode.py'):
        p=legacy.AP/k;trusted(p,legacy.PINS[p])
    for p,h in legacy.PINS.items():
        if p.suffix=='.py' and not p.is_relative_to(ROOT/'runs/research/ecdet-x-context-wbf-bypass-20261219a'):
            trusted(p,h)
    return A,legacy

def guarded(path,pin,phase,impl):
    p=approval(path,pin,phase)
    base=Path(p['gpu_bank']).resolve(strict=True);out=Path(p['score_output']).resolve()
    require(base.is_relative_to(RUN) and out.is_relative_to(RUN) and not out.exists() and out.parent.exists(),
            'same isolated project, unique sidecar')
    with LOCK.open('r+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        seal=released(p,base)
        guard=metered(out,phase)
        guard()
        return impl(ROOT,base,out,guard,p['bank_sha256'],permit=p,seal=seal)
