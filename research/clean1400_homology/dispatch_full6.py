"""Native FIFO / inherited GPU lease wrapper; no recovery retry or scorer."""
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

D=Path(__file__).resolve().parent
ROOT=Path.home()/'projects/mmd'
GUARD=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
STAGED=D/'deployment.json'
UNIT='mmd-clean1400-full6-20261218a'
EXPECTED_VIEWS=['f3_b2long_1024','f3_r0_1024','f3_b2long_1280','RTFull','RFFull','C4Full']

def digest(p):return sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def emit(p,d):
    with p.open('x') as f: json.dump(d,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())

def run(expected):
    start=monotonic()
    if digest(STAGED)!=expected:raise ValueError('deployment differs from queued SHA')
    s=read(STAGED); plan=read(D/'full6.json')
    p=ROOT/'runs/ops/training-queue/state.json'
    state=read(p)
    me=[a for a in state['tasks'] if a['spec']['id']=='clean1400-full6-20261218a']
    if len(me)!=1 or me[0]['status']!='running' or not me[0]['spec']['gpu']:
        raise ValueError('not running under existing authorized GPU FIFO')
    earlier=('swin-b-e10-add2-realhs-20261218a-after-sidecar','swin-lb-add2-realhs-20261218a-after-sidecar','clean1400-final6-20261218a')
    if any(not any(x['spec']['id']==item and x['status'] in
               ('done','failed','skipped','cancelled') for x in state['tasks']) for item in earlier):
        raise ValueError('approved earlier B/LB production has not finished')
    begin=float(me[0]['started'])
    import time
    remaining=plan['limits']['gpu_lock_s']-max(0,time.time()-begin)
    if remaining<90:raise ValueError('GPU hold budget already depleted before start')
    fd=int(os.environ['MMD_GPU_LOCK_FD']); info=os.fstat(fd); canonical=GUARD.stat()
    if (info.st_dev,info.st_ino)!=(canonical.st_dev,canonical.st_ino):
        raise ValueError('inherited descriptor is not the qualified GPU lock')
    # Confirm exclusivity without touching worker lease ownership or asking for another GPU.
    separate=os.open(GUARD,os.O_RDONLY)
    try:
        try:fcntl.flock(separate,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:pass
        else:raise ValueError('GPU lease is not held exclusively')
    finally: os.close(separate)
    for f,w in s['components'].items():
        if digest(D/f)!=w: raise ValueError('frozen staged component differs: '+f)
    if s['approval']!=plan['approval'] or [v[0] for v in plan['views']]!=EXPECTED_VIEWS:
        raise ValueError('wrong approval or view contract')
    if (D/'run.lock').exists():raise ValueError('one actual attempt already started; no auto retry')
    emit(D/'run.lock',dict(s,started=True))
    cutoff=monotonic()+remaining-6.0
    prop=['RuntimeMaxSec='+str(max(1,int(cutoff-monotonic()))),'CPUQuota=200%','MemoryAccounting=yes',
          'MemoryMax=8G','MemorySwapMax=0','Nice=19','IOSchedulingClass=idle','CPUAccounting=yes','TasksMax=48',
          'TimeoutStopSec=3s','KillMode=control-group']
    cmd=['systemd-run','--user','--unit='+UNIT,'--working-directory='+str(ROOT),'--wait','--quiet','--pipe','--collect']
    for a in prop:cmd+=['-p',a]
    env=['CUDA_VISIBLE_DEVICES=0','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','OMP_NUM_THREADS=1',
         'NUMEXPR_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1','PYTHONNOUSERSITE=1',
         'CLEAN1400_CPU_PREFLIGHT_SHA256='+s['components']['cpu-preflight.json'],
         'HF_HUB_OFFLINE=1','TRANSFORMERS_OFFLINE=1','HF_HUB_DISABLE_TELEMETRY=1']
    out=D/'exports'
    cmd+=['/usr/bin/env',*env,'/usr/bin/time','-v',str(ROOT/'.r45-envs/ltdetr/bin/python'),'-Bu',
          str(D/'export_full6.py'),'--export',str(out),str(cutoff)]
    rc=subprocess.run(cmd,timeout=int(remaining)-1).returncode
    wall=time.time()-begin
    ok=(rc==0 and wall<=540 and (out/'complete.json').is_file())
    terminal=dict(outcome='SEALED_SIX_BANKS' if ok else 'ENGINEERING_STOP', child_exit=rc,approval=s['approval'],
       deployment_sha256=expected,scope=plan['scope'],gpu_lock_at_receipt_seconds=wall,dispatch_wall_s=monotonic()-start,
       score_started=False,test1000_read=False)
    if ok:
        z=read(out/'complete.json')
        if [r['view'] for r in z['views']]!=EXPECTED_VIEWS:raise ValueError('terminal output incomplete')
        terminal['export_receipt_sha256']=digest(out/'complete.json')
    # Engineering stop still leaves independent terminal; native FIFO can release to other work.
    emit(D/'complete.json',terminal)
    return 0 if ok else 77

if __name__=='__main__':
    expected=sys.argv[1]
    try:rc=run(expected)
    except BaseException as e:
        if not (D/'complete.json').exists():
            emit(D/'complete.json',dict(outcome='ENGINEERING_STOP',error=repr(e),score_started=False,test1000_read=False))
        raise
    sys.exit(rc)
