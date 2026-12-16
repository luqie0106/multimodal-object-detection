"""Single approved J gate in the existing persistent FIFO."""
import hashlib,importlib.util,json,os,subprocess as sp,sys,time
from pathlib import Path

ROOT=Path.cwd().resolve()
BASE=ROOT/'runs/ops/training-queue'
RUN=BASE/'rf2-irx-serial-20261216a'
JOB=ROOT/'runs/research/native-j-20261216a'
SRC=JOB/'src'
SELF=Path(__file__).resolve()
LEGACY=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
ID='native-j-20261216a'
UNIT='mmd-native-j-20261216a.service'
OWNER='Sentinel_53845883c8708191bfee69e28c69f5b7'

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def write(p,x):
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');q.replace(p)

def facts():
    ks=['LoadState','ActiveState','SubState','InvocationID','MainPID','Result','ExecMainStatus']
    z=sp.run(['systemctl','--user','show',UNIT,*[a for k in ks for a in ('-p',k)]],
             capture_output=True,text=True,timeout=6)
    return dict(x.split('=',1) for x in z.stdout.splitlines() if '=' in x)

def ended():
    x=facts()
    return x.get('LoadState')=='not-found' or x.get('ActiveState') in ('inactive','failed')

def prepared():
    assert (SRC/'SOURCE').read_text().strip()=='dbc79b094b3f2a343a623ee90a02fc01447d1112'
    assert sha(SRC/'SHA256SUMS')=='3fa8177cb7a8a99bd9c8da702b165563d47f5081bae9be0e0d298dbfd64366d9'
    for line in (SRC/'SHA256SUMS').read_text().splitlines():
        d,n=line.split();assert sha(SRC/n)==d,n
    q=ROOT/'runs/research/native-q-20261216a/complete.json'
    g=read(RUN/'q-native.gate.json')
    assert g['status']=='TERMINAL_VERIFIED' and g['receipt_sha256']==sha(q) and g['scientific_decision']=='STOP'
    assert read(q)['outcome']=='COMPLETE'

def append():
    prepared()
    spc=importlib.util.spec_from_file_location('legacy_fifo',LEGACY)
    old=importlib.util.module_from_spec(spc);spc.loader.exec_module(old)
    assert Path(old.DEFAULT)==BASE
    assert ended() and not (JOB/'attempt.marker').exists()
    args=['/usr/bin/python3','-Bu',str(SELF),'execute']
    item=dict(id=ID,directory=str(RUN/'j-native-fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              stages=[dict(name='gate',argv=args,resume_argv=args)],
              env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
    old.validate(item)
    rec=dict(spec=item,status='queued',stage=0,added=time.time())
    with old.state(BASE) as q:
        assert not q['paused']
        rows={z['spec']['id']:z['status'] for z in q['tasks']}
        assert rows.get('native-q-20261216a')=='done'
        assert ID not in rows
        assert not any(rows.get(k) in ('queued','running') for k in
                       ('rf2-full-after-irx-deferred-20261216a','ecdet-dense-a700-20261216a'))
        q['tasks'].append(rec)
    write(RUN/'j-native-queue-receipt.json',dict(approval=OWNER,entry=rec,source='dbc79b094b3f2a343a623ee90a02fc01447d1112',
                                                unchanged_existing_rows=True))
    print('QUEUED '+ID,flush=True)

def execute():
    dst=RUN/'j-native.gate.json'
    launched=False
    if dst.exists():
        print(dst.read_text());return
    try:
        with (RUN/'j-native.invoked').open('x') as f:f.write(str(time.time())+'\n')
        prepared()
        assert ended() and not (JOB/'attempt.marker').exists()
        cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
             '--property=Type=exec','--property=RuntimeMaxSec=2880','--property=MemoryMax=8G',
             '--property=MemorySwapMax=0','--property=Nice=19','--property=IOSchedulingClass=idle',
             '--property=CPUQuota=200%','--property=CPUAffinity=2-5','--property=UMask=0077',
             '--property=TasksMax=40','--property=KillMode=control-group','--property=TimeoutStopSec=3','--property=Restart=no',
             '--property=StandardOutput=append:'+str(JOB/'service.log'),
             '--property=StandardError=append:'+str(JOB/'service.log'),
             '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1',
             '--setenv=PYTHONDONTWRITEBYTECODE=1','/usr/bin/python3',str(SRC/'j_run.py')]
        begun=time.time();launched=True
        rc=sp.run(cmd,timeout=2900).returncode
        state=facts()
        write(RUN/'j-native.child.json',dict(begun=begun,ended=time.time(),exit_code=rc,unit_status=state,approval=OWNER))
        complete=JOB/'complete.json'
        assert ended() and complete.stat().st_mtime>=begun
        r=read(complete)
        if rc or r['status']!='success' or r['outcome']!='COMPLETE':
            write(dst,dict(status='ENGINEERING_STOP',receipt_sha256=sha(complete),retry=False,unsafe=False,exit_code=rc,
                           error=r.get('error')))
        else:
            write(dst,dict(status='TERMINAL_VERIFIED',receipt_sha256=sha(complete),scientific_decision=r['academic_decision']))
    except Exception as e:
        unsafe=launched and not ended()
        write(dst,dict(status='BLOCKED_OR_ENGINEERING_STOP',error=repr(e),retry=False,unsafe=unsafe))
        if unsafe:
            raise RuntimeError('J child still running; no following computation') from e
    finally:
        if dst.exists():print(dst.read_text(),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['append']:append()
    elif sys.argv[1:]==['execute']:execute()
    else:raise SystemExit('append or execute required')
