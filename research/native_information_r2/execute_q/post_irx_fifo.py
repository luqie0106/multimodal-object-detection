"""Two approved short children added to the original disk FIFO, not a scheduler."""
import hashlib, importlib.util, json, os, subprocess as sp, sys, time
from pathlib import Path

ROOT=Path.cwd().resolve()
QUEUE=ROOT/'runs/ops/training-queue'
RUN=QUEUE/'rf2-irx-serial-20261216a'
SRC=Path(__file__).resolve()
LEGACY=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
IRX=ROOT/'runs/production/irx-realpair-hs-20261216a'
IRX_ID='irx-realpair-hs-continuation-20261216a'
RR=ROOT/'runs/research'
TASK={
 'p0-recovery': dict(id='rf-phase-p0-recovery-20261216a',unit='mmd-rf-phase-p0-recovery-20261216a.service',
    source='eadb930d9f3429f9649a50847ae6460c536c244b',
    sha='349c1894a1328b3f20d7bbd61890af92b64c581bc15ee6b334b2b7850c537e3e',
    manifest='a9a276eaf90f9e40b447bdcb3d3097bdb9329f9301d456776eacf91a83c26765',entry='recover.py',
    seconds=1194,ap='2',quota='100%'),
 'q-native': dict(id='native-q-20261216a',unit='mmd-native-q-20261216a.service',
    source='5c7f9bb298b5e5a95aff8507235d28047e31f2d9',
    sha='f61d3b3fe8814a691ebc4bd99cd59fdbfdbd018df11f3ebadef6e5b28708bcfe',
    manifest='bc4c92c5d03dc2d389f37abe2ab06a4570dd650b6e12b6660a353962f0d65909',entry='run.py',
    seconds=1500,ap='2-3',quota='200%')
}


def read(p): return json.loads(p.read_text())


def write(p,v):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
    temp.replace(p)


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def facts(unit):
    cmd=['systemctl','--user','show',unit]
    for k in ('LoadState','ActiveState','SubState','InvocationID','MainPID','Result','ExecMainStatus'):cmd+=['-p',k]
    return dict(l.split('=',1) for l in sp.run(cmd,text=True,capture_output=True,timeout=5).stdout.splitlines() if '=' in l)


def ended(unit):
    x=facts(unit)
    return x.get('ActiveState') in ('inactive','failed') or x.get('LoadState')=='not-found'


def prepared(v):
    src=RR/v['id']/'src-v2'
    assert sha(src/v['entry'])==v['sha'] and sha(src/'SHA256SUMS')==v['manifest']
    assert (src/'SOURCE').read_text().strip()==v['source']
    return src


def append():
    spec=importlib.util.spec_from_file_location('legacy_fifo',LEGACY)
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    assert Path(legacy.DEFAULT)==QUEUE
    rows=[]
    for k,v in TASK.items():
        prepared(v)
        assert not (RR/v['id']/'attempt.marker').exists() and ended(v['unit'])
        args=['/usr/bin/python3','-Bu',str(SRC),'execute',k]
        item=dict(id=v['id'],directory=str(RUN/(k+'-fifo')),cwd=str(ROOT),gpu=False,authorized=True,
                  stages=[dict(name='gate',argv=args,resume_argv=args)],
                  env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        legacy.validate(item)
        rows.append(dict(spec=item,status='queued',stage=0,added=time.time()))
    with legacy.state(QUEUE) as q:
        assert not q['paused']
        old={x['spec']['id']:x for x in q['tasks']}
        assert IRX_ID in old and old[IRX_ID]['status'] in ('queued','running','done')
        assert not ({z['spec']['id'] for z in rows}&old.keys())
        if old[IRX_ID]['status']=='done':
            assert read(RUN/'irx.continuation.gate.json')['status']=='IRX_VERIFIED','IRX failed, not appending dependents'
        q['tasks'].extend(rows)
    write(RUN/'post-irx-short-queue-receipt.json',dict(after=IRX_ID,queue_entries=rows,existing_tasks_untouched=True))
    print((RUN/'post-irx-short-queue-receipt.json').read_text())


def execute(k):
    v=TASK[k]
    dst=RUN/(k+'.gate.json')
    unit=v['unit']; job=RR/v['id']
    child=False
    if dst.exists():
        print(dst.read_text());return
    try:
        with (RUN/(k+'.invoked')).open('x') as f:f.write(str(time.time())+'\n')
        actual=IRX/'complete.json'
        irx=read(actual)
        gate=read(RUN/'irx.continuation.gate.json')
        assert gate['status']=='IRX_VERIFIED' and gate['receipt_sha256']==sha(actual)
        assert irx['status']=='complete' and irx['exit_code']==0 and irx['gpu_lock_released'] is True
        assert ended('mmd-irx-realpair-hs-resume-20261216a.service')
        if k=='q-native':
            dep=RR/TASK['p0-recovery']['id']/'complete.json'
            complete=read(dep)
            gated=read(RUN/'p0-recovery.gate.json')
            assert gated['status']=='TERMINAL_VERIFIED' and gated['receipt_sha256']==sha(dep)
            assert complete['status']=='success' and complete['outcome']=='COMPLETE' and ended(TASK['p0-recovery']['unit'])
        src=prepared(v)
        assert ended(unit) and not (job/'attempt.marker').exists()
        cmd=['systemd-run','--user','--wait','--unit='+unit,'--working-directory='+str(ROOT),
           '--property=Type=exec','--property=RuntimeMaxSec='+str(v['seconds']),'--property=MemoryMax=6G',
           '--property=MemorySwapMax=0','--property=Nice=19','--property=IOSchedulingClass=idle',
           '--property=CPUQuota='+v['quota'],'--property=CPUAffinity='+v['ap'],'--property=UMask=0077',
           '--property=TasksMax=40','--property=KillMode=control-group','--property=TimeoutStopSec=3','--property=Restart=no',
           '--property=StandardOutput=append:'+str(job/'service.log'),'--property=StandardError=append:'+str(job/'service.log'),
           '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1',
           '--setenv=PYTHONDONTWRITEBYTECODE=1','/usr/bin/python3',str(src/v['entry'])]
        begun=time.time(); child=True
        rc=sp.run(cmd,timeout=v['seconds']+25).returncode
        write(RUN/(k+'.child.json'),dict(command=cmd,begun=begun,ended=time.time(),exit_code=rc,unit_status=facts(unit)))
        report=job/'complete.json'
        assert rc==0 and ended(unit) and report.stat().st_mtime>=begun
        r=read(report)
        assert r['outcome']=='COMPLETE' and r['status']=='success'
        write(dst,dict(status='TERMINAL_VERIFIED',receipt_sha256=sha(report),scientific_decision=r['academic_decision']))
    except Exception as e:
        unsafe=child and not ended(unit)
        write(dst,dict(status='BLOCKED_OR_ENGINEERING_STOP',error=repr(e),retry=False,unsafe=unsafe))
        if unsafe:raise RuntimeError('short child still holds resources; pause FIFO') from e
    finally:
        if dst.exists():print(dst.read_text(),flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['append']:append()
    elif len(sys.argv)==3 and sys.argv[1]=='execute' and sys.argv[2] in TASK:execute(sys.argv[2])
    else:raise SystemExit('expected append or execute [p0-recovery|q-native]')
