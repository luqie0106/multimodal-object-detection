"""A task-local dispatcher for the existing serial FIFO; no queue worker changes."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import signal
import subprocess as sp
import sys
import time

ROOT=Path('/home/luqie/projects/mmd')
J=Path(__file__).resolve().parents[1]
SRC=J/'src'
Q=ROOT/'runs/ops/training-queue'
QPY=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
ID='hybrid-qf-b2-20261218a'
AFTER='cas-r-wbf-roi-20261218a'
UNIT=f'mmd-{ID}.service'
STEPS=486
BUDGET=dict(gpu_s=900,cpu_s=720,wall_s=1200,memory=6<<30,cuda_reserved=4<<30,disk=250<<20,swap=0)
# Conservatively include the already verified standalone CPU smoke in the caps.
PRIOR=dict(wall_s=29.608,cpu_s=18.893,gpu_s=0)
SOURCE='640ac8035294c112edaaa39316ae6eb927d5462e'
APPROVAL='Sentinel_3a1a8dbe55508191952ff3fd1884036c'
COPIES='stage_b2.py','eval_b2.py','schedule_b2.py'
CHECKED_STAGE='69805ec44322d9c519ed5e4402e2aacf3c906abceed4f646b67af4151fa15d84'
NRF=ROOT/'runs/research/nrf-20261217a'
BANKS=dict(
    EB='8473fcd6644f51fdf7fe3a28cf988d7a99e8acd19429ee0a1282b7365e36b9f3',
    RB='2fe6fe1e26837c173bf11fe2e230bf211cbe3b835218aef07a5c011d6db169ab',
    DB='b4c0d2248004e2d2283fe173f4ae51f9c5c5e49850468a0b70a2203c81aaed49',
    EH='31c9ecbc98d4e7b236d029504cc45491d02edccee21ca01dbb954b3bc422a047',
    RH='26608ff394e32b3a7173ff4aa7cc5276e830911e60076251393585a7f2d2eb88',
    DH='dad118a5414b2167a5c769f4b996604b07aa29c01dc61c621ecbc3cc4f83c45a')


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


def write(p,data):
    tmp=p.with_suffix('.tmp')
    with tmp.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def plan():
    assert sha(SRC/'stage_b2.py')==CHECKED_STAGE
    r=read(J/'smoke-a/receipt.json')
    assert r['mode']=='smoke' and r['device']=='cpu' and r['train_scope']=='NRF B700 243 legal Dev images'
    check,=r['trace']
    assert check['native_exact'] and check['both_heads_updated'] and check['fgl_only_grad']>0
    assert check['matches']>0 and check['strict_correction']>0
    for k,expected in BANKS.items():
        # Seal immutable identity from the earlier native export receipt. Verify
        # byte hashes once on dispatch inside the approved resource envelope.
        p=NRF/f'features-{k}.pt'
        assert p.is_file() and p.stat().st_size>0, k
        entry=next(json.loads(s) for s in (NRF/f'export-{k}.log').read_text().splitlines()
                   if s.startswith('{"kind"'))
        assert entry['sha256']==expected and entry['images']==(243 if k[1]=='B' else 371), k
    z=dict(files={s:sha(SRC/s) for s in COPIES},smoke_sha=sha(J/'smoke-a/receipt.json'),nrf=BANKS,
           steps=STEPS,development='official B700/243',evaluation='locked NRF H600/371',limits=BUDGET,
           prior_smoke=PRIOR,research_source=SOURCE,request=APPROVAL)
    write(J/'formal-seal.json',z)
    tag=sha(J/'formal-seal.json')
    argv=['/usr/bin/python3','-Bu',str(SRC/'schedule_b2.py'),'dispatch',tag]
    spec=dict(id=ID,directory=str(J/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              terminal_receipt=str(J/'complete.json'),resource_envelope=BUDGET,
              stages=[dict(name='hybrid_qf_stage_b2',argv=argv,resume_argv=argv)],
              env={'CUDA_VISIBLE_DEVICES':''},shared_lock_held_by='Task-local user systemd: train/export only')
    runpy.run_path(str(QPY))['validate'](spec)
    write(J/'spec.json',spec)
    print('Sealed, no queue mutation',sha(J/'spec.json'),flush=True)


def enroll():
    ctl=runpy.run_path(str(QPY));spec=read(J/'spec.json')
    ctl['validate'](spec)
    # Same lock/state write primitive used by the established worker.
    with ctl['state'](Q) as q:
        ids=[t['spec']['id'] for t in q['tasks']]
        if ID in ids or any(t['spec']['directory']==spec['directory'] for t in q['tasks']):
            raise ValueError('duplicate task id/directory')
        a=ids.index(AFTER)
        if q['tasks'][a]['status'] not in ('queued','running','done') or any(
            t['status']=='running' for t in q['tasks'][a+1:]):
            raise ValueError('cannot safely insert behind Cascade')
        prev=ids[a-1] if a else None
        nxt=ids[a+1] if a+1<len(ids) else None
        q['tasks'].insert(a+1,dict(spec=spec,status='queued',stage=0,added=time.time()))
        r=dict(index=a+1,id=ID,status='queued',after=AFTER,before=nxt,previous_before_cascade=prev,
               state_paused=q['paused'], spec_sha=sha(J/'spec.json'),seal_sha=sha(J/'formal-seal.json'),request=APPROVAL,
               already_running=[t['spec']['id'] for t in q['tasks'] if t['status']=='running'])
    live=read(Q/'state.json')
    ix=next(i for i,t in enumerate(live['tasks']) if t['spec']['id']==ID)
    if live['tasks'][ix-1]['spec']['id']!=AFTER:
        raise ValueError('unexpected readback predecessor')
    r['readback_status']=live['tasks'][ix]['status']
    write(J/'queued.json',r)
    print(json.dumps(r),flush=True)


def verify(tag):
    p=J/'formal-seal.json'
    assert sha(p)==tag
    z=read(p)
    assert z['request']==APPROVAL and z['steps']==STEPS and z['limits']==BUDGET and z['nrf']==BANKS
    assert z['prior_smoke']==PRIOR and z['research_source']==SOURCE
    assert all(sha(SRC/name)==z['files'][name] for name in COPIES)
    assert sha(J/'smoke-a/receipt.json')==z['smoke_sha']
    q=read(Q/'state.json')
    assert [t['spec']['id'] for t in q['tasks'] if t['status']=='running']==[ID]


def dispatch(tag):
    verify(tag)
    done=J/'complete.json'
    if done.exists():
        assert read(done)['manifest']==tag
        print('Existing terminal receipt; no budget reset',flush=True)
        return
    if (J/'started').exists():
        if sp.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode==0:
            raise RuntimeError('original user service still active')
        write(done,dict(outcome='ENGINEERING_STOP',manifest=tag,error='interrupted service; no unapproved budget reset',exit_code=1))
        return
    (J/'started').touch(exist_ok=False)
    props=['Nice=19','IOSchedulingClass=idle','CPUQuota=60%','MemoryMax=6G','MemorySwapMax=0',
           'RuntimeMaxSec=1166s','UMask=0077','Restart=no','KillMode=control-group','TimeoutStopSec=2',
           'StandardOutput=append:'+str(J/'service.log'),'StandardError=append:'+str(J/'service.log')]
    proc=sp.run(['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
                 *['--property='+p for p in props],'/usr/bin/python3','-Bu',str(SRC/'schedule_b2.py'),'service',tag])
    if not done.exists():
        if sp.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode==0:
            raise RuntimeError('systemd transport interrupted while task remained active')
        write(done,dict(outcome='ENGINEERING_STOP',manifest=tag,error='service terminated without receipt',
                        exit_code=proc.returncode or 1,resources='unknown'))
    # Terminal-status helper surfaces the true dedicated-service outcome, while
    # a bounded scientific/engineering stop does not stop unrelated FIFO work.
    print(done.read_text(),flush=True)


def service(tag):
    verify(tag)
    rel=next(s[3:].lstrip('/') for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    cg=Path('/sys/fs/cgroup')/rel
    assert UNIT in str(cg) and int((cg/'memory.max').read_text())==BUDGET['memory']
    assert int((cg/'memory.swap.max').read_text())==0
    start=time.monotonic();gpu_since=None;hold=0.;status='ENGINEERING_STOP';err=None
    exits={}
    def cpu():
        return int(dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
    def disk():
        return sum(p.stat().st_size for p in J.rglob('*') if p.is_file())
    def envelope(gpu=False):
        if (J/'fifo'/'pause.request').exists():raise InterruptedError('requested pause')
        if time.monotonic()-start+PRIOR['wall_s']>BUDGET['wall_s']-5 or cpu()+PRIOR['cpu_s']>BUDGET['cpu_s']-3 or disk()>BUDGET['disk']:
            raise TimeoutError('wall/CPU/disk envelope')
        if gpu and time.monotonic()-gpu_since>BUDGET['gpu_s']-3:
            raise TimeoutError('GPU hard envelope')
    def launch(name, args, fd=None):
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'0' if fd is not None else '', 'PYTHONDONTWRITEBYTECODE':'1',
             'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMBA_NUM_THREADS':'1',
             'PYTHONPATH':str(ROOT)}
        flags=[str(PY),'-Bu']
        if fd is not None:
            env['MMD_GPU_LOCK_FD']=str(fd)
            cap="""import runpy,sys,torch
assert torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_name(0)
torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
sys.argv=sys.argv[1:]
sys.path.insert(0,str(__import__('pathlib').Path(sys.argv[0]).parent))
runpy.run_path(sys.argv[0],run_name='__main__')
print({'peak_cuda_reserved':torch.cuda.max_memory_reserved()},flush=True)"""
            flags.extend(['-c',cap])
        logfile=J/(name+'.log')
        with logfile.open('xb') as log:
            ch=sp.Popen([*flags,str(SRC/args[0]),*args[1:]],cwd=ROOT,env=env,start_new_session=True,
                        stdout=log,stderr=sp.STDOUT,pass_fds=(fd,) if fd is not None else ())
            admitted=False
            try:
                while ch.poll() is None:
                    envelope(fd is not None)
                    if name=='train' and not admitted:
                        raw=logfile.read_text()
                        step20=None
                        for line in raw.splitlines():
                            if not (line.startswith('{') and line.endswith('}')):continue
                            try:j=json.loads(line)
                            except json.JSONDecodeError:continue
                            if j.get('update')==20:
                                step20=j
                                break
                        if step20:
                            obs=float(step20['seconds'])
                            left=BUDGET['gpu_s']-(time.monotonic()-gpu_since)
                            estimate=1.20*obs*(STEPS-20)/20+150
                            write(J/'admission20.json',dict(train_steps=20,child_seconds=obs,remaining_s=left,
                                                           projected_remaining_s=estimate,pass_gate=estimate<left,
                                                           export_reserved_s=150))
                            if estimate>=left:
                                raise TimeoutError('first 20 updates project beyond hard GPU budget')
                            admitted=True
                    time.sleep(.25)
            finally:
                if ch.poll() is None:
                    os.killpg(ch.pid,signal.SIGTERM)
                    try:ch.wait(timeout=1)
                    except sp.TimeoutExpired:os.killpg(ch.pid,signal.SIGKILL);ch.wait()
                exits[name]=ch.returncode
        if ch.returncode:
            raise RuntimeError(f'{name} exit code {ch.returncode}; see {logfile.name}')
        if name=='train' and not admitted:
            raise RuntimeError('no counted 20-step admission in formal run')
    def trap(sig,_):
        raise InterruptedError(sig)
    signal.signal(signal.SIGTERM,trap)
    try:
        for k,h in BANKS.items():
            envelope()
            if sha(NRF/f'features-{k}.pt')!=h:
                raise ValueError('NRF input identity drift: '+k)
        with LOCK.open('r+') as lock:
            # A non-FIFO user job may have acquired the same lock between arms.
            wait=time.monotonic()+60
            while True:
                try:
                    fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:
                    envelope()
                    if time.monotonic()>=wait:raise TimeoutError('GPU lock busy; no interruption')
                    time.sleep(1)
            gpu_since=time.monotonic()
            try:
                if sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                                   text=True,timeout=4).strip():
                    raise RuntimeError('GPU already has an active compute application')
                launch('train',('stage_b2.py','train','--device','cuda','--steps',str(STEPS),'--out',str(J/'main')),lock.fileno())
                r=read(J/'main'/'receipt.json')
                if len(r['trace'])!=STEPS or r['trace'][-1]['update']!=STEPS:
                    raise RuntimeError('unexpected update count')
                launch('export',('eval_b2.py','export',str(J/'main'/'head.pt'),str(J/'candidates.json.gz'),'--device','cuda'),
                       lock.fileno())
            finally:
                hold=time.monotonic()-gpu_since
                fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
        launch('score',('eval_b2.py','score',str(J/'candidates.json.gz'),str(J/'report.json')))
        status='COMPLETE'
    except BaseException as e:
        err=repr(e)
    receipt=dict(outcome=status,exit_code=int(status!='COMPLETE'),stage_exit_codes=exits,manifest=tag,error=err,
                 gpu_lock_s=hold,cpu_core_s=cpu(),wall_s=time.monotonic()-start,prior_cpu_smoke=PRIOR,
                 charged_cpu_core_s=cpu()+PRIOR['cpu_s'],charged_wall_s=time.monotonic()-start+PRIOR['wall_s'],
                 memory_peak=int((cg/'memory.peak').read_text()),disk_bytes=disk())
    for k,p in (('report',J/'report.json'),('adapter',J/'main'/'head.pt'),('training',J/'main'/'receipt.json'),
                ('predictions',J/'candidates.json.gz')):
        if p.is_file():receipt[k+'_sha']=sha(p)
    write(J/'complete.json',receipt)
    return receipt['exit_code']


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='plan':plan()
    elif mode=='enroll':enroll()
    elif mode=='dispatch':dispatch(sys.argv[2])
    elif mode=='service':sys.exit(service(sys.argv[2]))

