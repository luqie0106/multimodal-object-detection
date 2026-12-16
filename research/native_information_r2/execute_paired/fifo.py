"""Authorized paired G, using original FIFO state and dependent systemd."""
from pathlib import Path
import hashlib, importlib.util, json, subprocess as sp, sys, time

ROOT=Path.cwd().resolve()
Q=ROOT/'runs/ops/training-queue'
L=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ID='native-g-paired-20261216a'
UNIT='mmd-native-g-paired-20261216a.service'
assert JOB==ROOT/'runs/research'/ID
J_ID='native-j-20261216a'
J_UNIT='mmd-native-j-20261216a.service'
TERMINAL=('done','cancelled','skipped')
APPROVAL='Sentinel_53845883c8708191bfee69e28c69f5b7'


def j(p): return json.loads(p.read_text())


def w(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');t.replace(p)


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def prepared():
    x=j(SRC/'READY.json')
    assert x['approval']==APPROVAL and sha(SRC/'SHA256SUMS')==x['manifest_sha']
    assert sha(SRC/'run.py')==x['entry_sha'] and sha(SRC/'fifo.py')==x['wrapper_sha']
    assert (SRC/'SOURCE').read_text().strip()==x['source_sha']


def running():
    x=sp.run(['systemctl','--user','list-units','--type=service','--state=running,activating','--no-legend','--no-pager'],
             check=True,text=True,capture_output=True,timeout=6).stdout
    return {z.split()[0] for z in x.splitlines() if z.lstrip().startswith('mmd-') if z.split()[0]!='mmd-training-queue.service'}


def idle_gpu():
    txt=sp.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True,check=True,timeout=6).stdout
    assert not txt.strip(),'another CUDA process is active'


def append():
    prepared()
    assert running()<={J_UNIT} and not (JOB/'attempt.marker').exists()
    mod=importlib.util.spec_from_file_location('original_fifo',L)
    fifo=importlib.util.module_from_spec(mod);mod.loader.exec_module(fifo)
    assert Path(fifo.DEFAULT)==Q
    argv=['/usr/bin/python3','-Bu',str(SRC/'fifo.py'),'execute']
    spec=dict(id=ID,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
              stages=[dict(name='gate',argv=argv,resume_argv=argv)],
              env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1'))
    fifo.validate(spec)
    row=dict(spec=spec,status='queued',stage=0,added=time.time())
    with fifo.state(Q) as state:
        assert not state['paused']
        assert all(k['spec']['id']!=ID and (k['status'] in TERMINAL or
                   (k['spec']['id']==J_ID and k['status'] in ('running','queued'))) for k in state['tasks'])
        state['tasks'].append(row)
    w(JOB/'queue.json',row)
    print(json.dumps(row,indent=2),flush=True)


def execute():
    p=JOB/'gate.json'
    if p.exists(): print(p.read_text(),flush=True);return
    launched=False
    try:
        with (JOB/'gate.invoked').open('x') as f:f.write(str(time.time())+'\n')
        prepared()
        state=j(Q/'state.json')
        assert any(k['spec']['id']==J_ID and k['status'] in TERMINAL for k in state['tasks']),'J must terminate before G'
        assert (Q/'rf2-irx-serial-20261216a'/'j-native.gate.json').is_file(),'missing J terminal gate'
        for k in state['tasks']:
            if k['spec']['id']==ID: continue
            if any(x in k['spec']['id'].lower() for x in ('irx','hse','production')):
                assert k['status'] in ('done','cancelled','skipped'),'approved production has priority'
        assert not running()
        idle_gpu()
        cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
             '--property=Type=exec','--property=RuntimeMaxSec=2577','--property=MemoryMax=10G',
             '--property=MemorySwapMax=0','--property=Nice=19','--property=IOSchedulingClass=idle',
             '--property=CPUQuota=200%','--property=CPUAffinity=2-3','--property=UMask=0077',
             '--property=TasksMax=40','--property=KillMode=control-group','--property=TimeoutStopSec=3','--property=Restart=no',
             '--property=StandardOutput=append:'+str(JOB/'service.log'),'--property=StandardError=append:'+str(JOB/'service.log'),
             '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
             '/usr/bin/python3',str(SRC/'run.py')]
        t=time.time();launched=True
        rc=sp.run(cmd,timeout=2605).returncode
        w(JOB/'child.json',dict(unit=UNIT,begun=t,ended=time.time(),exit_code=rc,argv=cmd,running_mmd_after=sorted(running())))
        assert rc==0 and UNIT not in running()
        report=JOB/'complete.json'
        r=j(report)
        assert report.stat().st_mtime>=t and r['status']=='success' and r['outcome']=='COMPLETE'
        w(p,dict(status='TERMINAL_VERIFIED',receipt_sha256=sha(report),scientific_decision=r['academic_decision']))
    except Exception as e:
        unsafe=launched and UNIT in running()
        w(p,dict(status='BLOCKED_OR_ENGINEERING_STOP',error=repr(e),retry=False,unsafe=unsafe))
        if unsafe:raise RuntimeError('G child still active, pause FIFO') from e
    finally:print(p.read_text(),flush=True)


if __name__=='__main__':
    {'append':append,'execute':execute}[sys.argv[1]]()
