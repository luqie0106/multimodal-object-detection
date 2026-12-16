"""One approved TX service in the installed FIFO; zero downstream promotion."""
import fcntl
import importlib.util
import subprocess as sp
import sys
import time
from common import *

Q=ROOT/'runs/ops/training-queue'
OLD=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
UNIT='mmd-'+ID+'.service'
PRE=('e-side-realhs-20261216a-receipt-resume','z-roi-b700-20261216a')
HOLDS={'ecdet-dense-a700-20261216a','rf2-full-after-irx-deferred-20261216a'}
END={'done','skipped','cancelled'}
ENV=dict(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
         PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
         MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',NUMBA_NUM_THREADS='1')

def ready():
    x=read(SRC/'ready.json')
    assert JOB==RUN/ID and x['approval']==APPROVAL and x['protocol']==PROTOCOL
    assert len(x['source'])==40 and set(x['files'])=={'launch.py','common.py','infer.py','score.py'}
    assert all(sha(SRC/n)==h for n,h in x['files'].items())
    return x['source']

def fifo():
    spec=importlib.util.spec_from_file_location('original_fifo',OLD)
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def status_before(q, executing=False):
    assert not q['paused'] and HOLDS<=set(q.get('task_holds',{}))
    rows={t['spec']['id']:t for t in q['tasks']}
    assert all(rows.get(k,{}).get('status','cancelled')=='cancelled' for k in HOLDS)
    assert all(k in rows and rows[k]['status']=='done' for k in PRE)
    if executing:assert rows[ID]['status']=='running'
    else:assert ID not in rows
    return [(k,t['status']) for k,t in rows.items() if k in PRE or t['status']=='queued']

def append():
    source=ready()
    assert not (JOB/'invoked').exists()
    old=fifo()
    assert Path(old.DEFAULT)==Q
    argv=['/usr/bin/python3','-Bu',str(SRC/'launch.py'),'execute']
    job=dict(id=ID,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
             stages=[dict(name='sib1',argv=argv,resume_argv=argv)],env=ENV)
    old.validate(job)
    with old.state(Q) as state:
        ahead=status_before(state)
        state['tasks'].append(dict(spec=job,status='queued',stage=0,added=time.time()))
    write('queue.json',dict(source=source,protocol=PROTOCOL,approval=APPROVAL,
          prior_production_and_queue=ahead,holds_unchanged=sorted(HOLDS),original_fifo=True))
    print('QUEUED',ID,ahead,flush=True)

def facts():
    keys=('ActiveState','SubState','MainPID','ExecMainStatus','Result','CPUUsageNSec','MemoryPeak','MemorySwapMax',
          'InvocationID','ExecMainStartTimestampMonotonic','ExecMainExitTimestampMonotonic')
    text=sp.check_output(['systemctl','--user','show',UNIT,*['-p'+k for k in keys]],text=True,timeout=6)
    return dict(x.split('=',1) for x in text.splitlines() if '=' in x)

def execute():
    if (JOB/'service.json').exists():
        print('Original SIB1 terminal receipt preserved');return
    source=ready()
    out=dict(decision='ENGINEERING_STOP',source=source,approval=APPROVAL,protocol=PROTOCOL)
    try:
        status_before(read(Q/'state.json'),True)
        with (JOB/'invoked').open('x') as f:f.write(source+'\n')
        cpu=min(os.sched_getaffinity(0))
        prop=['Type=exec','RuntimeMaxSec=2265s','TimeoutStopSec=3s','MemoryMax=10G','MemorySwapMax=0',
              f'CPUAffinity={cpu}','CPUQuota=100%','Nice=19','IOSchedulingClass=idle','TasksMax=20',
              'UMask=0077','KillMode=control-group','LimitFSIZE=80M',
              f'StandardOutput=append:{JOB}/service.log',f'StandardError=append:{JOB}/service.log']
        cmd=['systemd-run','--user','--remain-after-exit',f'--unit={UNIT}',f'--working-directory={ROOT}',
             *['--property='+p for p in prop],
             *[f'--setenv={k}={v}' for k,v in dict(ENV,FROZEN_SHA=source).items()],
             '/usr/bin/python3','-Bu',str(SRC/'launch.py'),'service']
        p=sp.run(cmd,capture_output=True,text=True,timeout=12)
        out.update(output=p.stdout,stderr=p.stderr,start_exit_code=p.returncode)
        assert p.returncode==0
        end=time.monotonic()+2270
        while True:
            x=facts()
            if x['MainPID']=='0' and x['SubState'] in ('dead','exited','failed'):break
            if time.monotonic()>=end:raise TimeoutError('SIB1 capped service expiry')
            time.sleep(1)
        out.update(unit=x,exit_code=int(x['ExecMainStatus']))
        if (JOB/'complete.json').exists():
            a=read(JOB/'complete.json')
            out.update(complete_sha=sha(JOB/'complete.json'),complete=a)
        assert x['Result']=='success' and int(x['ExecMainStatus'])==0
        r=read(JOB/'score.json')
        assert a['decision']==r['decision'] and a['score_sha']==sha(JOB/'score.json')
        assert int(x['CPUUsageNSec'])/1e9<=BUDGET['cpu_s'] and int(x['MemoryPeak'])<=BUDGET['ram']
        out.update(decision=r['decision'],score_sha=a['score_sha'],terminal_verified=True)
    except Exception as e:
        out.update(error=repr(e),retry=False)
        try: x=facts()
        except Exception: x={}
        if x.get('MainPID','0')!='0':
            sp.run(['systemctl','--user','stop',UNIT],timeout=7,check=True)
            assert facts()['MainPID']=='0'
    finally:
        out['holds_after']=sorted(read(Q/'state.json').get('task_holds',{}))
        write('service.json',out)
        print('SIB1_TERMINAL',out['decision'],flush=True)

def stage(name,log,env,deadline):
    cmd=[str((GPU_ENV if name=='infer' else CPU_ENV)/'bin/python'),'-Bu',str(SRC/(name+'.py'))]
    with (JOB/log).open('x') as f:
        p=sp.Popen(cmd,stdout=f,stderr=sp.STDOUT,env=env)
        try: rc=p.wait(timeout=max(.1,deadline-time.monotonic()))
        except sp.TimeoutExpired:
            p.terminate()
            try:p.wait(timeout=2)
            except sp.TimeoutExpired:p.kill();p.wait()
            raise
        assert rc==0,(name,rc)

def service():
    start=time.monotonic()
    deadline=start+2260
    out=dict(source=os.environ['FROZEN_SHA'],protocol=PROTOCOL,approval=APPROVAL,decision='ENGINEERING_STOP',gpu_s=0)
    try:
        old=requests()
        assert sha(CKPT)==CKSHA and CKPT.stat().st_size==3450062241
        assert len(os.sched_getaffinity(0))==1 and os.environ.get('CUDA_VISIBLE_DEVICES')==''
        with LOCK.open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gstart=time.monotonic()
            try:
                assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                                           text=True,timeout=5).strip(), 'existing GPU process'
                gend=min(gstart+1313,deadline-600)
                assert gend>gstart
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',SIB_GPU_DEADLINE=str(gend),SIB_WALL_DEADLINE=str(deadline))
                stage('infer','infer.log',env,gend)
            finally:
                out['gpu_s']=time.monotonic()-gstart
            assert out['gpu_s']<=BUDGET['gpu_s']
        assert read(JOB/'seal.json')['native_sha']==sha(JOB/'native.json')
        stage('score','score.log',dict(os.environ,CUDA_VISIBLE_DEVICES=''),deadline)
        r=read(JOB/'score.json')
        assert r['decision'] in ('STOP_SIB1','PASS_SIB1_PROPOSAL_ONLY')
        out.update(decision=r['decision'],score_sha=sha(JOB/'score.json'))
    except Exception as e:
        out.update(error=repr(e))
        raise
    finally:
        out['wall_s']=time.monotonic()-start
        out['disk_bytes']=sum(p.stat().st_size for p in JOB.rglob('*') if p.is_file())
        write('complete.json',out)
        assert out['wall_s']<=BUDGET['wall_s'] and out['disk_bytes']<BUDGET['disk']

if __name__=='__main__':
    {'append':append,'execute':execute,'service':service}[sys.argv[1]]()
