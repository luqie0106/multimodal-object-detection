"""Optional phase runner trial for original OWLv2-B700. Not installed in live FIFO.

Original infer.py, score.py, model/checkpoint, budgets, and shared GPU lock unchanged.
Only this job's outer transport and status projection change. No new GPU worker.
"""
from __future__ import annotations

import fcntl, json, os, signal, subprocess as sp, sys, time
from pathlib import Path
from phase_contract import Journal, TERMINAL, atomic, mono, projection, require, sha

ROOT=Path('/home/luqie/projects/mmd')
JOB=ROOT/'runs/research/owlv2-b700-20261217a'
HERE=Path(__file__).resolve().parent
PROD=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
TORCH=ROOT/'.r45-envs/ltdetr/bin/python'
LIBS=ROOT/'runs/ops/deps-transformers-4.55.4-20261217/py'
GPU_LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
ORIG_QUEUE=ROOT/'runs/ops/training-queue/state.json'
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a/control.py'
GUARD_UNIT='mmd-cpu-sidecar-guard-20261217a.service'
MODEL_UNIT='mmd-owlv2-b700-gpu-pilot.service'
BOOT_UNIT='mmd-owlv2-b700-cpu-handoff.service'
TAIL_UNIT='mmd-owlv2-b700-cpu-tail.service'
APPROVAL='Sentinel_0212c3b7758c8191ae948c1be4439151'
FROZEN='64330836cff0eb44b44390edb77bb3699c58717d02503865c20c40ff8da2da0a'
CAPS={'gpu_ns':1200*10**9,'cpu_ns':1800*10**9,'wall_ns':1800*10**9,'disk_bytes':1<<30}
GPU_ASSETS={'raw':'native.jsonl.gz','native':'native.json','first32':'admission32.json'}
CPU_ASSETS={'ap':'scores.json','joint':'joint.json.gz','matches':'gt-matches.json.gz'}
J=Journal(JOB,JOB.name,FROZEN,CAPS,GPU_ASSETS,CPU_ASSETS)
THIS=Path(__file__).resolve()
MANIFEST=HERE/'pilot-source.json'
PILOT_AUTH='Sentinel_9ab9d39a748481918a263d4165b4d2f9'
CAP_GPU_RAM=6<<30
CAP_CPU_RAM=4<<30
NUMA=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS')

def call(*args,timeout=5):
    return sp.check_output(args,text=True,timeout=timeout).strip()

def verify_pilot(expected):
    require(expected and sha(MANIFEST)==expected,'pilot implementation seal')
    b=json.loads(MANIFEST.read_text())
    require(b['approval']==PILOT_AUTH and b['orig_manifest_sha']==FROZEN,'pilot approval binding')
    require(all(sha(HERE/name)==h for name,h in b['files'].items()),'pilot source drift')

def unit(unit_name):
    data=call('systemctl','--user','show',unit_name,'-p','ActiveState','-p','MainPID','-p','Result',
              '-p','ControlGroup','-p','InvocationID','-p','ExecMainStatus')
    return dict(line.split('=',1) for line in data.splitlines())

def active(m):
    return m.get('ActiveState') in ('active','activating','deactivating','reloading')

def terminated(name):
    s=unit(name)
    if active(s) or s.get('MainPID')!='0':return False
    rel=s.get('ControlGroup') or f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{name}'
    cg=Path('/sys/fs/cgroup')/rel.lstrip('/')
    return not cg.exists() or (not (cg/'cgroup.procs').read_text().strip() and
                dict(x.split() for x in (cg/'cgroup.events').read_text().splitlines())['populated']=='0')

def real_cgroup(which):
    token=os.environ.get('INVOCATION_ID','')
    rel=Path('/proc/self/cgroup').read_text().strip().split('::')[-1].lstrip('/')
    cg=Path('/sys/fs/cgroup')/rel
    require(cg.name==which and token and len(token)==32,'wrong systemd invocation')
    return cg,token

def own_cpu_ns(cg):
    return int(dict(s.split() for s in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])*1000

def disk():
    return sum(p.stat().st_size for p in JOB.rglob('*') if p.is_file() and not p.is_symlink())

def base_receipt():
    # Keep original frozen source validation including provenance and the TX preflight.
    import importlib.util
    sys.path.insert(0,str(JOB))
    s=importlib.util.spec_from_file_location('owl_original_launch',JOB/'launch.py')
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    verify=m.verify(FROZEN)
    pre=json.loads((JOB/'prep.verified.json').read_text())
    require(len(verify['sha256'])>=9 and pre['status']=='COMPLETE','original prep not ready')
    return round((pre['cpu_s']+verify['transfer_accounted_cpu_s'])*1e9)

def process(script,path,deadline,cap_cpu, cg, fd=None):
    child_env={**os.environ,**dict.fromkeys(NUMA,'1'),'CUDA_VISIBLE_DEVICES':'0' if fd is not None else '',
               'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'}
    if fd is not None:
        child_env.update(PYTHONPATH=str(LIBS),MMD_GPU_LOCK_FD=str(fd),OWL_GPU_END=str(deadline/1e9))
    with (JOB/('pilot-'+path+'.log')).open('xb') as f:
        c=sp.Popen([str(script),'-Bu',str(JOB/(path+'.py'))],cwd=ROOT,env=child_env,stdout=f,stderr=sp.STDOUT,
                   start_new_session=True,pass_fds=() if fd is None else (fd,))
        try:
            while c.poll() is None:
                require(mono()<deadline-4*10**9,'original stage wall cap')
                require(own_cpu_ns(cg)<cap_cpu-2*10**9,'original CPU cap')
                require(disk()<CAPS['disk_bytes']-(4<<20),'original disk cap')
                time.sleep(.25)
        finally:
            if c.poll() is None:
                os.killpg(c.pid,signal.SIGTERM)
                try:c.wait(timeout=.8)
                except sp.TimeoutExpired:os.killpg(c.pid,signal.SIGKILL);c.wait()
        return c.returncode

def kcost(cg,gpu_ns=0,prep_ns=0):
    return {'cpu_ns':own_cpu_ns(cg)+prep_ns,'gpu_ns':gpu_ns,
            'wall_ns':mono()-J.read()['started_ns'],'disk_bytes':disk()}

def complete(s,error=None):
    # Compatibility output: actual science outcome, never write a fake complete while CPU is pending.
    status=s['status']
    require(status in TERMINAL,'no terminal yet')
    p=JOB/'complete.json'
    body={'outcome':status if status not in ('FAILED','DEPENDENCY_UNMET') else
                    'ENGINEERING_STOP' if status=='FAILED' else 'DEPENDENCY_UNMET',
          'phase_outcome':status,'error':error,'approval':APPROVAL,'manifest_sha':FROZEN,
          'pilot_phase_state_sha':sha(J.j),'cpu_core_s':s['resources']['cpu_ns']/1e9,
          'gpu_lock_s':s['resources']['gpu_ns']/1e9,'wall_s':s['resources']['wall_ns']/1e9,
          'assets':s['assets'],'unmeasured_interrupted_resources':any(x.get('resource_measurement_incomplete')
                  for x in s['events']),'train':False,'test1000':False,'h600':False}
    if p.exists():require(json.loads(p.read_text())==body,'refuse duplicate/different terminal receipt')
    else:atomic(p,body)

def gpu():
    cg,inv=real_cgroup(MODEL_UNIT)
    prep_ns=base_receipt()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and int((cg/'memory.max').read_text())==CAP_GPU_RAM
            and (cg/'memory.swap.max').read_text().strip()=='0','invalid GPU parent cgroup')
    require(J.claim('gpu',MODEL_UNIT,inv),'recover by accepting existing receipt, not by rerunning GPU')
    begin_hold=None;gpu_ns=0;err=None
    try:
        with GPU_LOCK.open('r+b') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            begin_hold=mono()
            require('5050' in call('nvidia-smi','--id=0','--query-gpu=name','--format=csv,noheader') and
                    not call('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'),'GPU admission')
            code=process(TORCH,'infer',begin_hold+min(CAPS['gpu_ns'],J.time_left()),CAPS['cpu_ns']-prep_ns,cg,f.fileno())
            require(code==0,('frozen infer exit',code))
            require(not call('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'),'CUDA process survived child exit')
        lock_released=mono()
        gpu_ns=lock_released-begin_hold
        atomic(JOB/'pilot-gpu-release.json',{'gpu_lock_acquired_ns':begin_hold,
               'gpu_lock_released_ns':lock_released,'gpu_lock_hold_ns':gpu_ns,
               'unit_invocation':inv,'cuda_process_empty':True,'observed_unix_s':time.time()})
        n=json.loads((JOB/'native.json').read_text())
        require(n['images']==700 and n['candidate_sha256']==sha(JOB/'native.jsonl.gz'),'native export not sealed')
        J.gpu_ready(MODEL_UNIT,inv,GPU_ASSETS,kcost(cg,gpu_ns,prep_ns),True)
    except Exception as e:
        err=repr(e)
        gpu_ns=(mono()-begin_hold) if begin_hold is not None and not gpu_ns else gpu_ns
        # Never publish a recoverable result while CUDA or a subprocess may still exist.
        require(not call('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'),'unverified GPU drain after failure')
        s=J.terminal('gpu',MODEL_UNIT,inv,'FAILED',{},kcost(cg,gpu_ns,prep_ns),True,err)
        complete(s,err)

def cpu():
    cg,inv=real_cgroup(TAIL_UNIT)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and int((cg/'memory.max').read_text())<=CAP_CPU_RAM
            and (cg/'memory.swap.max').read_text().strip()=='0','invalid CPU sidecar cgroup')
    x=J.verified_inputs(GPU_ASSETS)
    require(J.claim('cpu',TAIL_UNIT,inv),'recover by original receipt, not by rerunning score')
    err=None
    try:
        remaining=CAPS['cpu_ns']-x['resources']['cpu_ns']
        code=process(PROD,'score',mono()+J.time_left(),remaining,cg)
        require(code==0,('frozen score exit',code))
        r=json.loads((JOB/'scores.json').read_text())
        require(set(r['scores'])=={'native','W0','W0+OWL'},'formal result incomplete')
        s=J.terminal('cpu',TAIL_UNIT,inv,'COMPLETE',CPU_ASSETS,kcost(cg),True,'formal CPU tail complete')
    except Exception as e:
        err=repr(e)
        s=J.terminal('cpu',TAIL_UNIT,inv,'FAILED',{},kcost(cg),True,err)
    complete(s,err)

def sysrun(name,mode,secs,ram,gpu_cpu=False,wait=True,cp=None):
    log=JOB/('pilot-'+mode+'.service.log')
    args=['systemd-run','--user','--unit='+name,'--service-type=exec','--working-directory='+str(ROOT),
          '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=MMD_PILOT_MANIFEST='+os.environ['MMD_PILOT_MANIFEST'],'-p','UMask=0077','-p','Nice=19','-p','IOSchedulingClass=idle',
          '-p','KillMode=control-group','-p','TimeoutStopSec=5s','-p','MemorySwapMax=0','-p','Restart=no',
          '-p','CPUAccounting=yes','-p','MemoryAccounting=yes','-p',f'RuntimeMaxSec={max(1,int(secs))}s',
          '-p',f'MemoryMax={ram}','-p','CPUQuota='+('100%' if gpu_cpu else '10%'),
          '-p','StandardOutput=append:'+str(log),'-p','StandardError=append:'+str(log)]
    if cp is not None:args.extend(['-p','CPUAffinity='+str(cp)])
    if wait:args.append('--wait')
    return sp.run([*args,'/usr/bin/python3','-Bu',str(THIS),mode],timeout=secs+9 if wait else 10)

def detached():
    real_cgroup(BOOT_UNIT)
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU handoff environment')
    renewal_attempted=False
    while J.time_left()>12*10**9:
        s=J.read()
        if s['status'] in TERMINAL:return
        if 'cpu' in s['claims']:
            if active(unit(TAIL_UNIT)):
                time.sleep(2);continue
            p=J.fail_detached('CPU unit vanished after its exclusive claim; no retry',terminated(TAIL_UNIT))
            complete(p,'CPU unit interrupted');return
        if not active(unit(GUARD_UNIT)) and not renewal_attempted:
            renewal_attempted=True
            # Restart only the exact already-existing guard after its bounded service expires.
            # No new daemon, no escalation, no edits to runtime limits.
            desc=call('systemctl','--user','show',GUARD_UNIT,'-p','ExecStart','--value')
            if str(GUARD)+' watch' in desc and Path(GUARD).is_file():
                sp.run(['systemctl','--user','start',GUARD_UNIT],check=False,timeout=8)
        if active(unit(GUARD_UNIT)):
            # The existing guard, not this wrapper, determines host-wide pressure and reservations.
            lease=sp.run(['/usr/bin/python3','-Bu',str(GUARD),'reserve',TAIL_UNIT,'3','4','4096','0'],
                         stdout=sp.PIPE,stderr=sp.STDOUT,text=True,timeout=7)
            if lease.returncode==0:
                atomic(JOB/'pilot-cpu-admission.json',json.loads(lease.stdout))
                sysrun(TAIL_UNIT,'cpu',J.time_left()/1e9-6,CAP_CPU_RAM,gpu_cpu=True,cp=4)
                p=J.read()
                if p['status'] not in TERMINAL:
                    p=J.fail_detached('CPU unit stopped without terminal proof; no retry',terminated(TAIL_UNIT))
                    complete(p,'CPU unit stopped without receipt')
                return
        time.sleep(5)
    p=J.fail_detached('CPU resources unavailable before original wall deadline',terminated(TAIL_UNIT))
    complete(p,'CPU resource deadline')

def claim_present(name):
    a=unit(name)
    return active(a) and a['InvocationID'] and a['MainPID']!='0'

def dispatch():
    require(sys.argv[2:]==[FROZEN,os.environ['MMD_PILOT_MANIFEST']],'unapproved phase pilot token')
    base_receipt()
    active_ids=[t['spec']['id'] for t in json.loads(ORIG_QUEUE.read_text())['tasks'] if t['status']=='running']
    require(active_ids==[JOB.name] and os.environ.get('CUDA_VISIBLE_DEVICES')==''
            and 'MMD_GPU_LOCK_FD' not in os.environ,'not the existing GPU FIFO claim')
    s=J.read() if J.j.exists() else J.new()
    if s['status']=='GPU_PENDING':
        require(not claim_present(MODEL_UNIT),'already launching GPU')
        sysrun(MODEL_UNIT,'gpu',CAPS['wall_ns']/1e9,CAP_GPU_RAM,gpu_cpu=True)
    else:
        # If the old worker restarted, never start a second producer.
        while active(unit(MODEL_UNIT)) and J.time_left()>8*10**9:time.sleep(2)
    s=J.read()
    require(terminated(MODEL_UNIT),'GPU service is not fully gone')
    if s['status']=='GPU_RUNNING':
        s=J.fail_detached('GPU producer stopped without a signed handoff; no retry',True,kind='gpu')
        complete(s,'no sealed native output after interruption')
    if s['status'] in TERMINAL:
        require((JOB/'complete.json').is_file(),'terminal without complete.json')
        print('GPU_TRANSPORT_FINISHED SCIENCE='+s['status'],flush=True)
        return
    require(s['status'] in ('CPU_PENDING','CPU_RUNNING'),'no valid staged asset')
    J.verified_inputs(GPU_ASSETS)
    if not claim_present(BOOT_UNIT):
        p=sysrun(BOOT_UNIT,'cpu-boot',J.time_left()/1e9,128<<20,wait=False)
        require(p.returncode==0,'persistent handoff service did not start')
    tail=J.read()
    require(claim_present(BOOT_UNIT) or tail['status'] in TERMINAL and (JOB/'complete.json').is_file(),
            'could not prove durable CPU handoff')
    atomic(JOB/'pilot-transport.json',{'kind':'GPU_EXPORT_AND_DURABLE_CPU_HANDOFF',
      'phase':tail['status'],'phase_journal_sha':sha(J.j),'cpu_handoff_unit':BOOT_UNIT,
      'start_invocation':unit(BOOT_UNIT)['InvocationID'],'finality':tail['status'] in TERMINAL})
    print('GPU_TRANSPORT_ONLY SCIENCE='+tail['status'],flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='dispatch':os.environ['MMD_PILOT_MANIFEST']=sys.argv[3]
    verify_pilot(os.environ.get('MMD_PILOT_MANIFEST'))
    {'dispatch':dispatch,'gpu':gpu,'cpu':cpu,'cpu-boot':detached}[mode]()
