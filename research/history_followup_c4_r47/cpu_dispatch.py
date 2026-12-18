"""Use the existing CPU replay arbiter. No new scheduler, no fallback or retry loop."""
from frozen import *
import fcntl,signal,subprocess as sp,sys,time

PRED={
 'OWL':('mmd-owl-v0-h600-replay-20261218b.service',('runs/research/owl-vp12-v0-h600-recovery-20261218b/complete.json',)),
 'P2E2':('mmd-wbf-stage2-p2e2-medoid-20261218a.service',('runs/research/wbf-stage2-p2e2-medoid-20261218a/complete.json','runs/research/wbf-stage2-p2e2-medoid-20261218a/failed.json')),
 'R18':('mmd-r18-mature-endpoints-20261218a.service',('runs/research/r18-mature-endpoints-20261218a/output/terminal.json',)),
 'Terra':('mmd-r16-terra-mean-clean-mixed-20261218a.service',('runs/research/r16-terra-mean-clean-mixed-20261218a/terminal.json',))
}
def call(*a,timeout=6):return sp.run(a,check=True,stdout=sp.PIPE,stderr=sp.PIPE,text=True,timeout=timeout).stdout
def unit_props(u):
 k=['ActiveState','MainPID','ControlPID','ControlGroup']
 return dict(line.split('=',1) for line in call('systemctl','--user','show',u,*[f'--property={x}' for x in k]).splitlines())
def drained(u):
 p=unit_props(u)
 if p['ActiveState'] not in ('inactive','failed') or p['MainPID']!='0' or p['ControlPID']!='0':return False
 if v:=p.get('ControlGroup'):
  f=Path('/sys/fs/cgroup')/v.lstrip('/')/'cgroup.events'
  if f.is_file() and 'populated 0' not in f.read_text().splitlines():return False
 return True
def deps():
 z={}
 active=rd(GUARD/'state.json')['units'];now=time.time()
 for k,(u,paths) in PRED.items():
  files=[R/p for p in paths if (R/p).is_file()]
  if len(files)!=1 or not drained(u):raise RuntimeError('higher approved CPU predecessor not terminal: '+k)
  p=files[0];j=rd(p)
  if k=='P2E2':assert j['state'] in ('COMPLETE_APPROVED_P2E2_MEDOID_REPLICATION','STOP')
  elif k=='R18':assert j.get('outcome',j.get('state')) in (
    'R18_P13E2_TWO_FIXED_APPENDS_COMPLETE','ENGINEERING_STOP','RESOURCE_STOP','NOT_RUN_SHARED_RESOURCE_GUARD')
  elif k=='OWL':assert j['outcome'] in ('COMPLETE_REVIEW_REQUIRED','ENGINEERING_STOP','NOT_RUN_SHARED_RESOURCE_GUARD')
  else:assert j['outcome'] in ('COMPLETE','ENGINEERING_STOP','RESOURCE_STOP')
  if u in active and now-active[u]['reserved_at']<120:
   raise RuntimeError('still-valid higher-priority CPU reservation: '+k)
  z[k]=dict(path=str(p),sha=sha(p),unit=u,outcome=j.get('outcome',j.get('state')))
 return z
def c4_budget():
 g=rd(D/'complete.json')
 if g['outcome']!='SEALED_C4_TWO' or not g['verified_gpu_release']:raise ValueError('requires true complete C4 endpoints')
 check(D/'gpu-result.json',g['service_sha256']);c=rd(D/'gpu-result.json')
 r=[x for x in rd(Q)['tasks'] if x['spec']['id']==C4]
 assert len(r)==1 and r[0]['status']=='done'
 return int(LIMITS['cpu_s']-LIMITS['cpu_preseal_reserve']-c['cpu_s']-10),int(LIMITS['wall_s']-g['project_gpu_lock_s']-15)
def dispatch(mode,seal):
 tag=C4 if mode=='c4' else R47
 u='mmd-'+tag+'-score.service';wall=LIMITS['r47_wall_s'];cap=LIMITS['r47_cpu_s']-5
 mem=LIMITS['r47_ram']
 assert D.name==tag and sha(D/'cpu-release.json')==seal
 w=rd(D/'cpu-release.json');assert (w['approval'],w['scope'])==(A,mode)
 for f,h in w['files'].items():check(D/f,h)
 assert not any((D/f).exists() for f in ('score-launch.json','score-terminal.json','score-result.json','score.log'))
 if mode=='c4':
  cap,wall=c4_budget();mem=5*G
 if cap<150 or wall<200:raise RuntimeError('insufficient original balance, no formal run')
 # Do not substitute a new permissive CPU-pressure or training-while-score gate.
 if any(t['status']=='running' and t['spec'].get('gpu') for t in rd(Q)['tasks']):
  raise RuntimeError('active higher-priority GPU compute; guarded CPU window not reached')
 proof=deps() if mode=='r47' else {'C4':dict(sha=sha(D/'complete.json'),actual_gpu_release=True)}
 assert Path('/sys/devices/system/cpu/cpu6/topology/thread_siblings_list').read_text().strip()=='6,14'
 assert call('systemctl','--user','is-active','mmd-cpu-sidecar-guard-20261217a.service').strip()=='active'
 with (GUARD/'replay-heavy.lock').open('r+b') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  # Original canonical reserve is responsible for pruning stale entries/affinity validation.
  reserve=json.loads(call('/usr/bin/python3','-Bu',str(GUARD/'control.py'),'reserve',u,'4','6',str(int(mem//(1<<20))),'0',timeout=10))
 props=['CPUQuota=100%','CPUAffinity=6','AllowedCPUs=6','CPUAccounting=yes','MemoryAccounting=yes','IOAccounting=yes',
    f'MemoryMax={mem}','MemorySwapMax=0',f'RuntimeMaxSec={wall}',f'LimitCPU={cap}',
    f'LimitFSIZE={LIMITS["r47_disk"] if mode=="r47" else LIMITS["disk"]}','Nice=19','IOSchedulingClass=idle',
    'UMask=0077','TasksMax=12','KillMode=control-group','TimeoutStopSec=3s','Restart=no']
 args=['systemd-run','--user','--unit='+u.removesuffix('.service'),'--working-directory='+str(R)]
 for p in props:args+=['-p',p]
 args+=['-p','StandardOutput=append:'+str(D/'score.log'),'-p','StandardError=append:'+str(D/'score.log')]
 args+=['/usr/bin/env','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','NUMBA_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1',
        'PYTHONNOUSERSITE=1','PYTHONDONTWRITEBYTECODE=1','NUMBA_CACHE_DIR='+str(D/'cache'),
        '/usr/bin/python3','-Bu',str(D/'cpu_dispatch.py'),'service',mode,seal,str(cap),str(wall)]
 o=call(*args,timeout=12)
 emit(D/'score-launch.json',dict(outcome='SYSTEMD_ACCEPTED',unit=u,budget=dict(cpu=cap,wall=wall,mem=mem,gpu=0,swap=0),
      scope=mode,prior_terminal_proof=proof,resource_reservation=reserve,systemd=o,release=seal))
 print(o,flush=True)
def service(mode,seal,cpu,wall):
 assert os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={6}
 assert sha(D/'cpu-release.json')==seal
 t=time.monotonic();p=None;err=None;rc=None;budget=float(cpu);deadline=float(wall)
 cg=Path('/sys/fs/cgroup')/next(z.split('::',1)[1].lstrip('/') for z in Path('/proc/self/cgroup').read_text().splitlines() if z.startswith('0::'))
 def cgroup_cpu():return int(dict(r.split() for r in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
 b=cgroup_cpu()
 def stop(*_):raise InterruptedError('named systemd/guard stop')
 signal.signal(signal.SIGTERM,stop)
 try:
  with (GUARD/'replay-heavy.lock').open('r+b') as f:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   # The existing reserve plus live monitor protect the host during the admitted run.
   p=sp.Popen([str(ENV),'-Bu',str(D/'score.py'),mode,str(budget-5),str(deadline-6)],start_new_session=True)
   while p.poll() is None:
    if time.monotonic()-t>=deadline-4 or cgroup_cpu()-b>=budget-3:
     raise TimeoutError('CPU scorer exact cgroup accounting')
    if (cg/'memory.swap.current').read_text().strip()!='0':raise RuntimeError('unexpected swap')
    time.sleep(.3)
   rc=p.returncode
 except Exception as e:err=str(e);print(err,flush=True)
 finally:
  if p and p.poll() is None:
   os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(timeout=1)
   except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(timeout=3)
  ok=rc==0 and (D/'score-result.json').is_file()
  emit(D/'score-terminal.json',dict(outcome='COMPLETE' if ok else 'STOP',error=err,child_exit=rc,
         score_sha=sha(D/'score-result.json') if ok else None,
         cpu_s=cgroup_cpu()-b,wall_s=time.monotonic()-t,ram_peak=int((cg/'memory.peak').read_text()),
         swap_current=int((cg/'memory.swap.current').read_text()),gpu_s=0,unmodified_assets=True))
 return 0 if ok else 77
if __name__=='__main__':
 if sys.argv[1]=='dispatch':dispatch(*sys.argv[2:])
 else:raise SystemExit(service(*sys.argv[2:]))
