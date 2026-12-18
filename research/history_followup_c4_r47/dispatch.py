"""C4 uses the standing GPU queue and isolated systemd. No other task/state edits."""
from frozen import *
import fcntl,subprocess,sys,time
UNIT='mmd-'+C4

def run(seal):
 d=rd(D/'release.json')
 if sha(D/'release.json')!=seal or (d['id'],d['approval'])!=(C4,A):raise ValueError('release')
 for f,h in d['source'].items():check(D/f,h)
 rows=rd(Q)['tasks']
 me=[(i,t) for i,t in enumerate(rows) if t['spec']['id']==C4]
 if len(me)!=1:raise ValueError('duplicate or missing locked FIFO row')
 i,t=me[0]
 assert i>=169 and rows[168]['spec']['id']=='r16-lb-realhs-20261218a'
 assert t['spec']['authorized'] and t['spec']['gpu'] and t['status']=='running'
 assert not any(x['status'] in ('running','queued') for x in rows[:i])
 fd=int(os.environ['MMD_GPU_LOCK_FD'])
 assert os.path.samestat(os.fstat(fd),LOCK.stat())
 with LOCK.open('r') as l:
  try:fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:pass
  else:raise RuntimeError('shared GPU lock must already have been acquired by current job')
 start=t['started']; remain=lambda:LIMITS['gpu_s']-(time.time()-start)
 assert remain()>268
 sys.path[:0]=[str(SHARED),str(AD)]
 import isolate_a as old
 from admission import plan,snapshot,one_recovery_lease,property_args
 before=old.gpu_snapshot()
 if before['compute_apps']:raise RuntimeError('GPU busy; preemption forbidden')
 returncode=None;problem=None
 try:
  with one_recovery_lease():
   h=snapshot()
   if h['sidecar_memory_tail']:raise RuntimeError('existing sidecar reserve')
   env=plan(h,memory_limit=LIMITS['ram'],minimum_memory=6*G,swap_limit=0,requested_swap=0)
   if not env:raise RuntimeError('original host floor/pressure/no swap')
   props=property_args(env)+['CPUQuota=100%','CPUAccounting=yes','MemoryAccounting=yes','IOAccounting=yes','Nice=19',
         'IOSchedulingClass=idle','KillMode=control-group','TimeoutStopSec=3s','TasksMax=48','UMask=0077',
         'RuntimeMaxSec='+str(int(remain()-8))]
   cmd=['systemd-run','--user','--wait','--pipe','--collect','--quiet','--unit='+UNIT,'--working-directory='+str(R)]
   for x in props:cmd+=['-p',x]
   for x in ('CUDA_VISIBLE_DEVICES=0','PYTHONDONTWRITEBYTECODE=1','PYTHONNOUSERSITE=1','OMP_NUM_THREADS=1',
           'OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','HF_HUB_OFFLINE=1','TORCH_HOME='+str(D/'unused-offline-cache')):
    cmd+=['--setenv='+x]
   cmd+=[str(ENV),'-Bu',str(D/'c4_export.py'),str(time.monotonic()+remain()-13)]
   emit(D/'systemd-admitted.json',dict(envelope=env,props=props,host=h,scope=d['id'],pid=os.getpid()))
   with (D/'service.log').open('x') as log:
    try:returncode=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=remain()-5).returncode
    except subprocess.TimeoutExpired:
     old.call('systemctl','--user','stop',UNIT+'.service',timeout=4,ok=False)
     raise
 except Exception as e:
  problem=str(e);print(problem,flush=True)
 safe=None;state={}
 end=time.monotonic()+max(1,min(8,remain()-1))
 while time.monotonic()<end:
  state=old.unitstat(UNIT+'.service')
  if old.drained(state,[state.get('ControlGroup')]):
   g=old.gpu_snapshot()
   if old.healthy_again(before,g):safe=g;break
  time.sleep(.2)
 if not old.drained(state,[state.get('ControlGroup')]):
  old.call('systemctl','--user','kill','--kill-whom=all','--signal=SIGKILL',UNIT+'.service',ok=False)
  old.retain_until_empty(lambda:old.unitstat(UNIT+'.service'),[state.get('ControlGroup')])
 child=D/'gpu-result.json'
 r=rd(child) if child.is_file() else {}
 status=(r.get('outcome') if returncode==0 and (safe is not None) else 'ENGINEERING_STOP')
 disk=sum(p.stat().st_size for p in D.iterdir() if p.is_file())
 gpu=LIMITS['gpu_s']-remain()
 if disk>=LIMITS['disk'] or gpu>LIMITS['gpu_s']:status='RESOURCE_STOP'
 emit(D/'complete.json',dict(outcome=status,exit=returncode,problem=problem,verified_gpu_release=safe is not None,
    driver_after=safe,systemd_terminal=state,project_gpu_lock_s=gpu,service_sha256=sha(child) if child.is_file() else None,
    disk_bytes=disk,score_started=False,weights_unchanged=True,trained=False,selection=False,test1000=False))
 return 0 if safe is not None else 77

if __name__=='__main__':
 try:q=run(sys.argv[1])
 except Exception as exc:
  q=77
  if not (D/'complete.json').exists():emit(D/'complete.json',dict(outcome='ENGINEERING_STOP',error=str(exc),verified_gpu_release=False))
  raise
 else:raise SystemExit(q)
