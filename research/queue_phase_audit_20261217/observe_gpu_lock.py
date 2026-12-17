"""Read-only lock/NVML timeline. Does not acquire locks or control any service."""
import json,os,re,signal,subprocess as sp,sys,time
from pathlib import Path
ROOT=Path('/home/luqie/projects/mmd')
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
Q=ROOT/'runs/ops/training-queue/state.json'
PERIOD=10.
last=None; last_emit=0; idle=None
running=True
def quit(*_):
 global running
 running=False
signal.signal(signal.SIGTERM,quit)
def owner():
 s=LOCK.stat(); mine=(os.major(s.st_dev),os.minor(s.st_dev),s.st_ino)
 owners=set()
 for l in Path('/proc/locks').read_text().splitlines():
  p=l.split()
  if '->' in p or 'WRITE' not in p:continue
  k=next((j for j,x in enumerate(p) if re.fullmatch('[0-9a-f]+:[0-9a-f]+:[0-9]+',x)),None)
  if k is None:continue
  a,b,c=p[k].split(':')
  if (int(a,16),int(b,16),int(c))==mine:owners.add(int(p[k-1]))
 return sorted(owners)
def fifo():
 j=json.loads(Q.read_text())
 return ([{'id':t['spec']['id'],'stage':t['stage'],'pid':t.get('pid')}
     for t in j['tasks'] if t['status']=='running'],j['paused'])
def probe():
 try:
  a=sp.check_output(['nvidia-smi','--id=0','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],timeout=3,text=True)
  b=sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],timeout=3,text=True)
  g,v=[int(z.strip()) for z in a.strip().split(',')]
  return {'gpu_util_pct':g,'vram_mib':v,'cuda_pids':[int(x) for x in b.splitlines() if x.strip()]}
 except Exception as e:return {'nvml_error':repr(e)}
def log(d):print(json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False),flush=True)
next_t=time.monotonic()
while running:
 now=time.monotonic()
 try:
  a=owner();q,paused=fifo()
  state=(a,q,paused);changed=state!=last
  poll=changed or not a or now-last_emit>=60
  n=probe() if poll and not a else {}
  b=owner() if poll else a
  consistent=a==b
  # Empty lock + zero sampled utilization + no CUDA contexts. A sampled window, not
  # a guarantee about bursts smaller than the sampling resolution.
  is_idle=consistent and not a and n.get('cuda_pids')==[] and n.get('gpu_util_pct')==0
  if is_idle:
   if idle is None:idle={'first_sample_mono_s':now,'last_sample_mono_s':now,'samples':1,'started_unix_ns':time.time_ns()}
   else:idle.update(last_sample_mono_s=now,samples=idle['samples']+1)
  elif idle is not None:
   log(dict(kind='compute_idle_sample_window_ended',ended_unix_ns=time.time_ns(),resolution_s=PERIOD,
        sampled_span_s=idle['last_sample_mono_s']-idle['first_sample_mono_s'],**idle))
   idle=None
  if poll:
   log(dict(kind='sample',unix_ns=time.time_ns(),mono_s=now,shared_lock_owner_pids=b,
       lock_stable_through_nvml=consistent,observed_cuda_idle=is_idle,queue_running=q,queue_paused=paused,**n))
   last_emit=now
  last=state
 except (OSError,ValueError,KeyError) as e:log({'kind':'observer_error','unix_ns':time.time_ns(),'error':repr(e)})
 next_t=max(next_t+PERIOD,time.monotonic()+.1)
 while running and time.monotonic()<next_t:time.sleep(min(1.,next_t-time.monotonic()))

if idle is not None:
 log(dict(kind='compute_idle_sample_window_right_censored',ended_unix_ns=time.time_ns(),resolution_s=PERIOD,
          sampled_span_s=idle['last_sample_mono_s']-idle['first_sample_mono_s'],**idle))
