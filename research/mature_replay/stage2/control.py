from pathlib import Path
import contextlib, hashlib, json, os, sys, subprocess, time, signal, shutil, traceback, fcntl, importlib.util
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[3]
Q=ROOT/'runs/ops/training-queue'
FIFO=ROOT/'runs/research/ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
PY=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
ID='mature-endpoints-stage2-20261217a'; UNIT='mmd-'+ID+'.service'
AUTH='Sentinel_ab1c6c307a948191a5a64c51f35e80c5'
LIMIT=dict(gpu_s=1800.,cpu_s=6000.,wall_s=5400.,ram=8<<30,vram_mib=7168.,disk=4<<30)
M=time.monotonic
GPU_PLAN=[('dense','primary',210),('rf','primary',180),('dcr','secondary',250),('cmga','secondary',360),('q','secondary',170),('g','secondary',250)]
# Cached prerequisites are reused CPU-only before GPU. Primary group scored as soon as sealed.
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,v):
 p=p if p.is_absolute() else HERE/p
 t=p.with_name(p.name+'.new');t.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');t.replace(p)
def check_source():
 m=read(HERE/'source.json')
 assert m['approval']==AUTH and all(sha(HERE/k)==v for k,v in m['sha256'].items())
 return m
def call(*cmd,timeout=5):
 return subprocess.check_output(cmd,text=True,timeout=timeout).strip()
def append():
 m=check_source()
 f=importlib.util.spec_from_file_location('old_fifo',FIFO);q=importlib.util.module_from_spec(f);f.loader.exec_module(q)
 assert q.DEFAULT==str(Q) and q.GPU_LOCK==str(LOCK)
 assert call('systemctl','--user','is-active','mmd-training-queue.service')=='active'
 assert call('loginctl','show-user',str(os.getuid()),'-p','Linger','--value')=='yes'
 cmd=['/usr/bin/python3','-Bu',str(HERE/'control.py'),'dispatch']
 task=dict(id=ID,directory=str(HERE/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
           stages=[dict(name='evaluate_existing_a700_endpoints',argv=cmd,resume_argv=cmd)],
           env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
 q.validate(task)
 with q.state(Q) as state:
  assert not state['paused'],'existing FIFO paused'
  assert not any(t['spec']['id']==ID for t in state['tasks'])
  ahead={t['spec']['id']:t['status'] for t in state['tasks'] if t['status'] in ('queued','running')}
  prior={t['spec']['id']:t['status'] for t in state['tasks'] if t['spec']['id'] in (
   'w-only-top200-realhs-20261217a','hx-top200-realhs-20261217a')}
  assert len(prior)==2 and all(v not in ('failed','interrupted') for v in prior.values()),prior
  state['tasks'].append(dict(spec=task,status='queued',stage=0,added=time.time()))
  write(Path('queued.json'),dict(approval=AUTH,unit=UNIT,systemd_supervisor='mmd-training-queue.service',
                  queue_index=len(state['tasks'])-1,prerequisites=prior,pending_before=ahead,task=task,source=m,at=time.time()))
 print('PERSISTENT_FIFO_APPENDED',ID,prior,ahead,flush=True)
def dispatch():
 m=check_source()
 if (HERE/'dispatch.json').exists(): return
 note=dict(approval=AUTH,unit=UNIT,begin=time.time())
 try:
  state=read(Q/'state.json')
  assert [t['spec']['id'] for t in state['tasks'] if t['status']=='running']==[ID],'not FIFO owner'
  assert 'MMD_GPU_LOCK_FD' not in os.environ and os.environ['CUDA_VISIBLE_DEVICES']==''
  with (HERE/'dispatch.claim').open('x') as f:f.write(sha(HERE/'source.json')+'\n')
  p=['Type=exec','TimeoutStopSec=4s','RuntimeMaxSec=5400s','CPUAccounting=yes','MemoryAccounting=yes',
     'MemoryMax=8G','MemorySwapMax=0','CPUQuota=200%','CPUAffinity=6 7','Nice=19','IOSchedulingClass=idle',
     'UMask=0077','TasksMax=55','KillMode=control-group','Restart=no','LimitFSIZE=1024M',
     'StandardOutput=append:'+str(HERE/'service.log'),'StandardError=append:'+str(HERE/'service.log')]
  argv=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
        *['--property='+v for v in p],'--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONDONTWRITEBYTECODE=1',
        '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1','/usr/bin/python3','-Bu',str(HERE/'control.py'),'service']
  ex=subprocess.run(argv,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5410)
  note.update(exit=ex.returncode,stdout=ex.stdout,stderr=ex.stderr)
  result=read(HERE/'complete.json')
  note.update(result=result['result'],receipt_sha256=sha(HERE/'complete.json'))
 except BaseException as e:
  traceback.print_exc();note.update(result='ENGINEERING_STOP',error=repr(e))
 finally:
  if call('systemctl','--user','show',UNIT,'-p','ActiveState','--value') in ('active','activating','deactivating'):
   raise RuntimeError('unit still active; refuse to release queue')
  note['end']=time.time();write(Path('dispatch.json'),note);print('FIFO_TERMINAL',note,flush=True)
def service():
 m=check_source()
 with (HERE/'service.claim').open('x') as f:f.write(sha(HERE/'source.json')+'\n')
 cg=Path('/sys/fs/cgroup')/next(l[3:].lstrip('/') for l in Path('/proc/self/cgroup').read_text().splitlines() if l.startswith('0::'))
 def cpu():
  u=dict(l.split() for l in (cg/'cpu.stat').read_text().splitlines())
  return int(u['usage_usec'])/1e6
 def disk():
  return sum(max(f.stat().st_blocks*512,f.stat().st_size) for f in HERE.rglob('*') if f.is_file() and not f.is_symlink())
 def sample_gpu():
  data=call('nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits',timeout=3)
  procs=[]
  for ln in data.splitlines():
   pid,mem=ln.split(',',1)
   try:link=Path('/proc',pid.strip(),'cgroup').read_text()
   except FileNotFoundError:continue
   p=next((l[3:].lstrip('/') for l in link.splitlines() if l.startswith('0::')),'')
   assert Path('/sys/fs/cgroup')/p==cg or cg in (Path('/sys/fs/cgroup')/p).parents,('external GPU context',pid)
   procs.append((int(pid),int(mem.strip())))
  return sum(m for _,m in procs)
 start=M();cpu0=cpu();sz0=disk(); charged={};summary={};phase='initial';errors=[]
 def guard(pad=4):
  assert M()-start<LIMIT['wall_s']-pad,'90 min service wall cap'
  assert cpu()-cpu0<LIMIT['cpu_s']-pad,'100 core-min service cap'
  assert disk()-sz0<LIMIT['disk'],'4 GiB added output cap'
  assert sum(charged.values())<LIMIT['gpu_s'],'30 min GPU lock cap'
 def launch(name,args,gpu=False,limit=None,fd=None):
  t=M();c=cpu();child=None;peak=0.;err=None
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='0' if gpu else '',PYTHONPATH=str(ROOT),
     NUMBA_CACHE_DIR=str(HERE/'jit'),HF_HUB_DISABLE_TELEMETRY='1')
  for k in ('OMP','MKL','OPENBLAS','BLIS','NUMBA','NUMEXPR'):env[k+'_NUM_THREADS']='1'
  if fd is not None:env.update(MMD_GPU_LOCK_FD=str(fd),MMD_GPU_DEADLINE=str(limit))
  try:
   guard()
   cmd=[str(x) for x in (args if gpu else ['taskset','-c','6',*args])]
   with (HERE/(name+'.log')).open('xb') as dst:
    child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=dst,stderr=subprocess.STDOUT,start_new_session=True,
      pass_fds=(fd,) if fd is not None else ())
    try:
     next_sample=t
     while child.poll() is None:
      now=M();guard()
      if gpu:
       assert now<limit-3,'per-group or cumulative GPU cap'
       if now>=next_sample:
        peak=max(peak,sample_gpu());assert peak<=LIMIT['vram_mib'],('GPU process VRAM cap MiB',peak)
        next_sample=now+2.0
      time.sleep(.3)
    finally:
     if child.poll() is None:
      os.killpg(child.pid,signal.SIGTERM)
      try:child.wait(.55)
      except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(1)
   assert child.returncode==0,('formal group process exit',child.returncode)
  except Exception as e:
   err=repr(e);print('GROUP_STOP',name,err,flush=True)
  finally:
   rec=dict(name=name,error=err,exit=None if child is None else child.returncode,
           cpu_s=cpu()-c,wall_s=M()-t,process_peak_gpu_mib=peak)
   summary[name]=rec
   write(Path('phases.json'),summary)
   print('PHASE',json.dumps(rec),flush=True)
  return err is None
 def gpu(group,flavor,upper):
  guard()
  remaining=LIMIT['gpu_s']-sum(charged.values())
  if remaining<upper:return False
  assert fcntl.LOCK_EX
  with LOCK.open('r+b') as fd:
   fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
   begun=M()
   try:
    assert '5050' in call('nvidia-smi','--id=0','--query-gpu=name','--format=csv,noheader')
    assert sample_gpu()==0,'nonempty GPU at lock admission'
    cmd=(['.r45-envs/ltdetr/bin/python' if group=='dense' else '.r45-envs/rfdetr-lowenc/bin/python',
          '-Bu',HERE/'primary.py','DENSE' if group=='dense' else 'RF1'] if flavor=='primary' else
         ['/bin/bash', HERE/'export-secondary.sh',group])
    return launch('export-'+group,cmd,True,begun+min(upper,remaining),fd.fileno())
   finally:
    charged[group]=M()-begun
    write(Path('gpu-lock.json'),charged)
 def score(g):return launch('score-'+g,[PY,'-Bu',HERE/'score.py',g])
 verdict='ENGINEERING_STOP'
 try:
  assert int((cg/'memory.max').read_text())==LIMIT['ram'] and (cg/'memory.swap.max').read_text().strip()=='0'
  assert os.sched_getaffinity(0)=={6,7}
  assert shutil.disk_usage(HERE).free>=LIMIT['disk']+(256<<20)
  signal.signal(signal.SIGTERM,lambda s,f:(_ for _ in ()).throw(InterruptedError(s)))
  write(Path('admitted.json'),dict(approval=AUTH,unit=UNIT,source_sha=sha(HERE/'source.json'),cap=LIMIT,
      cpus=sorted(os.sched_getaffinity(0)),nice=os.getpriority(os.PRIO_PROCESS,0),swap=0,start=time.time()))
  # Stage cached D_A directly; no unneeded inference. If unavailable, mature arms remain independently valid.
  assert all((HERE/'exports'/k/'native.meta.json').is_file() for k in ('F_A','RF0','D_A')),'missing already checked primary caches'
  prim={}
  for group,flavor,u in GPU_PLAN[:2]:
   phase=group
   try:prim[group]=gpu(group,flavor,u)
   except Exception as e:errors.append(f'{group}: {e!r}');prim[group]=False
  if all(prim.values()):score('primary')
  else:
   for group,ok in prim.items():
    if ok:score(group)
  for group,flavor,u in GPU_PLAN[2:]:
   guard();phase=group
   if LIMIT['gpu_s']-sum(charged.values())<u:
    errors.append(group+': cumulative GPU budget remaining below fixed group ceiling');break
   try:
    if gpu(group,flavor,u):score(group)
   except Exception as e:
    errors.append(f'{group}: {e!r}');print('GROUP_EXCEPTION',group,repr(e),flush=True)
  expected={'primary','dcr','cmga','q','g'}
  ready={p.name.removesuffix('-metrics.json') for p in (HERE/'results').glob('*-metrics.json')}
  verdict=('COMPLETE' if expected<=ready else ('PARTIAL' if ready else 'ENGINEERING_STOP'))
 except BaseException as e:
  traceback.print_exc();errors.append(f'{phase}: {e!r}')
 finally:
  evidence={str(p.relative_to(HERE)):sha(p) for p in HERE.glob('results/*.json')}
  native={str(p.relative_to(HERE)):sha(p) for p in HERE.glob('exports/*/native.meta.json')}
  write(Path('complete.json'),dict(approval=AUTH,unit=UNIT,result=verdict,limits=LIMIT,
     cpu_core_seconds=cpu()-cpu0,gpu_lock_seconds=sum(charged.values()),gpu_seconds=charged,wall_seconds=M()-start,
     ram_peak=int((cg/'memory.peak').read_text()),memory_events=(cg/'memory.events').read_text(),
     swap_peak=(cg/'memory.swap.peak').read_text().strip() if (cg/'memory.swap.peak').exists() else 'max=0',
     new_disk=disk()-sz0,phases=summary,errors=errors,asset_sha=evidence,native_sha=native,
     no_retraining=True,no_test1000=True,no_production=True))
  print('STAGE2_TERMINAL',verdict,errors,flush=True)
 raise SystemExit(verdict=='ENGINEERING_STOP')
if __name__=='__main__':
 {'append':append,'dispatch':dispatch,'service':service}[sys.argv[1]]()
