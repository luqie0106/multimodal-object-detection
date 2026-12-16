"""One owner-approved K production package, under the original FIFO."""
import fcntl,importlib.util,os,shutil,signal,subprocess,sys,time,traceback
from pathlib import Path
from zipfile import ZipFile
from sealed import *

QUEUE=ROOT/'runs/ops/training-queue'
ORIGIN=RR/'ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
UNIT='mmd-'+ID+'.service'
CPU=ROOT/'runs/ops/r45-production-20261207/prodenv/bin/python'
NET=ROOT/'.r45-envs/ltdetr/bin/python'
SAM=ROOT/'.sam-envs/g1-411f0f1/venv/bin/python'
HOLDS={'rf2-full-after-irx-deferred-20261216a','ecdet-dense-a700-20261216a'}
T={'done','cancelled','skipped'};M=time.monotonic


def ready():
 p=read(SOURCE/'ready.json')
 assert RUN==ROOT/'runs/production'/ID and p['approval']==APPROVAL and p['design']==DESIGN and len(p['source'])==40
 assert set(p['files_sha'])=={'sealed.py','one_shot.py','fusion.py','window_plan.py','crop.py','geometry.py',
                             'anchor-plan.json','inputs.json','sam-contracts.json','RULES_BASE.md'}
 assert all(sha(SOURCE/k)==v for k,v in p['files_sha'].items())
 return p


def order(data,i,terminal):
 assert not data['paused'] and HOLDS<=data['task_holds'].keys()
 assert all(t['status']=='cancelled' and t['stage']==0 and not t.get('pid')
            for t in data['tasks'] if t['spec']['id'] in HOLDS)
 before={t['spec']['id']:t['status'] for t in data['tasks'][:i]}
 assert all(v in (T if terminal else T|{'running','queued'}) for v in before.values())
 assert before['z-roi-k-mature-20261216a']=='done'
 assert before['e-side-realhs-20261216a-receipt-resume']=='done'
 return {k:v for k,v in before.items() if k.startswith(('z-roi','box-aff','e-side','sib','c-near','da0','dc-r'))}


def append():
 p=ready()
 spec=importlib.util.spec_from_file_location('original_fifo',ORIGIN)
 f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
 assert f.DEFAULT==str(QUEUE)
 cmd=['/usr/bin/python3','-Bu',str(SOURCE/'one_shot.py'),'dispatch']
 task=dict(id=ID,directory=str(RUN/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
           stages=[dict(name='k_ecdet1400_hs',argv=cmd,resume_argv=cmd)],
           env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
 f.validate(task)
 with f.state(QUEUE) as data:
  assert all(t['spec']['id']!=ID for t in data['tasks'])
  # Any still-unstarted research may remain behind production; no running task moves.
  tasks=data['tasks']; at=len(tasks)
  for i,t in enumerate(tasks):
   if (t['status']=='queued' and t['stage']==0 and not t.get('pid') and
        t['spec']['id'].startswith(('c-near','ecdet-cnear','dc-r','mcf-dc'))):
    at=i;break
  before=order(data,at,False)
  atomic(RUN/'queue.json',dict(id=ID,source=p['source'],design=DESIGN,approval=APPROVAL,
         index=at,ahead=before,holds=sorted(HOLDS),task=task,no_auto_submit=True))
  tasks.insert(at,dict(spec=task,status='queued',stage=0,added=time.time()))
 print('PRODUCTION_APPENDED',ID,before,flush=True)


def dispatch():
 p=ready()
 if (RUN/'service.json').is_file():return
 note=dict(source=p['source'],unit=UNIT,started=time.time())
 try:
  with (RUN/'invoked').open('x') as f:f.write(p['source']+'\n')
  q=read(QUEUE/'state.json')
  i=next(i for i,t in enumerate(q['tasks']) if t['spec']['id']==ID and t['status']=='running')
  note['ahead']=order(q,i,True)
  assert 'MMD_GPU_LOCK_FD' not in os.environ
  other=subprocess.check_output(['systemctl','--user','list-units','--type=service','--state=running,activating',
         '--no-legend','--no-pager'],text=True,timeout=5)
  assert not any(x.split()[0].startswith('mmd-') and x.split()[0]!='mmd-training-queue.service'
         for x in other.splitlines() if x.strip()),'untracked MMD job active'
  log=RUN/'service.log';cp=','.join(map(str,sorted(os.sched_getaffinity(0))[:2]))
  props=['Type=exec','RuntimeMaxSec=2274s','TimeoutStopSec=3s','CPUAccounting=yes','MemoryAccounting=yes',
         'MemoryMax=8G','MemorySwapMax=0','CPUQuota=200%','CPUAffinity='+cp,'Nice=19','IOSchedulingClass=idle',
         'UMask=0077','TasksMax=20','KillMode=control-group','Restart=no','LimitFSIZE=1900M',
         'StandardOutput=append:'+str(log),'StandardError=append:'+str(log)]
  argv=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
        *['--property='+x for x in props],'--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONDONTWRITEBYTECODE=1',
        '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1',
        '/usr/bin/python3','-Bu',str(SOURCE/'one_shot.py'),'service']
  s=subprocess.run(argv,text=True,capture_output=True,timeout=2280)
  note.update(service_exit=s.returncode,stdout=s.stdout,stderr=s.stderr)
  z=read(RUN/'complete.json')
  assert z['source']==p['source'] and z['exit_code']==s.returncode
  note.update(outcome=z['outcome'],complete_sha=sha(RUN/'complete.json'))
 except BaseException as e:note.update(outcome='ENGINEERING_STOP',error=repr(e))
 finally:
  a=subprocess.run(['systemctl','--user','is-active',UNIT],text=True,capture_output=True,timeout=5)
  assert a.stdout.strip() not in ('active','activating','deactivating')
  note['ended']=time.time();atomic(RUN/'service.json',note);print('TERMINAL',note['outcome'],flush=True)


def service():
 p=ready()
 with (RUN/'attempt').open('x') as f:f.write(p['source']+'\n')
 t0=M();outcome='ENGINEERING_STOP';ex=None;stages={};locks={};done_pkg=None
 cg=Path('/sys/fs/cgroup')/next(k[3:].lstrip('/') for k in Path('/proc/self/cgroup').read_text().splitlines()
                                if k.startswith('0::'))
 def cpu():return int(dict(z.split() for z in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
 def disk():return sum(max(k.stat().st_size,k.stat().st_blocks*512) for k in RUN.rglob('*') if k.is_file() and not k.is_symlink())
 c0=cpu()
 def guard():
  assert M()-t0<LIM['wall_s']-5,'Wall cap'
  assert cpu()-c0<LIM['cpu_s']-5,'CPU cap'
  assert disk()<LIM['disk'],'Disk cap'
 def child(name,py,file,args=(),fd=None,deadline=None):
  start=M();c=cpu();cp=None
  n='2' if name=='crop' else '1'
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='0' if fd is not None else '',
           PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE='1',HF_HUB_DISABLE_TELEMETRY='1',
           NUMBA_CACHE_DIR=str(RUN/'cache'))
  for k in ('OMP','MKL','OPENBLAS','NUMEXPR','NUMBA'):env[k+'_NUM_THREADS']=n
  if fd is not None:
   env.update(MMD_GPU_LOCK_FD=str(fd),K_SAM_DEADLINE=str(deadline),K_STAGE_DEADLINE=str(deadline))
  argv=[py,'-Bu',SOURCE/file,*args]
  if fd is None:argv=['taskset','-c',str(min(os.sched_getaffinity(0))),*argv]
  try:
   guard()
   with (RUN/(name+'.log')).open('xb') as fh:
    cp=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=fh,stderr=subprocess.STDOUT,start_new_session=True,
                        pass_fds=() if fd is None else (fd,))
    try:
     while cp.poll() is None:
      guard()
      if deadline is not None and M()>deadline-3:raise TimeoutError(name+' GPU cap')
      time.sleep(.35)
    finally:
     if cp.poll() is None:
      os.killpg(cp.pid,signal.SIGTERM)
      try:cp.wait(.65)
      except subprocess.TimeoutExpired:os.killpg(cp.pid,signal.SIGKILL);cp.wait(1)
   assert cp.returncode==0,f'{name} exited {cp.returncode}'
  finally:
   stages[name]=dict(exit=None if cp is None else cp.returncode,wall_s=M()-start,cpu_s=cpu()-c)
   atomic(RUN/'stages.json',stages)
 def gpu(name,py,file,args,limit):
  with LOCK.open('r+b') as fd:
   fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
   begun=M()
   try:
    d=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=name','--format=csv,noheader'],text=True,timeout=5)
    assert '5050' in d
    yes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=5)
    assert not yes.strip(),'GPU incumbent'
    child(name,py,file,args,fd=fd.fileno(),deadline=begun+limit)
   finally:
    locks[name]=M()-begun
    fcntl.flock(fd,fcntl.LOCK_UN)
  assert locks[name]<=limit and sum(locks.values())<=LIM['gpu_total_s']
 def stop(sig,_):raise InterruptedError(sig)
 signal.signal(signal.SIGTERM,stop)
 try:
  assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'MMD_GPU_LOCK_FD' not in os.environ
  assert int((cg/'memory.max').read_text())==LIM['memory'] and int((cg/'memory.swap.max').read_text())==0
  assert shutil.disk_usage(RUN).free>=LIM['disk']+(512<<20)
  assert subprocess.check_output(['loginctl','show-user',str(os.getuid()),'-p','Linger','--value'],text=True).strip()=='yes'
  child('anchor_txt',SAM,'geometry.py',('anchor',))
  child('anchor_s0',CPU,'fusion.py',('anchor',))
  child('k_plan',CPU,'window_plan.py')
  gpu('crop',NET,'crop.py',(),LIM['k_gpu_s'])
  child('fusion',CPU,'fusion.py',('treatment',))
  gpu('sam',SAM,'geometry.py',('sam',),LIM['sam_gpu_s'])
  child('emit_and_validate',SAM,'geometry.py',('emit',))
  k=read(RUN/'package.json');z=RUN/'delivery/results.zip'
  assert k['zip_sha256']==sha(z) and k['images']==1000 and k['classes']==12 and k['max_rows']<=100
  assert not k['submitted'] and k['crc_pass'] and not (RUN/'delivery/pending.zip').exists()
  assert len(list((RUN/'delivery').iterdir()))==1
  with ZipFile(z) as a:assert len(a.namelist())==1000 and a.testzip() is None
  assert k['changed_final_images']>0 and sha(ROOT/LEFT['zip_hs'])==ANCHOR
  guard();done_pkg=k;outcome='COMPLETE'
 except BaseException as e:
  ex=repr(e);traceback.print_exc()
 finally:
  fs=('anchor.json','anchor_fusion.json','windows.json','crop_admission.json','crop.json','crops.jsonl.gz',
      'crops-incomplete.jsonl.gz','fusion.json','k_production_s0.json.gz','sam_admission.json','sam.json','package.json',
      'delivery/results.zip')
  sums={k:sha(RUN/k) for k in fs if (RUN/k).is_file()}
  if outcome=='COMPLETE':
   try:guard()
   except AssertionError as e:outcome='ENGINEERING_STOP';done_pkg=None;ex=repr(e)
  atomic(RUN/'complete.json',dict(source=p['source'],approval=APPROVAL,design=DESIGN,outcome=outcome,
         error=ex,exit_code=int(outcome!='COMPLETE'),limits=LIM,stages=stages,package=done_pkg,
         cpu_core_seconds=cpu()-c0,wall_seconds=M()-t0,gpu_seconds_per_phase=locks,
         gpu_lock_seconds=sum(locks.values()),memory_peak=int((cg/'memory.peak').read_text()),swap_max=0,
         disk_bytes=disk(),no_auto_submit=True,assets=sums))
 raise SystemExit(int(outcome!='COMPLETE'))


if __name__=='__main__':{'append':append,'dispatch':dispatch,'service':service}[sys.argv[1]]()
