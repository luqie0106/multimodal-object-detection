"""Original FIFO with an independent one-shot systemd cgroup and shared GPU lock."""
import fcntl,importlib.util,os,signal,subprocess,sys,time,traceback
from pathlib import Path
from contract import *

QUEUE=ROOT/'runs/ops/training-queue'
ORIGIN=RR/'ecdet_long_20261211/deploy-084103b/research/serial_queue/queue.py'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
UNIT='mmd-'+ID+'.service';M=time.monotonic
HOLDS={'ecdet-dense-a700-20261216a','rf2-full-after-irx-deferred-20261216a'}
T={'done','cancelled','skipped'}
# The actual initial read-only identity check used 1.30 kernel-s and 2.44 elapsed; charge upward.
PRE_CPU=2.;PRE_WALL=3.


def ready():
 p=read(SRC/'ready.json')
 assert JOB==RR/ID and p['approval']==APPROVAL and p['basis']==PROTOCOL and len(p['source'])==40
 assert set(p['files_sha'])=={'one_shot.py','contract.py','crop.py','prep_score.py'}
 assert all(sha(SRC/k)==v for k,v in p['files_sha'].items())
 return p


def order(data,i,terminal):
 assert not data['paused'] and HOLDS<=data['task_holds'].keys()
 assert all(t['status']=='cancelled' and t['stage']==0 and not t.get('pid')
            for t in data['tasks'] if t['spec']['id'] in HOLDS)
 seq={t['spec']['id']:t['status'] for t in data['tasks'][:i]}
 assert all(v in (T if terminal else T|{'queued','running'}) for v in seq.values())
 assert seq['z-roi-b700-20261216a-cpu-score']=='done'
 return {k:v for k,v in seq.items() if k.startswith(('z-roi','sib','da0','e-side','cnear','c-near'))}


def append():
 report=ready()
 spec=importlib.util.spec_from_file_location('original_fifo',ORIGIN)
 fifo=importlib.util.module_from_spec(spec);spec.loader.exec_module(fifo)
 assert fifo.DEFAULT==str(QUEUE)
 argv=['/usr/bin/python3','-Bu',str(SRC/'one_shot.py'),'dispatch']
 x=dict(id=ID,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
        stages=[dict(name='k_mature_locked',argv=argv,resume_argv=argv)],
        env=dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
 fifo.validate(x)
 with fifo.state(QUEUE) as data:
  assert all(t['spec']['id']!=ID for t in data['tasks'])
  ahead=order(data,len(data['tasks']),False)
  write(JOB/'queue.json',dict(id=ID,source=report['source'],approval=APPROVAL,holds=sorted(HOLDS),ahead=ahead,spec=x))
  data['tasks'].append(dict(spec=x,status='queued',stage=0,added=time.time()))
 print('APPENDED',ID,ahead,flush=True)


def dispatch():
 if (JOB/'service.json').is_file():return
 p=ready()
 note=dict(source=p['source'],unit=UNIT,started=time.time())
 try:
  with (JOB/'invoked').open('x') as f:f.write(p['source']+'\n')
  data=read(QUEUE/'state.json')
  i=next(i for i,t in enumerate(data['tasks']) if t['spec']['id']==ID and t['status']=='running')
  note['ahead']=order(data,i,True)
  assert 'MMD_GPU_LOCK_FD' not in os.environ
  other=subprocess.check_output(['systemctl','--user','list-units','--type=service','--state=running,activating',
         '--no-legend','--no-pager'],text=True,timeout=5)
  assert not any(x.split()[0].startswith('mmd-') and x.split()[0]!='mmd-training-queue.service'
         for x in other.splitlines() if x.strip()),'non-FIFO MMD job active'
  cores=','.join(map(str,sorted(os.sched_getaffinity(0))[:2]));log=JOB/'service.log'
  props=['Type=exec','RuntimeMaxSec=892s','TimeoutStopSec=2s','CPUAccounting=yes','MemoryAccounting=yes',
        'MemoryMax=8G','MemorySwapMax=0','CPUQuota=200%','CPUAffinity='+cores,'Nice=19','IOSchedulingClass=idle',
        'UMask=0077','TasksMax=18','KillMode=control-group','Restart=no','LimitFSIZE=650M',
        'StandardOutput=append:'+str(log),'StandardError=append:'+str(log)]
  argv=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
        *['--property='+x for x in props], '--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONDONTWRITEBYTECODE=1',
        '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1','/usr/bin/python3','-Bu',
        str(SRC/'one_shot.py'),'service']
  rc=subprocess.run(argv,capture_output=True,text=True,timeout=898)
  note.update(exit=rc.returncode,stdout=rc.stdout,stderr=rc.stderr)
  x=read(JOB/'complete.json');assert x['source']==p['source'] and x['exit_code']==rc.returncode
  note.update(outcome=x['outcome'],decision=x['decision'],complete_sha=sha(JOB/'complete.json'))
 except BaseException as e:
  note.update(outcome='ENGINEERING_STOP',error=repr(e))
 finally:
  p=subprocess.run(['systemctl','--user','is-active',UNIT],capture_output=True,text=True,timeout=5)
  assert p.stdout.strip() not in ('active','activating','deactivating')
  note['ended']=time.time()
  write(JOB/'service.json',note)
  print('TERMINAL',note['outcome'],flush=True)


def service():
 src=ready()
 with (JOB/'attempt').open('x') as f:f.write(src['source']+'\n')
 start=M();outcome='ENGINEERING_STOP';error=None;decision=None;stages={};g=0.
 cg=Path('/sys/fs/cgroup')/next(x[3:].lstrip('/') for x in
               Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
 def cpu():return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
 def disk():return sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in JOB.rglob('*') if p.is_file() and not p.is_symlink())
 c0=cpu()
 def guard():
  assert M()-start+PRE_WALL<LIMIT['wall_s']-4,'wall guard'
  assert cpu()-c0+PRE_CPU<LIMIT['cpu_s']-3,'CPU guard'
  assert disk()<LIMIT['disk'],'disk guard'
 def call(key,binary,file,args=(),deadline=None):
  begin=M();cc=cpu();env=os.environ.copy()
  gpu=deadline is not None
  env['CUDA_VISIBLE_DEVICES']='0' if gpu else ''
  env.update(K_GPU_DEADLINE=str(deadline),K_WALL_DEADLINE=str(start+LIMIT['wall_s']-PRE_WALL),
             K_CGROUP=str(cg),K_CPU0=str(c0-PRE_CPU),NUMBA_CACHE_DIR=str(JOB/'cache'))
  for s in ('OMP','OPENBLAS','MKL','NUMEXPR','NUMBA'):env[s+'_NUM_THREADS']='2' if gpu else '1'
  argv=[binary,'-Bu',SRC/file,*args]
  if not gpu:argv=['taskset','-c',str(min(os.sched_getaffinity(0))),*argv]
  p=None
  try:
   guard()
   with (JOB/(key+'.log')).open('xb') as out:
    p=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
    try:
     while p.poll() is None:
      guard()
      if gpu and M()>deadline-1.5:raise TimeoutError('GPU hard guard')
      time.sleep(.25)
    finally:
     if p.poll() is None:
      os.killpg(p.pid,signal.SIGTERM)
      try:p.wait(.3)
      except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait(1)
   assert p.returncode==0,f'{key} exited {p.returncode}'
  finally:stages[key]=dict(exit=None if p is None else p.returncode,wall_s=M()-begin,cpu_s=cpu()-cc)
 def handle(sig,_):raise InterruptedError(sig)
 signal.signal(signal.SIGTERM,handle)
 try:
  assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'MMD_GPU_LOCK_FD' not in os.environ
  assert int((cg/'memory.max').read_text())==LIMIT['memory'] and int((cg/'memory.swap.max').read_text())==0
  call('prepare',CPU,'prep_score.py',('prepare',))
  q=read(JOB/'windows.json')
  if not q['routed']:
   outcome='COMPLETE';decision='STOP_NO_SUPPORT'
   write(JOB/'report.json',dict(decision=decision,detail='No valid parent anchor; K identical to REF.'))
  else:
   with LOCK.open('r+b') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    begin=M()
    try:
     busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=5)
     assert not busy.strip(),'GPU occupied outside FIFO'
     call('crop',GPU,'crop.py',deadline=begin+LIMIT['gpu_s'])
    finally:
     g=M()-begin;fcntl.flock(lock,fcntl.LOCK_UN)
   assert g<=LIMIT['gpu_s']
   call('score',CPU,'prep_score.py',('score',))
   decision=read(JOB/'report.json')['decision'];assert decision in ('STOP','MATURE_CONFIRMED_PROPOSAL_ONLY')
   outcome='COMPLETE'
  guard()
 except BaseException as e:
  outcome='ENGINEERING_STOP';decision=None;error=repr(e);traceback.print_exc()
 finally:
  a=('identity.json','windows.json','metadata.json','parents.pkl','admission.json','parity.json','crops.jsonl.gz',
      'crops-incomplete.jsonl.gz','forward.json','report.json','ap_arrays.npz','formal.json.gz','ledger.json.gz')
  sums={k:sha(JOB/k) for k in a if (JOB/k).is_file()}
  if outcome=='COMPLETE':
   try:guard()
   except AssertionError as e:outcome='ENGINEERING_STOP';decision=None;error=repr(e)
  write(JOB/'complete.json',dict(source=src['source'],approval=APPROVAL,basis=PROTOCOL,outcome=outcome,decision=decision,
        error=error,exit_code=int(outcome!='COMPLETE'),limits=LIMIT,stages=stages,
        cpu_core_seconds=cpu()-c0+PRE_CPU,wall_seconds=M()-start+PRE_WALL,gpu_lock_seconds=g,
        memory_peak=int((cg/'memory.peak').read_text()),swap=0,disk_bytes=disk(),assets=sums))
 raise SystemExit(int(outcome!='COMPLETE'))


if __name__=='__main__':{'append':append,'dispatch':dispatch,'service':service}[sys.argv[1]]()
