"""Existing persistent FIFO q add. Only isolated systemd service acquires shared GPU lock."""
from common import *
import subprocess as sp, time, sys, signal, fcntl, traceback
ID=JOB.name; UNIT='mmd-'+ID
MEM=7*(1<<30); DISK=1<<30; GPU=1200; CPU_S=2100; WALL=2100; VRAM=int(5.5*(1<<30))
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
def call(*args):return sp.check_output(args,text=True,timeout=10).strip()
def verify(tag):
 assert sha(JOB/'frozen.json')==tag
 v=read(JOB/'frozen.json');assert v['approval']==AUTH
 assert all(sha(JOB/p)==h for p,h in v['sha256'].items())
 return v
def enroll():
 assert call('systemctl','--user','is-active','mmd-training-queue.service')=='active'
 assert call('loginctl','show-user',str(os.getuid()),'-p','Linger','--value')=='yes'
 pre=read(JOB/'preflight.json');assert pre['status']=='COMPLETE'
 pre_total=read(JOB/'prep-resource.json')
 assert pre_total['cpu_s']<CPU_S and pre_total['wall_s']<WALL
 save(JOB/'frozen.json',dict(approval=AUTH,sha256={p:sha(JOB/p) for p in ('PROTOCOL.md','deploy.py','rp9.py','common.py','score.py','preflight.json','prep-resource.json')},prep=pre_total))
 tag=sha(JOB/'frozen.json')
 run=['/usr/bin/systemd-run','--user','--wait','--unit='+UNIT,'--service-type=exec',
      '-p','RuntimeMaxSec='+str(max(1,int(WALL-pre_total['wall_s'])))+'s','-p','MemoryMax=7G','-p','MemorySwapMax=0','-p','CPUQuota=100%',
      '-p','TimeoutStopSec=4s','-p','Nice=19','-p','IOSchedulingClass=idle','-p','UMask=0077',
      '-p','Restart=no','-p','KillMode=control-group','-p','CPUAccounting=yes','-p','MemoryAccounting=yes',
      '-p','StandardOutput=append:'+str(JOB/'service.log'),'-p','StandardError=append:'+str(JOB/'service.log'),
      '--working-directory='+str(ROOT),'--setenv=CUDA_VISIBLE_DEVICES=',
      '/usr/bin/python3','-Bu',str(JOB/'deploy.py'),'service',tag]
 spec=dict(id=ID,authorized=True,authorization=AUTH,gpu=False,directory=str(JOB/'fifo'),cwd=str(ROOT),
        terminal_receipt=str(JOB/'complete.json'),resource_envelope=dict(gpu_s=GPU,cpu_core_s=CPU_S,service_wall_s=WALL,
        memory_bytes=MEM,reserved_bytes=VRAM,disk_bytes=DISK,swap_max=0),
        stages=[dict(name='rp9_frozen',argv=run,resume_argv=run)],env=dict(CUDA_VISIBLE_DEVICES=''))
 save(JOB/'descriptor.json',spec)
 print(call(str(Q/'q'),'add',str(JOB/'descriptor.json')),flush=True)
 q=read(Q/'state.json')
 ix=next(i for i,s in enumerate(q['tasks'],1) if s['spec']['id']==ID)
 save(JOB/'queued.json',dict(index=ix,status=q['tasks'][ix-1]['status'],approval=AUTH,manifest_sha256=tag,spec=spec))
 print('FIFO_APPENDED',ix,tag,flush=True)
def service(tag):
 t0=time.monotonic(); phases={}; gpu_s=0.; out='ENGINEERING_STOP'; err=None
 if (JOB/'complete.json').is_file():return 0
 cg=Path('/sys/fs/cgroup')/next(x[3:].strip().lstrip('/') for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
 def cpu():return int(dict(x.split() for x in (cg/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
 if sys.argv[1]=='probe':
  assert cg.name==UNIT+'.service' and int((cg/'memory.max').read_text())==MEM and (cg/'memory.swap.max').read_text().strip()=='0'
  assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and cpu()>=0
  print('cgroup path validated',cg.name,flush=True);return 0
 def disk():return sum(p.stat().st_size for p in JOB.rglob('*') if p.is_file() and not p.is_symlink())
 c0=cpu();pre={'cpu_s':0.,'wall_s':0.}
 def guard(end):
  assert time.monotonic()<min(end,t0+WALL-pre['wall_s'])-5,'time ceiling'
  assert cpu()-c0+pre['cpu_s']<CPU_S-3,'cpu ceiling'
  assert disk()<DISK-4*(1<<20),'disk ceiling'
 def stage(name,runner,script,end,fd=None,args=()):
  t=time.monotonic();c=cpu();p=None
  env={**os.environ,'CUDA_VISIBLE_DEVICES':'0' if fd is not None else '',
       'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMBA_NUM_THREADS':'1'}
  if fd is not None:env.update(MMD_GPU_LOCK_FD=str(fd),RP9_GPU_DEADLINE=str(end))
  try:
   with (JOB/(name+'.log')).open('xb') as f:
    p=sp.Popen([str(runner),'-Bu',str(JOB/script),*args],cwd=ROOT,env=env,stdout=f,stderr=sp.STDOUT,start_new_session=True,
      pass_fds=() if fd is None else (fd,))
    while p.poll() is None:
     guard(end);time.sleep(.35)
   assert p.returncode==0,(name,p.returncode)
  finally:
   if p is not None and p.poll() is None:
    os.killpg(p.pid,signal.SIGTERM)
    try:p.wait(timeout=.7)
    except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
   phases[name]=dict(cpu_s=cpu()-c,wall_s=time.monotonic()-t,exit_code=None if p is None else p.returncode)
 def stopping(*args):raise InterruptedError('systemd signal')
 signal.signal(signal.SIGTERM,stopping)
 try:
  pre=verify(tag)['prep']
  assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ
  assert [a['spec']['id'] for a in read(Q/'state.json')['tasks'] if a['status']=='running']==[ID]
  assert int((cg/'memory.max').read_text())==MEM and (cg/'memory.swap.max').read_text().strip()=='0'
  with (JOB/'attempt').open('x') as f:f.write(tag+'\n')
  with LOCK.open('r+') as f:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   t=time.monotonic()
   try:
    assert '5050' in call('nvidia-smi','--id=0','--query-gpu=name','--format=csv,noheader')
    assert not call('nvidia-smi','--query-compute-apps=pid','--format=csv,noheader')
    stage('train-export',TORCH,'rp9.py',t+GPU,f.fileno(),('gpu',))
   finally:gpu_s=time.monotonic()-t
  assert gpu_s<=GPU
  stage('score',CPU,'score.py',t0+WALL-pre['wall_s'])
  assert set(read(JOB/'scores.json')['scores'])=={'W0','native','W0+RP9'}
  guard(t0+WALL);out='COMPLETE'
 except BaseException as e:
  traceback.print_exc();err=repr(e)
 finally:
  assets={f.name:sha(f) for f in (JOB/'native.json',JOB/'scores.json',JOB/'admission32.json') if f.is_file()}
  save(JOB/'complete.json',dict(outcome=out,error=err,approval=AUTH,manifest_sha256=tag,phases=phases,
       gpu_lock_s=gpu_s,cpu_core_s=cpu()-c0+pre['cpu_s'],wall_s=time.monotonic()-t0+pre['wall_s'],
       prep=pre,bytes=disk(),peak_bytes=int((cg/'memory.peak').read_text()),swap_bytes=int((cg/'memory.swap.current').read_text()),
       assets=assets,test1000=False,h600=False))
 return 0  # record engineering STOP in terminal receipt instead of pausing other authorized jobs
if __name__=='__main__':
 if sys.argv[1]=='queue':enroll()
 else:raise SystemExit(service(sys.argv[2]))
