"""Launch one isolated, budgeted EE continuation through the existing queue. Never edits it."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path("/home/luqie/projects/mmd")
R=ROOT/'runs/research'
PR=R/'mtpd-native-20261217a-recovery'
LEG=PR/'formal'
RUN=R/'mtpd-native-20261218a-ee-resume'
UNIT='mmd-mtpd-native-ee-20261218a.service'
DEP=RUN/'source'
OUT=RUN/'formal'
PY=ROOT/'.r45-envs/ltdetr/bin/python'
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
OLD_DATA=ROOT/'runs/ops/heterogeneous-kd-20261210'
HELP=ROOT/'runs/ops/recovery-memory-v1-20261218a/admission.py'
HELP_SHA='8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042'
AUTH='Sentinel_a40ea253da3c819184e17573b261a483'
OLD_LAST='91a1061799b22d4c36eaf16cdbf70acba4478d37420e63a883cc8042b6250ea7'
OLD_DONE='3babc6ee70c8eca00e9ef138ddf9f5fea2dcd5e94dad748586b692a224e357e5'
OLD_SUM={'CE':'508f5b7f97bed6c3b7cb1c3da7b89bcf6522ef80f0ff65870ab710a3ff52de96',
         'EC':'dcc8a513ada03b43355692f6f335912115659a7b724e46a35a7aeb39ca600076'}
OLD_EMA={'CE':'c069ef828e5793c7418cf674d819d39b884aba27c62957fa5aeac2e638f6a91d',
         'EC':'766f172cd46af9cbf19e938e72680c3de02ae41e659a3b290caa8183125e97a4'}
OLD_EXP='26a38b4f027be584fcc299f23e7d8e3d165c719c7cb8224ddcf83c793d4eeb02'
OLD_SCORE='8c57e964603fdcd94883acd44d779b278a7be250d8be2dfd1e3a80e4ee4736f3'
ORDER='4ae233da8035a38cc42fd20a3ad2b3c5762f03b60f400fd598ac9edee4eb0da2'
G=1<<30
ORIG=dict(gpu_s=3600.,cpu_s=4200.,wall_s=5100.,disk_bytes=4*G)
# Round up all isolated copy/verification/checkpoint-inspection work; do not reset original costs.
PREP_CPU_CEIL=18.0
PREP_WALL_CEIL=35.0
ARMS=('CE','EC','EE')
PERMIT=RUN/'permit.json'
CMD=Path(__file__).resolve()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def checked(p,h):
 if sha(p)!=h:raise ValueError('SHA mismatch: '+str(p))
 return p
def read(p):return json.loads(p.read_text())
def write(p,obj):
 q=p.with_suffix('.tmp')
 with q.open('x') as f:
  json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 q.replace(p)
def append(p,obj):
 with p.open('a') as f:f.write(json.dumps(obj,allow_nan=False)+'\n')
def mod(p,name):
 s=importlib.util.spec_from_file_location(name,p)
 m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
 return m
def guard():return mod(checked(HELP,HELP_SHA),'shared_memory')
def base():
 p=read(checked(LEG/'complete.json',OLD_DONE));assert p['outcome']=='ENGINEERING_STOP' and p['error']=="AssertionError(('EE-train', 1))"
 return dict(gpu_s=p['gpu_wrapper_charged_s'],cpu_s=p['cpu_core_seconds'],wall_s=p['wall_s'],disk_bytes=p['disk_bytes'])
def permit(expected):
 p=read(checked(PERMIT,expected))
 for old,new,name in [('old_source_sha256','new_source_sha256','train.py'),('old_pool_sha256','new_pool_sha256','fixed_pool.py')]:
  checked(R/'mtpd-native-20261217a/source/research/heterogeneous_kd'/name,p[old])
  checked(DEP/'research/heterogeneous_kd'/name,p[new])
 assert p['old_checkpoint_sha256']==OLD_LAST
 return p
def cg():
 r=next(s[3:].lstrip('/') for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
 return Path('/sys/fs/cgroup')/r
def cpu(c):
 return int(dict(l.split() for l in (c/'cpu.stat').read_text().splitlines())['usage_usec'])/1e6
def disk():
 return sum(p.stat().st_blocks*512 for p in RUN.rglob('*') if p.is_file() and not p.is_symlink())
def current_running():
 q=read(ROOT/'runs/ops/training-queue/state.json')
 return [t['spec']['id'] for t in q['tasks'] if t['status']=='running']
def dispatch(expected,code_expected):
 checked(CMD,code_expected)
 permit(expected)
 assert current_running()==[RUN.name],current_running()
 if (RUN/'complete.json').exists():return 0
 if (RUN/'deployment.json').exists() or OUT.exists():
  # A queue restart cannot create a concurrent retry or a second update stream.
  end=time.monotonic()+ORIG['wall_s']-base()['wall_s']
  while subprocess.run(['/usr/bin/systemctl','--user','is-active','--quiet',UNIT]).returncode==0:
   if time.monotonic()>=end:
    raise SystemExit('Existing EE unit did not terminate; do not hand off shared resources')
   time.sleep(2)
  if (RUN/'complete.json').exists():return 0
  raise RuntimeError('Previously started formal continuation terminated without a durable receipt; no auto retry')
 t=time.monotonic(); pre=time.process_time(); h=guard()
 carry=base()
 cap=ORIG['wall_s']-carry['wall_s']-PREP_WALL_CEIL
 def log(x):append(RUN/'host-resources.jsonl',x)
 def check():
  if time.monotonic()-t>cap-40:raise TimeoutError('No budget for safe admission')
 with h.one_recovery_lease():
  envelope=h.await_low_pressure(check=check,receipt=log,timeout=60,memory_limit=10*G,swap_limit=4*G,minimum_memory=7*G)
  phase=dict(admission_wall_s=time.monotonic()-t,admission_core_s=time.process_time()-pre,envelope=envelope,
             prior_prep_cpu_charge_s=PREP_CPU_CEIL,prior_prep_wall_charge_s=PREP_WALL_CEIL,
             approval=AUTH,permit_sha=expected,code_sha=code_expected,shared_helper_sha=HELP_SHA)
  write(RUN/'deployment.json',phase)
  argv=['/usr/bin/systemd-run','--user','--wait','--unit='+UNIT,'--service-type=exec',
        '--working-directory='+str(ROOT),'--setenv=CUDA_VISIBLE_DEVICES=','-p','UMask=0077','-p','Nice=19',
        '-p','IOSchedulingClass=idle','-p','KillMode=control-group','-p','TimeoutStopSec=8s',
        '-p','CPUQuota=200%','-p','TasksMax=40','-p','Restart=no',
        '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1','--setenv=PYTHONDONTWRITEBYTECODE=1',
        '-p',f'RuntimeMaxSec={int(cap-phase["admission_wall_s"])-15}',
        '-p','StandardOutput=append:'+str(RUN/'service.log'),'-p','StandardError=append:'+str(RUN/'service.log')]
  for p in h.property_args(envelope):argv+=['-p',p]
  argv+=['/usr/bin/python3','-Bu',str(CMD),'service',expected,code_expected]
  cp=subprocess.run(argv,capture_output=True,text=True,check=False)
  write(RUN/'systemd-receipt.json',dict(systemd_exit=cp.returncode,stdout=cp.stdout,stderr=cp.stderr))
  if not (RUN/'complete.json').is_file():write(RUN/'complete.json',dict(outcome='ENGINEERING_STOP_NO_SERVICE_RECEIPT',exit_code=cp.returncode or 1,**phase))
  return 0 # Queue transport successful; research/engineering outcome in complete.json.
def train_dirs():
 for a in ARMS:
  d=OUT/a;d.mkdir()
  if a=='EE':
   (d/'last.pth').symlink_to(checked(LEG/a/'last.pth',OLD_LAST))
   for f in ('identity.json','epoch-01.json','recipe.json'):
    (d/f).write_bytes((LEG/a/f).read_bytes())
   # Preserve the accepted first epoch log verbatim; original second-stage probe is kept in the original failure directory.
   (d/'updates.jsonl').write_bytes((LEG/a/'updates.jsonl').read_bytes())
  else:
   x=checked(LEG/a/'complete.json',OLD_SUM[a]); y=checked(LEG/a/'final-ema.pth',OLD_EMA[a])
   receipt=read(x)
   assert receipt['epochs']==2 and receipt['global_update']==receipt['ema_updates']==1400 and receipt['final_ema_sha256']==OLD_EMA[a]
   (d/'complete.json').write_bytes(x.read_bytes())
   (d/'final-ema.pth').symlink_to(y)
def service(expected,code_expected):
 assert current_running()==[RUN.name] and os.environ['CUDA_VISIBLE_DEVICES']=='' and 'MMD_GPU_LOCK_FD' not in os.environ
 checked(CMD,code_expected);p=permit(expected); phase=read(RUN/'deployment.json')
 assert phase['permit_sha']==expected and phase['code_sha']==code_expected
 c=cg()
 for k,file in [('memory_max','memory.max'),('memory_high','memory.high'),('swap_max','memory.swap.max')]:
  assert int((c/file).read_text())==phase['envelope'][k]
 h=guard(); hg=h.RuntimeGuard(lambda e:append(RUN/'host-resources.jsonl',e))
 charged=base(); cpu0=cpu(c);wall0=time.monotonic()
 charged['cpu_s']+=phase['admission_core_s']+phase['prior_prep_cpu_charge_s'];charged['wall_s']+=phase['admission_wall_s']+phase['prior_prep_wall_charge_s']
 status='ENGINEERING_STOP';fail=None;report={}
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=f'{DEP}:{ROOT}',
      OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
 gpu_s=charged['gpu_s']
 def used():return dict(gpu_s=gpu_s,cpu_s=charged['cpu_s']+cpu(c)-cpu0,wall_s=charged['wall_s']+time.monotonic()-wall0,disk_bytes=charged['disk_bytes']+disk())
 def check(expected_time=None,gpu=False):
  now=used()
  if expected_time is not None:
   # Parent counts full active elapsed wall as charged GPU, stricter than summing only kernels.
   assert (ORIG['gpu_s']-now['gpu_s']>expected_time+8) if gpu else True,'GPU budget'
  assert now['cpu_s']<ORIG['cpu_s']-6 and now['wall_s']<ORIG['wall_s']-8 and now['disk_bytes']<ORIG['disk_bytes']-(16<<20),now
  hg.check()
 def stage(name,argv,cap=None,ee=False):
  nonlocal gpu_s
  t=time.monotonic(); start_cpu=cpu(c);p0=None
  try:
   check(cap,cap is not None)
   se=dict(env,CUDA_VISIBLE_DEVICES='0' if cap is not None else '')
   if ee:se.update(MMD_MTPD_EE_PERMIT=str(PERMIT),MMD_MTPD_EE_PERMIT_SHA=expected)
   with (OUT/(name+'.log')).open('xb') as log:
    p0=subprocess.Popen(list(map(str,argv)),cwd=DEP,env=se,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
     while p0.poll() is None:
      check()
      if cap is not None and time.monotonic()-t>=cap-5:raise TimeoutError(name+' GPU wrapper cap')
      time.sleep(.5)
    finally:
     if p0.poll() is None:
      os.killpg(p0.pid,signal.SIGTERM)
      try:p0.wait(2)
      except subprocess.TimeoutExpired:os.killpg(p0.pid,signal.SIGKILL);p0.wait(2)
   if p0.returncode:raise RuntimeError((name,p0.returncode))
  finally:
   e=time.monotonic()-t
   if cap is not None:gpu_s+=e
   report[name]=dict(process_exit=None if p0 is None else p0.returncode,wall_s=e,cpu_s=cpu(c)-start_cpu,gpu_s=e if cap is not None else 0)
   write(OUT/'stages.json',report)
 try:
  OUT.mkdir()
  train_dirs()
  # Forecast includes one measured ~340s epoch, 3×190s exact exports, 3×2s native scores,
  # and prior two-pool 488×3s less four identical 110s mother jobs = 1940s gross bound.
  # If available CPU is already < more conservative 1990s before execution, leave the asset intact.
  assert ORIG['cpu_s']-used()['cpu_s']>=1990,used()
  check()
  stage('EE-resume',[PY,'-Bu','-m','research.heterogeneous_kd.train','--root',ROOT,'--run',OUT/'EE',
        '--mode','train','--arm','kd','--schedule','EE','--device','cuda','--epochs','2','--resume',
        '--cache',OLD_DATA/'full-cache-c4e3791/C4','--cache',OLD_DATA/'full-cache-c4e3791/ECDet',
        '--coverage-receipt',OLD_DATA/'p0-cpu-e01dfd6/coverage.json','--skip-export','--max-wall-seconds','495',
        '--max-gpu-seconds','495'],cap=505,ee=True)
  ee=read(OUT/'EE/complete.json')
  v=read(OUT/'EE/resume_verification.json')
  assert ee['global_update']==ee['ema_updates']==1400 and ee['epochs']==2 and ee['epoch_records'][0]['epoch']==2 and len(ee['epoch_records'])==1
  assert v['rng_exact'] and v['rng_restored_at_pre_forward_boundary'] and all(v['restored'].values())
  assert v['global_update']==v['ema_updates']==700 and v['next_epoch']==1 and v['actual_teacher_schedule']==['ECDet','ECDet']
  assert v['data']['image_order_sha256']==ORDER and v['current_identity']['source']['sources']['research/heterogeneous_kd/train.py']==p['new_source_sha256']
  for a in ('CE','EC'):
   assert read(LEG/a/'recipe.json')['initial_state_digest']==v['peer_initial_digest']
  checked(LEG/'EE/last.pth',OLD_LAST)
  for a in ARMS:
   stage(a+'-H600',['/usr/bin/flock','-n',LOCK,PY,'-Bu',CMD,'export',a],cap=275)
  for a in ARMS:
   score=checked(PR/'score_existing.py',OLD_SCORE)
   stage(a+'-native-score',[PY,'-Bu',score,'--root',ROOT,'--run',OUT/a,'--out',OUT/a/'h600-export-score','--device','cpu','--score-only'])
  check()
  stage('common-mother-and-six-pools',[PY,'-Bu',CMD,'score-pools',expected])
  check()
  status='COMPLETE_REVIEW_REQUIRED'
 except BaseException as e:
  fail=repr(e);raise
 finally:
  fin=used()
  if any(fin[k]>ORIG[k] for k in ORIG):status='ENGINEERING_STOP_BUDGET'
  write(RUN/'complete.json',dict(outcome=status,error=fail,exit_code=int(status!='COMPLETE_REVIEW_REQUIRED'),approval=AUTH,
      historical=base(),charged=fin,stages=report,source_pair=p,limits=ORIG,envelope=phase['envelope'],
      no_CE_or_EC_training=True,no_Test1000=True,no_H600_supervision=True))
 return int(status=='ENGINEERING_STOP_BUDGET')
def export(arm):
 assert arm in ARMS and os.environ['CUDA_VISIBLE_DEVICES']=='0'
 import torch
 vram=int(6.5*G)
 torch.cuda.set_per_process_memory_fraction(min(vram/torch.cuda.get_device_properties(0).total_memory,1.),0)
 m=mod(checked(DEP/'research/rpsb_post_export.py',OLD_EXP),'frozen_bf16_independent_rpsb_export')
 sys.argv=[m.__file__,'--root',str(ROOT),'--arm','rgb','--run',str(OUT/arm),'--out',str(OUT/arm/'h600-export-score'),'--device','cuda','--allow-short']
 try:m.main()
 finally:
  maxres=torch.cuda.max_memory_reserved()
  write(OUT/arm/'h600-export-resource.json',dict(cuda_reserved=maxres))
  assert maxres<=vram
 return 0
def score_pools(expected):
 p=permit(expected)
 from argparse import Namespace
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=1):
  m=mod(checked(DEP/'research/heterogeneous_kd/fixed_pool.py',p['new_pool_sha256']),'three_pool_replay')
  for a in ARMS:
   c=OUT/a/'h600-export-score/real/candidates.json.gz'
   r=read(c.with_name('report.json'))
   m.main(Namespace(root=ROOT,out=OUT/a/'fixed-pools',candidate=c,candidate_sha=r['candidate_sha256'],
                    original_pool_sha=p['old_pool_sha256']))
  assert set(m._MOTHER)==set(m.POOL_NAMES)
  ps={a:read(OUT/a/'fixed-pools/complete.json') for a in ARMS}
  for name in m.POOL_NAMES:
   assert len({ps[a]['results'][name]['live_mother_identity_sha256'] for a in ARMS})==1
   assert len({ps[a]['results'][name]['live_mother_original_order_prediction_sha256'] for a in ARMS})==1
  write(OUT/'pool_identity_index.json',{a:sha(OUT/a/'fixed-pools/complete.json') for a in ARMS})
 return 0
if __name__=='__main__':
 a=sys.argv[1];p=sys.argv[2:]
 try:
  rc={'dispatch':dispatch,'service':service,'export':export,'score-pools':score_pools}[a](*p)
 except Exception as err:
  if a in ('dispatch','service') and not (RUN/'complete.json').exists():
   prior=base()
   write(RUN/'complete.json',dict(outcome='ENGINEERING_STOP_BEFORE_NEW_TRAINING',error=repr(err),exit_code=1,
          historical=prior,new_training_started=False,authorization=AUTH,
          preflight_charge=dict(cpu_s=PREP_CPU_CEIL,wall_s=PREP_WALL_CEIL)))
  if a=='dispatch' and (RUN/'complete.json').exists():sys.exit(0)
  raise
 sys.exit(rc)
