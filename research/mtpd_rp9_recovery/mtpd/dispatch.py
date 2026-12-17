"""Original persistent FIFO -> independent user systemd activation for approved MTPD."""
import hashlib,json,os,subprocess as sp,sys,time
from pathlib import Path
ROOT=Path.cwd()
PRIOR=ROOT/'runs/research/mtpd-native-20261217a'
JOB=PRIOR.with_name(PRIOR.name+'-recovery')
UNIT='mmd-mtpd-native-20261217a-recovery.service'
AUTH='Sentinel_4750a62cb4248191820e66c7b875c623'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def save(p,d):
 t=p.with_suffix('.tmp')
 with t.open('w') as f:
  json.dump(d,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 t.replace(p)
def active():
 return sp.run(['systemctl','--user','is-active',UNIT],text=True,capture_output=True,timeout=5).stdout.strip() in ('active','activating','deactivating','reloading')
def main(tag):
 config=JOB/'AUTHORIZED.json';p=load(config);assert sha(config)==tag and p['approval']==AUTH
 assert sha(JOB/'run_formal.py')==p['runner_sha'] and sha(JOB/'dispatch.py')==p['dispatch_sha']
 assert all(sha(PRIOR/'source'/k)==v for k,v in p['source_sha256'].items())
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and 'MMD_GPU_LOCK_FD' not in os.environ
 q=load(ROOT/'runs/ops/training-queue/state.json')
 assert [t['spec']['id'] for t in q['tasks'] if t['status']=='running']==[p['fifo_id']]
 assert next(t['spec'] for t in q['tasks'] if t['status']=='running')==load(JOB/'fifo-spec.json')
 assert not (JOB/'complete.json').exists()
 begin=time.time();note=dict(start=begin,approval=AUTH,authorization_sha256=tag)
 r=None;error=None
 try:
  if not (JOB/'dispatch.claim').exists():
   with (JOB/'dispatch.claim').open('x') as ff:ff.write(tag+'\n')
   logs=str(JOB/'service.log')
   props=['Type=exec','RuntimeMaxSec=5027s','TimeoutStopSec=4s','CPUAccounting=yes','MemoryAccounting=yes',
          'MemoryMax=9G','MemorySwapMax=0','CPUQuota=200%','Nice=19','IOSchedulingClass=idle',
          'UMask=0077','TasksMax=40','KillMode=control-group','Restart=no','LimitFSIZE=4G',
          'StandardOutput=append:'+logs,'StandardError=append:'+logs]
   argv=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
       *['--property='+k for k in props],'--setenv=CUDA_VISIBLE_DEVICES=','--setenv=PYTHONDONTWRITEBYTECODE=1',
       '--setenv=HF_HUB_OFFLINE=1','--setenv=TRANSFORMERS_OFFLINE=1','/usr/bin/python3','-Bu',str(JOB/'run_formal.py')]
   r=sp.run(argv,text=True,capture_output=True,timeout=5035)
   note.update(systemd_exit=r.returncode,systemd_stdout=r.stdout,systemd_stderr=r.stderr)
  else:
   assert (JOB/'dispatch.claim').read_text().strip()==tag
   limit=time.monotonic()+5100
   while active() and time.monotonic()<limit:time.sleep(2)
 except BaseException as e:error=repr(e)
 # Never release the dispatcher before the child unit exclusively holding the GPU lock has terminated.
 if active():
  print('MTPD service still active; refuse queue handoff',flush=True)
  return 1
 f=JOB/'formal/complete.json'
 if f.exists():
  x=load(f);assert x['approval']==AUTH and x['outcome'] in ('COMPLETE_REVIEW_REQUIRED','ADMISSION_STOP_NO_KD','ENGINEERING_STOP')
  assert r is None or ((x['exit_code']==0)==(r.returncode==0))
  note.update(outcome=x['outcome'],experiment_exit_code=x['exit_code'],formal_receipt_sha256=sha(f),detail=x)
 else:
  note.update(outcome='TRANSPORT_OR_SERVICE_STOP',experiment_exit_code=None,
              error=error or 'unit ended without formal receipt',actual_resources_unavailable=True)
 note['end']=time.time()
 save(JOB/'complete.json',note)
 # Return transport success only for a persisted classified terminal record; verdict stays separate.
 return 0

if __name__=='__main__': raise SystemExit(main(sys.argv[1]))
