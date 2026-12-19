"""Retire only the throttled CPU observer while the exact native queue remains held."""
import fcntl, hashlib, json, os, subprocess, time
from pathlib import Path
q=Path.home()/'projects/mmd/runs/ops/training-queue'
d=q/'day-approved-follow-20261219a-driver-timeout-r1'
pin='6230359b7ca957a71a7bc3f444db133df96a3f7ae99c5262a5aa2097d6766aa9'
unit='mmd-afternoon-native-follow-driver-timeout-r1-20261219a.service'
text='Scoped observer maintenance retirement, not a user stop or research-pause change.\n'
def require(x,why):
 if not x:raise ValueError(why)
def one(p,s):
 with p.open('x') as f:
  f.write(s);f.flush();os.fsync(f.fileno())
def raw(p):return p.read_bytes()
def sha(b):return hashlib.sha256(b).hexdigest()
require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
with (q/'control.lock').open('r+b') as f:
 fcntl.flock(f,fcntl.LOCK_EX)
 b=raw(q/'state.json');w=json.loads(b)
 require(sha(b)==pin and len(w['tasks'])==200 and w['pause_policy']==dict(manual=True,system=None)
         and not w.get('release_fence') and not (d/'append-0.json').exists(),
         'queue changed, never disturb actual Aux or any other task')
 require(not (d/'operator-stop').exists() and not (d/'observer-terminal.json').exists()
         and not (q/'day-approved-follow-20261219a/operator-stop').exists(),
         'a previous stop must not get overridden')
 props=dict(l.split('=',1) for l in subprocess.check_output(['systemctl','--user','show',unit,'-pMainPID',
          '-pActiveState','-pInvocationID','-pControlGroup'],text=True,timeout=4).strip().splitlines())
 require(props.get('MainPID')=='68628' and props.get('ActiveState')=='active'
         and props.get('InvocationID')=='a6fa9e0a7187414e9bf8d89b958f4865',
         'must retire only the positive r1 CPU observer identity')
 cp=Path('/sys/fs/cgroup')/props['ControlGroup'].lstrip('/')
 cpu=dict(l.split() for l in (cp/'cpu.stat').read_text().splitlines())
 throttle=int(cpu['nr_throttled']); periods=int(cpu['nr_periods'])
 require((cp/'cpu.max').read_text().strip()=='5000 100000' and periods>=300 and throttle>=periods*.8,
         'quota starvation not shown for the live r1 cgroup')
 receipt=dict(outcome='ONLY_CPU_OBSERVER_MAINTENANCE_RETIREMENT_NO_QUEUE_WRITE',
              time=time.time(),native_q_sha256=pin,unit=unit,pid=props['MainPID'],invocation=props['InvocationID'],
              cpu_stat=cpu,marker_sha256=sha(text.encode()),no_live_queue_write=True,no_research_task_signal=True)
 one(d/'maintenance-retirement.json',json.dumps(receipt,sort_keys=True,indent=2)+'\n')
 one(d/'operator-stop',text)
 fd=os.open(d,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
 require(raw(q/'state.json')==b,'old state changed during maintenance retirement')
 print(json.dumps(receipt))
