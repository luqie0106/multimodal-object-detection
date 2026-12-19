"""Exact cutoff code against real prefix + temporary scratch Q; zero real writes or GPU."""
import copy,contextlib,importlib.util,json,tempfile
from pathlib import Path
p=Path(__file__).resolve().parent
u=importlib.util.spec_from_file_location('f',p/'follow.py');f=importlib.util.module_from_spec(u);u.loader.exec_module(f)
n=f.native();q0=f.Q/'state.json';real=q0.read_bytes()
assert f.sha(q0)==f.Q200
base=json.loads(real)
cases=[]
driver=base['tasks'][199]['release_proof']['gpu']
@contextlib.contextmanager
def noop(_):yield
f.lock=noop
f.checked_driver=lambda *a:copy.deepcopy(driver)
original_write=n.write
def protect(x,y):
 assert x.is_relative_to(S), 'only scratch writes'
 original_write(x,y)
n.write=protect
def bad(k,fn,ty=(ValueError,BlockingIOError)):
 try:fn()
 except ty:cases.append(k);return
 raise AssertionError(k)
with tempfile.TemporaryDirectory(prefix='native-aux-deadline-fixture-') as zz:
 S=Path(zz);f.Q=S/'state';f.Q.mkdir();dst=f.Q/'state.json'
 def new(k):
  f.O=S/k;f.O.mkdir();n.write(dst,base)
 def confirm(q):
  a,h=q['tasks'][-2:];z=f.terminal(n,a)
  assert a['status']=='skipped' and z['outcome']=='OWNER_AUX_DEADLINE_SKIP'
  assert n.eligible(q)[0]['spec']['id']==f.hname(0)
  assert q['tasks'][:200]==base['tasks'] and q['tasks'][174]==base['tasks'][174]
  assert (Path(h['spec']['directory'])/'pause.request').is_file()
 new('early');f.now=lambda:f.AUX_CUTOFF-1
 bad('before exact deadline, no skip file or Q write',lambda:f.record_aux_skip(n))
 assert not list(f.O.iterdir()) and json.loads(dst.read_text())==base
 new('absent');f.now=lambda:f.AUX_CUTOFF
 f.record_aux_skip(n);r=json.loads(dst.read_text());confirm(r)
 cases.append('actual original absent tail projects only Aux skipped + original administrative hold')
 new('queued');f.now=lambda:f.AUX_CUTOFF
 w,_,_=f.route(0,base,n);n.write(dst,w)
 f.exclusive_marker(Path(w['tasks'][-1]['spec']['directory'])/'pause.request','test')
 f.record_aux_skip(n);r=json.loads(dst.read_text());confirm(r)
 assert json.loads((f.O/'aux-deadline-skip.json').read_text())['previously_queued']
 cases.append('untouched queued Aux original identity becomes explicitly skipped without deleting it')
 new('already-running');w,_,_=f.route(0,base,n)
 w['tasks'][-2].update(status='running',pid=843,attempt_start_ns=200);w['release_fence']={'id':f.AUX_ID}
 n.write(dst,w);bad('running or GPU fence cannot be touched',lambda:f.record_aux_skip(n));assert not list(f.O.iterdir())
 new('operator-pause');w,_,_=f.route(0,base,n);w['pause_policy']['manual']=True;w['paused']=True
 n.write(dst,w);bad('unexpected manual pause after enqueue must remain',lambda:f.record_aux_skip(n))
 new('prior-dispatch');w,_,_=f.route(0,base,n);w['tasks'][-2]['attempt_start_ns']=200
 n.write(dst,w);bad('queued transport with prior native attempt cannot be mislabeled never dispatched',lambda:f.record_aux_skip(n))
 new('driver-bad');f.checked_driver=lambda *a: (_ for _ in ()).throw(f.DriverSnapshotTimeout('legitimate injected 5s timeout'))
 bad('unreadable driver no skip receipt or native state write',lambda:f.record_aux_skip(n))
 assert not list(f.O.iterdir())
assert q0.read_bytes()==real
print('\n'+json.dumps(dict(outcome='AUX_CUTOFF_SCRATCH_NO_REAL_QUEUE_WRITE_PASS',cases=cases,sha_source=f.sha(p/'follow.py')),indent=2))
