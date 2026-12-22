"""Exactly one extra CPU2 evaluator, reserved for last as-yet-undispatched T. Never touches another live scorer."""
from pathlib import Path as P
import os,sys,stat,hashlib,ctypes,json,fcntl,difflib
D=P.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/freeanchor';R=P.home()/'projects/mmd';X=D/'isolated-T';out=X/'mature-T'
X.mkdir(exist_ok=True);out.mkdir(exist_ok=True); 
assert os.sched_getaffinity(0)=={2} and os.nice(0)>=19 and os.environ.get('CUDA_VISIBLE_DEVICES')=='' and P(sys.executable)==P.home()/'miniconda3/envs/fusion/bin/python'
assert not (D/'mature-T').exists() and not (D/'mature-S').exists()
lock=open(X/'owner.lock','a');fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
def safe(p):return P(os.fsdecode(p)).resolve().is_relative_to(X.resolve())
def guard(ev,args):
 if ev=='open':
  if isinstance(args[0],int):return
  if 'test1000' in os.fsdecode(args[0]).lower():raise PermissionError('out of scope')
  if args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
   if not safe(args[0]) and os.fsdecode(args[0])!='/dev/null':raise PermissionError(str(args[0]))
   # Canonical order is F12 -> O -> S -> T. Stop this optional copy on S admission, before it can race T. Each partial shard remains sealed.
   if (D/'mature-S').is_dir():raise RuntimeError('canonical runner approaching T; preserve staged work')
 if ev in ('os.mkdir','os.remove','os.rmdir','os.chmod') and not safe(args[0]):raise PermissionError(str(args[0]))
 if ev in ('os.rename','os.link','os.symlink') and not safe(args[1]):raise PermissionError(str(args[1]))
sys.addaudithook(guard)
scr=P(__file__).parent/'score.py';core=R/'runs/research/mature-replay-20261217a/joint/core.py'
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert h(core)=='59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
src=scr.read_text()
assert hashlib.sha256(src.encode()).hexdigest()==json.loads((D/'code/native-nms-metadata-erratum.json').read_bytes())['cpu_score_program_sha256']
co=core.read_text();x='os.sched_getaffinity(0)=={6}';assert co.count(x)==1
newcore=co.replace(x,'os.sched_getaffinity(0)=={2}')
cpath=X/'core_cpu2.py';cpath.write_text(newcore);(X/'core_resource_only.diff').write_text(''.join(difflib.unified_diff(co.splitlines(True),newcore.splitlines(True))))
def sub(a,b):
 global src
 assert src.count(a)==1,a; src=src.replace(a,b)
sub("out=D/('mature-'+tag)","out=D/'isolated-T'/('mature-'+tag)")
sub("lock=open(R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock','rb');fcntl.flock(lock,fcntl.LOCK_EX)","assert os.sched_getaffinity(0)=={2} and tag=='T'")
sub("O=A.mod(M.CORE,'cas_core')","O=A.mod(D/'isolated-T/core_cpu2.py','cas_core')")
sub("known=A.gz(pin(A.A/(pool+'-noGT.json.gz'),A.P[pool]));par[pool]=0","known=A.gz(pin(A.A/(pool+'-noGT.json.gz'),A.P[pool]));assert len(known)==600 and set(known)==set(ss);par[pool]=0")
sub("assert np.allclose(x,known[s],rtol=0,atol=1e-10)","assert np.array_equal(x,known[s])")
sub("source_nms=\"original CornerNet classwise soft NMS\"","source_nms=\"original FreeAnchor native classwise NMS .70\"")
sp=X/'score_cpu2.py';sp.write_text(src);(X/'io-and-resource-only.diff').write_text(''.join(difflib.unified_diff(scr.read_text().splitlines(True),src.splitlines(True))))
sys.argv=[str(sp),'T',str(D/'formal-e3/out')]
exec(compile(src,str(sp),'exec'),dict(__name__='__main__',__file__=str(sp)))
