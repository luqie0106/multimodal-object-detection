"""Real user systemd CPU-only success/failure/deletion and exact checker (no models/GPU)."""
import ast,json,subprocess as sp,tempfile,os,time
from pathlib import Path
import sys
source=Path(sys.argv[1])
tree=ast.parse(source.read_text());names=('exit_proven','unit_props')
n=ast.Module(body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names],type_ignores=[])
env={'sp':sp};exec(compile(n,str(source),'exec'),env)
unit_props,exit_proven=env['unit_props'],env['exit_proven']
s='mmd-night-exit-proof-fixture-'+str(os.getpid())
def systemctl(*x):return sp.run(['/usr/bin/systemctl','--user',*x],check=False,capture_output=True)
def start(n,prog):
 return sp.run(['/usr/bin/systemd-run','--user','--quiet','--remain-after-exit','--unit='+n,prog],check=False,capture_output=True)
try:
 ok=start(s+'-ok','/bin/true')
 time.sleep(.6); good=unit_props(s+'-ok')
 assert ok.returncode==0 and good['LoadState']=='loaded' and good['SubState']=='exited'
 proof=dict(exit_code=0,systemd_invocation=good['InvocationID'],completion_policy='actual_subprocess_zero_then_verified_arrays')
 assert exit_proven(good,proof)
 assert not exit_proven(good,{})
 bad=start(s+'-bad','/bin/false')
 time.sleep(.6); fail=unit_props(s+'-bad')
 assert fail['ActiveState']=='failed' and not exit_proven(fail,proof)
 systemctl('stop',s+'-ok')
 missing=unit_props(s+'-never-found')
 assert missing['LoadState']=='not-found' and missing['Result']=='success' and not exit_proven(missing,{})
 assert not exit_proven(missing,dict(exit_code=0,systemd_invocation='',completion_policy='actual_subprocess_zero_then_verified_arrays'))
 with tempfile.TemporaryDirectory() as t:
  p=Path(t)/'proof.json';p.write_text(json.dumps(proof)); assert exit_proven(missing,json.loads(p.read_text()))
 print('TX real systemd exit verifier: genuine loaded clean accepted, real failure/default missing/empty invocation rejected, known durable success can be adopted after disappearance.')
finally:
 for n in ('-ok','-bad'):systemctl('stop',s+n);systemctl('reset-failed',s+n)
