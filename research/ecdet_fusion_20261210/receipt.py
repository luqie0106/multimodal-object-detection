"""Collect final CPU job identities without repeating any numerical workload."""
import hashlib,json,subprocess,sys
from pathlib import Path
from importlib.metadata import version
root=Path('/home/luqie/projects/mmd');base=root/'runs/ops/ecdet-closeout-fusion-20261210'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
stages={n:int((base/p).read_text().strip()) for n,p in {'closeout':'closeout.exit_code','fusion':'exit_code.txt','stability':'stability.exit_code.txt','report':'report.exit_code.txt','complementarity':'complementarity.exit_code.txt'}.items()}
assert all(v==0 for v in stages.values())
props=['ActiveState','Result','ExecMainCode','ExecMainStatus','ExecMainStartTimestamp','ExecMainExitTimestamp','MemoryPeak','CPUUsageNSec']
units={n:subprocess.check_output(['systemctl','--user','show',n,*['-p'+p for p in props]],text=True) for n in ['mmd-ecdet-fusion-20261210.service','mmd-ecdet-fusion-stability-20261210.service']}
files=[*sorted((base/'source').glob('*.py')),*sorted((base/'source').glob('*.sh')),*sorted(base.glob('*.log'))]
files+=[base/'results/complete.json',base/'results/refinement_plan.json',base/'closeout.json']
r={'status':'complete','stage_exit_codes':stages,'python':sys.executable,'environment':{k:version(k) for k in ['numpy','scikit-learn','ensemble-boxes','numba','scipy','joblib']},'units':units,
 'source_git_head_context_only':subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip(),
 'identity_policy':'Executed modules are bound by plan source SHA, not presumed identical to this Git HEAD or Mac main.',
 'artifacts':[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files],
 'scope':{'new_training':0,'new_detector_forwards':0,'test1000_reads':0,'head_refits':0,'submitted':False},
 'resolved_failures':[{'stage':'closeout attempt01','exit_code':1,'cause':'scalar tensor byte-view serialization in read-only fingerprint helper; fixed reshape(-1), no training change'}, {'stage':'complementarity attempt01','exit_code':int((base/'complementarity.attempt01.exit_code.txt').read_text()),'cause':'existing helper absent from deployed package; copied unchanged into isolated source directory and imported there'}],
 'next_action':'No computation remains. Two frozen recipes await separate user authorization for production validation; no automatic launch.'}
(base/'delivery/execution.json').write_text(json.dumps(r,indent=1)+'\n')
print('verified',stages)
