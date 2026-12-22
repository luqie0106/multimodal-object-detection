"""Render broker-native guarded formal R5 specs after independent smoke admission."""
import json,hashlib,sys
from pathlib import Path
H=Path.home();R=H/'projects/mmd';D=H/'.local/share/mmd-q-ssd-20261221/cli-night-1222/n1-freeanchor'
F='19c8693c57a76b5c1bc0364465e13658d52d5943bf130cc25e467c08ce60446d'
S='9d02d717e9ae52211146b24bf0be245cea6d1e9f6bbb12c0d08b08ef4fbb37e7'
assert hashlib.sha256((D/'code/formal-recovery-v3.py').read_bytes()).hexdigest()==F
AUTH='Sentinel_17421a51258c8191a5cd776a6cafdb85 + Sentinel_f614205b7d488191b611c7de6cf1f361: 8400x4 N1 FreeAnchor FP32; 14h planning only, no clock termination'
def stage(a,phase):
 q=['/bin/bash',str(D/'code/formal-entry-v3.sh'),a]
 return {'name':a+'-'+phase,'argv':q+[phase],'resume_argv':q+[phase+'-resume'],
         'restart_checkpoint':{'receipt':phase+'-rolling.json','generation_prefix':'step-','exit_codes':[-9]}}
def spec(a):
 assert a in ('T','C','H','S')
 prior={'T':'smoke-r2','C':'t','H':'c','S':'h'}[a]
 base=D/'formal'/a
 return dict(id='dot-night-1222-n1-freeanchor-'+a.lower(),authorized=True,authorization=AUTH,cwd=str(R),directory=str(base/'train'),
     gpu=True,after=['dot-night-1222-n1-freeanchor-'+prior],requires_artifacts=[],env=dict(CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1'),
     stages=[stage(a,z) for z in ('fit','export')],terminal_receipt=str(base/'gpu-terminal.json'),complete_outcomes=['COMPLETE'])
if __name__=='__main__':print(json.dumps(spec(sys.argv[1]),indent=2),flush=True)
