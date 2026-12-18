"""Launch exactly one approved arm; no FIFO or automatic retries."""
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess
import sys
from time import time

D=Path(__file__).resolve().parent
ROOT=Path.home()/'projects/mmd'
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'
APPROVAL='Sentinel_e683a8d943d48191bb9b651c7ffb5c6f'
CAP={'r20':(240,420),'r16':(360,540)}

def main(sha,arm):
    if any((D/x).exists() for x in ('launch.json','claimed','terminal.json','service.log','result')):
        raise ValueError('one-shot, prior claim')
    data=(D/'deployment.json').read_bytes()
    if sha256(data).hexdigest()!=sha:raise ValueError('exact deployment SHA required')
    z=json.loads(data)
    if z['arm']!=arm or z['approval']!=APPROVAL or z['core']!=6 or tuple(z['limits'])!=CAP[arm]:
        raise ValueError('wrong approval, affinity or resource limits')
    if set(z['files'])!={'run.py','service.sh','launch.py'}:raise ValueError('sealed source list')
    for p,h in z['files'].items():
        if sha256((D/p).read_bytes()).hexdigest()!=h:raise ValueError('source mismatch: '+p)
    if D!=ROOT/'runs/research'/f'clean1400-{arm}-geometry-backlog-20261218a':
        raise ValueError('new isolated research directory required')
    units=subprocess.run(['systemctl','--user','list-units','--type=service','--state=activating,running','--no-legend','--plain'],
                         check=True,capture_output=True,text=True).stdout
    if any(re.search(r'(deim.*(?:import|replay|score)|owl.*(?:replay|score)|clean1400-r(?:16|20)-geometry|lb.*medoid.*(?:replay|score))',line,re.I) for line in units.splitlines()):
        raise ValueError('other prioritized scoring active')
    if arm=='r16':
        # A safe, completed R20 or a preserved R20 engineering STOP is required;
        # this independent R16 never consumes R20 outputs.
        old=D.with_name('clean1400-r20-geometry-backlog-20261218a')/'terminal.json'
        if not old.is_file():raise ValueError('finish prior R20 or notify coordinator of guard refusal')
        if json.loads(old.read_bytes())['outcome'] not in ('COMPLETE','ENGINEERING_STOP','RESOURCE_STOP'):
            raise ValueError('unknown prior terminal')
    lock=GUARD/'replay-heavy.lock'
    mo=subprocess.run(['/usr/bin/flock','-n',str(lock),'/usr/bin/true'],check=True)
    unit=f'mmd-clean1400-{arm}-geometry-backlog-20261218a.service'
    r=subprocess.run(['/usr/bin/python3','-Bu',str(GUARD/'control.py'),'reserve',unit,'4','6','3584','0'],
                     check=True,text=True,capture_output=True)
    reserve=json.loads(r.stdout); cpu,wall=CAP[arm]
    argv=['systemd-run','--user','--unit='+unit.removesuffix('.service'),'--working-directory='+str(ROOT)]
    for p in ('CPUQuota=100%','AllowedCPUs=6','MemoryMax=3758096384','MemorySwapMax=0',
              f'RuntimeMaxSec={wall}',f'LimitCPU={cpu}','Nice=19','IOSchedulingClass=idle',
              'KillMode=control-group','TimeoutStopSec=3s','StandardOutput=append:'+str(D/'service.log'),
              'StandardError=append:'+str(D/'service.log')):
        argv+=['-p',p]
    argv+=['/usr/bin/env','CUDA_VISIBLE_DEVICES=','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
           'NUMEXPR_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1','PYTHONNOUSERSITE=1',
           '/usr/bin/bash',str(D/'service.sh'),str(D),arm]
    subprocess.run(argv,check=True)
    audit=dict(outcome='SYSTEMD_ACCEPTED',unit=unit,approval=APPROVAL,arm=arm,manifest_sha=sha,
               caps=z['limits'],memory_bytes=3758096384,swap_bytes=0,affinity='6',sibling='14',
               zero_gpu=True,reservation=reserve,launched_wall_unix=time())
    with (D/'launch.json').open('x') as f:json.dump(audit,f,indent=2)
    print(json.dumps(audit),flush=True)

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('deployment SHA and arm')
    main(*sys.argv[1:])
