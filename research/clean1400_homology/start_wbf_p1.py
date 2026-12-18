"""Signed one-time persistent P1 launch through existing CPU reserve and replay lock."""
import json
from pathlib import Path
import subprocess
import sys
import time

D=Path(__file__).resolve().parent
ROOT=Path.home()/'projects/mmd'
UNIT='mmd-wbf-stage2-p1-20261218a.service'
GUARD=ROOT/'runs/ops/cpu-sidecar-guard-20261217a'

def main():
    # Import the already signed stage-1 hashing helper; no scores, labels or models.
    from export_final6 import digest,verify,atomic
    if len(sys.argv)!=2 or digest(D/'deployment.json')!=sys.argv[1]:raise ValueError('require exact scope pin')
    spec=json.loads((D/'deployment.json').read_text())
    if spec['approval']!='Sentinel_dea40513020c81918cf3212904a261a6' or spec['scope']!='ONLY_WBF_STAGE2_P1_THREE_PAIRED_S0':
        raise ValueError('wrong owner authorization')
    for x,h in spec['files'].items():verify(D/x,h)
    if any((D/x).exists() for x in ('launch.json','result','service.log')):
        raise ValueError('the formal P1 service is one-shot')
    q=json.loads((ROOT/'runs/ops/training-queue/state.json').read_text())
    if any(x['status'] in ('running','queued') and ('/runs/production/' in x['spec']['directory'] or
           any(v in x['spec']['id'].lower() for v in ('realhs','production','submission','replacement')))
           for x in q['tasks']):
        raise ValueError('current/queued competition production has priority')
    run=subprocess.run(['systemctl','--user','list-units','--type=service','--state=activating,running','--no-legend','--plain'],
                       check=True,capture_output=True,text=True)
    names=[x.split()[0].lower() for x in run.stdout.splitlines() if x.split()]
    if any(any(v in n for v in ('wbf-stage2-p0','base-s0','realhs','production','submission')) for n in names):
        raise ValueError('P0, base scorer or production still holds actual resources')
    lock=GUARD/'replay-heavy.lock'
    if not lock.is_file():raise ValueError('missing original shared CPU replay lock')
    subprocess.run(['/usr/bin/flock','-n',str(lock),'/usr/bin/true'],check=True)
    r=subprocess.run(['/usr/bin/python3','-Bu',str(GUARD/'control.py'),'reserve',UNIT,'4','6','5120','0'],
                     check=True,text=True,capture_output=True)
    reserve=json.loads(r.stdout)
    launch=['systemd-run','--user','--unit='+UNIT.removesuffix('.service'),'--working-directory='+str(ROOT)]
    for p in ('CPUQuota=100%','AllowedCPUs=6','MemoryMax=5G','MemorySwapMax=0','RuntimeMaxSec=1500',
              'LimitCPU=1200','Nice=19','IOSchedulingClass=idle','KillMode=control-group','TimeoutStopSec=3s',
              'StandardOutput=append:'+str(D/'service.log'),'StandardError=append:'+str(D/'service.log')):
        launch+=['-p',p]
    launch+=['/usr/bin/env','CUDA_VISIBLE_DEVICES=','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1',
             'MKL_NUM_THREADS=1','NUMEXPR_NUM_THREADS=1','PYTHONDONTWRITEBYTECODE=1','PYTHONNOUSERSITE=1',
             '/usr/bin/flock','-n',str(lock),str(ROOT/'.r45-envs/ltdetr/bin/python'),'-Bu',str(D/'score_wbf_p1.py'),
             str(D/'result'),str(D/'stream_inventory.json')]
    subprocess.run(launch,check=True)
    atomic(D/'launch.json',dict(outcome='CPU_PERSISTENT_ACCEPTED',unit=UNIT,manifest_sha=sys.argv[1],
                                reserved=reserve,approved_cpu_s=1200,memory_bytes=5<<30,swap_bytes=0,
                                wall_s=1500,scope=spec['scope'],time=time.time()))
if __name__=='__main__':main()
