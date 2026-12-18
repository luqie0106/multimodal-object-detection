"""Owner-authorized three base scores only; stages a bounded CPU service after both seals."""
import json
import os
from pathlib import Path
import subprocess
import sys
from score_s0_base import DEPLOY, ROOT
from export_final6 import digest,verify

D=Path(__file__).resolve().parent
U='mmd-clean1400-base-s0-20261218a'
QUEUES=('clean1400-final6-20261218a','clean1400-full6-20261218a')

def rd(p):return json.loads(Path(p).read_bytes())
def full_avg10(file):
    return float(next(x.split()[1].split('=')[1] for x in Path(file).read_text().splitlines() if x.startswith('full ')))
def eligible():
    q=rd(ROOT/'runs/ops/training-queue/state.json')
    for n,ident in enumerate(QUEUES,158):
        row=[t for t in q['tasks'] if t['spec']['id']==ident]
        if len(row)!=1 or row[0]['status']!='done' or row[0]['exit_code']!=0:
            raise ValueError('approved extraction did not complete: '+ident)
        tr=Path(row[0]['spec']['terminal_receipt']); z=rd(tr)
        if z['outcome']!='SEALED_SIX_BANKS' or z['deployment_sha256']!=DEPLOY[n]:
            raise ValueError('actual export has no matching seal')
        verify(tr.parent/'exports/complete.json',z['export_receipt_sha256'])
    for t in q['tasks']:
        s=t['spec']; i=s['id'].lower()
        if t['status'] not in ('running','queued'):continue
        if '/runs/production/' in s['directory'] or any(k in i for k in ('realhs','production','submission','replacement')):
            raise ValueError('another authorized production task must take priority: '+i)
    units=subprocess.run(['systemctl','--user','list-units','--type=service','--state=activating,running','--no-legend','--plain'], capture_output=True,text=True,check=True)
    names=[l.split()[0].lower() for l in units.stdout.splitlines() if l.split()]
    if any(('realhs' in n or 'production' in n or 'submission' in n) for n in names):
        raise ValueError('an independent production service still has priority')
    if (x:=os.statvfs(D)).f_frsize*x.f_bavail < 1<<30:
        raise ValueError('cannot reserve disk margin')
    mem=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))
    if mem<9*(1<<20) or full_avg10('/proc/pressure/io')>=1.0 or full_avg10('/proc/pressure/memory')>=.2:
        raise ValueError('measured headroom does not admit CPU-only replay')
    active=subprocess.run(['systemctl','--user','is-active','--quiet',U+'.service'],capture_output=True)
    if active.returncode==0 or (D/'output').exists() or (D/'launch.json').exists():
        raise ValueError('already launched; no automatic repeats')
    return mem

if __name__=='__main__':
    if len(sys.argv)!=2 or digest(D/'stage.json')!=sys.argv[1]:
        raise SystemExit('require immutable approved CPU stage manifest')
    stage=rd(D/'stage.json')
    if stage['approval']!='Sentinel_e5a978af4dd88191be0ca798bd73c5c9' or stage['scope']!='ONLY_THREE_BASES_S0':
        raise ValueError('wrong authorized scope')
    for f,s in stage['files'].items():verify(D/f,s)
    mem=eligible()
    props=['CPUQuota=100%','MemoryMax=6G','MemorySwapMax=0','RuntimeMaxSec=1200','LimitCPU=840','Nice=19','IOSchedulingClass=idle','TimeoutStopSec=3s','KillMode=control-group','StandardOutput=append:'+str(D/'service.log'),'StandardError=append:'+str(D/'service.log')]
    cmd=['systemd-run','--user','--unit='+U,'--working-directory='+str(ROOT)]
    for p in props:cmd+=['-p',p]
    cmd+=['/usr/bin/env','CUDA_VISIBLE_DEVICES=','OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=1','MKL_NUM_THREADS=1',
           'PYTHONDONTWRITEBYTECODE=1','PYTHONNOUSERSITE=1',str(ROOT/'.r45-envs/ltdetr/bin/python'),'-Bu',str(D/'score_s0_base.py'),
           str(D/'stream_inventory.json'),str(D/'output')]
    subprocess.run(cmd,check=True)
    with (D/'launch.json').open('x') as f:
        json.dump(dict(systemd_unit=U+'.service',scope=stage['scope'],launch_mem_available_kib=mem,stage_sha256=sys.argv[1]),f,indent=2)
        f.flush();os.fsync(f.fileno())
