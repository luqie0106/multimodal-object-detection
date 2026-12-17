"""Thin preexisting FIFO → systemd wrapper; unrelated queue stays running."""
from pathlib import Path
import json, os, subprocess as sp, sys

ROOT=Path.cwd().resolve()
SRC=Path(__file__).resolve().parent
JOB=SRC.parent
ID='dense-positive-query-20261217a'
UNIT=f'mmd-{ID}.service'

def atomic(p,x):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)

def main():
    assert JOB==ROOT/'runs/research'/ID
    term=JOB/'complete.json'
    if term.is_file():return
    if (JOB/'attempt.marker').exists():
        # No implicit retry. Unsafe ownership needs the old dispatcher's pause.
        if sp.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode==0:
            raise RuntimeError('already active; refuse duplicate dispatch')
        atomic(term,dict(status='error',outcome='ENGINEERING_STOP',error='Existing consumed attempt with no terminal receipt',
                process_exit_code=None,cpu_core_seconds=None,gpu_lock_seconds=None,wall_seconds=None))
        return
    cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
         '-p','Type=exec','-p','RuntimeMaxSec=2603','-p','MemoryMax=9G','-p','MemorySwapMax=0',
         '-p','Nice=19','-p','IOSchedulingClass=idle','-p','CPUQuota=200%','-p','CPUAffinity=2-3',
         '-p','UMask=0077','-p','TasksMax=48','-p','KillMode=control-group','-p','TimeoutStopSec=3',
         '-p','Restart=no','-p','StandardOutput=append:'+str(JOB/'service.log'),
         '-p','StandardError=append:'+str(JOB/'service.log'),'--setenv=PYTHONDONTWRITEBYTECODE=1',
         '--setenv=CUDA_VISIBLE_DEVICES=','/usr/bin/python3','-Bu',str(SRC/'run.py')]
    result=sp.run(cmd,timeout=2640)
    if sp.run(['systemctl','--user','is-active','--quiet',UNIT]).returncode==0:
        raise RuntimeError('systemd wrapper returned while the producer remains active')
    if not term.is_file():
        atomic(term,dict(status='error',outcome='ENGINEERING_STOP',error='Child had no terminal receipt',
                process_exit_code=result.returncode,cpu_core_seconds=None,gpu_lock_seconds=None,wall_seconds=None))
    atomic(JOB/'child.json',dict(unit=UNIT,exit_status=result.returncode,terminal=json.loads(term.read_text())['outcome']))
if __name__=='__main__':main()
