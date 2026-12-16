"""Print a task spec or handle the exact existing FIFO dispatch. Never edit state."""
import os
import re
import subprocess as sp
import sys
import time
from common import ROOT, SRC, JOB, read, write, sha

ID=JOB.name
UNIT='mmd-'+ID+'.service'
STATE=ROOT/'runs/ops/training-queue/state.json'
TERMINAL={'done','cancelled','skipped'}
APPROVAL='Sentinel_1b77749671f88191bd534541b175e9f9'
SCRIPT=[sys.executable,'-Bu',str(SRC/'fifo.py'),'execute']
assert SRC==JOB/'source'

def prepared():
    x=read(SRC/'READY.json')
    assert x['approval']==APPROVAL and re.fullmatch('[0-9a-f]{40}',x['commit'])
    assert x['hashes']['fifo.py']==sha(SRC/'fifo.py')
    return x

def running():
    txt=sp.check_output(['systemctl','--user','list-units','--type=service','--state=running,activating',
                        '--no-legend','--no-pager'],text=True,timeout=5)
    return {z.split()[0] for z in txt.splitlines() if z.lstrip().startswith('mmd-')
            if z.split()[0]!='mmd-training-queue.service'}

def dispatch():
    began=time.time();rc=None
    report=JOB/'gate.json'
    if report.exists(): print(report.read_text(),flush=True);return
    try:
        with (JOB/'gate.invoked').open('x') as f:f.write(str(began)+'\n')
        expect=spec_for_dispatch()
        state=read(STATE)
        rows=[row for row in state['tasks'] if row['spec']['id']==ID]
        assert len(rows)==1 and rows[0]['status']=='running' and rows[0]['spec']==expect, 'not original FIFO dispatch'
        assert all(row['spec']['id']==ID or row['status'] in TERMINAL for row in state['tasks']), 'higher priority runnable task'
        assert not running(), 'another MMD service is active'
        assert not sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                                   text=True,timeout=5).strip(), 'GPU already active'
        cmd=['systemd-run','--user','--wait','--unit='+UNIT,'--working-directory='+str(ROOT),
             '--property=Type=exec','--property=RuntimeMaxSec=478','--property=MemoryMax=6G','--property=MemorySwapMax=0',
             '--property=Nice=19','--property=IOSchedulingClass=idle','--property=CPUQuota=200%','--property=CPUAffinity=2-3',
             '--property=UMask=0077','--property=TasksMax=40','--property=KillMode=control-group',
             '--property=TimeoutStopSec=2','--property=Restart=no','--property=OOMPolicy=stop',
             '--property=StandardOutput=append:'+str(JOB/'service.log'),'--property=StandardError=append:'+str(JOB/'service.log'),
             sys.executable,'-Bu',str(SRC/'run.py')]
        rc=sp.run(cmd,timeout=490).returncode
        p=JOB/'complete.json'
        assert rc==0 and p.stat().st_mtime>=began and read(p)['status']=='COMPLETE'
        write(report,dict(status='TERMINAL_VERIFIED',unit=UNIT, exit_code=rc,sha=sha(p),
                          decision=read(JOB/'report.json')['decision']))
    except Exception as e:
        still=UNIT in running()
        write(report,dict(status='BLOCKED_OR_ENGINEERING_STOP',unit=UNIT,error=repr(e),exit_code=rc,retry=False,unsafe=still))
        if still:raise RuntimeError('C-NEAR unit still running') from e
    finally:
        if report.exists():print(report.read_text(),flush=True)

def spec_for_dispatch():
    prepared()
    return dict(id=ID,directory=str(JOB/'fifo'),cwd=str(ROOT),gpu=False,authorized=True,
        stages=[dict(name='gate',argv=SCRIPT,resume_argv=SCRIPT)],
        env=dict(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1'))

if __name__=='__main__':
    os.umask(0o077)
    assert len(sys.argv)==2
    if sys.argv[1]=='spec':
        import json
        assert not (JOB/'attempt.marker').exists() and not (JOB/'gate.invoked').exists()
        print(json.dumps(spec_for_dispatch()))
    else:
        assert sys.argv[1]=='execute'
        dispatch()
