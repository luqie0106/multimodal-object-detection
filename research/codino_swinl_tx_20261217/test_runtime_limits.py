"""Real CPU systemd test: update only named child cgroup memory properties."""
import os,time
from pathlib import Path
from isolate import call,unitstat,drained
u='mmd-codino-dynamic-cpu-'+str(os.getpid())
name=u+'.service'
cp=None
try:
    call('systemd-run','--user','--unit='+u,'--service-type=exec','-p','MemoryHigh=16777216',
         '-p','MemoryMax=33554432','-p','MemorySwapMax=16777216','-p','RuntimeMaxSec=5',
         '-p','Nice=19','--setenv=CUDA_VISIBLE_DEVICES=','/bin/sleep','4')
    for _ in range(15):
        cg=unitstat(name).get('ControlGroup')
        if cg:
            cp=Path('/sys/fs/cgroup')/cg.lstrip('/')
            if (cp/'memory.max').is_file():break
        time.sleep(.05)
    assert cp and (cp/'memory.high').read_text().strip()=='16777216'
    assert (cp/'memory.max').read_text().strip()=='33554432' and (cp/'memory.swap.max').read_text().strip()=='16777216'
    call('systemctl','--user','set-property','--runtime',name,
         'MemoryHigh=25165824','MemoryMax=50331648')
    assert (cp/'memory.high').read_text().strip()=='25165824'
    assert (cp/'memory.max').read_text().strip()=='50331648' and (cp/'memory.swap.max').read_text().strip()=='16777216'
    print('runtime systemd cgroup 16/32 MiB -> 24/48 MiB; swap unchanged 16 MiB; zero GPU',flush=True)
finally:
    call('systemctl','--user','stop',name,ok=False)
    if cp is not None:assert drained(unitstat(name),{'/'+str(cp.relative_to('/sys/fs/cgroup'))})
    call('systemctl','--user','revert',name,ok=False)
